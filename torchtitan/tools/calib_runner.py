# torchtitan/tools/calib_runner.py
from __future__ import annotations
import inspect
import logging
import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.tools.calibration import (
    measure_allreduce_gbps,
    measure_p2p_gbps,
    measure_block_tflops,
    precompute_freqs_cis_llama,
)

logger = logging.getLogger(__name__)

# ---------- helpers ----------
def _infer_hidden(model_args):
    return (
        getattr(model_args, "hidden_size", None)
        or getattr(model_args, "n_embed", None)
        or getattr(model_args, "n_embd", None)
        or getattr(model_args, "dim", None)
    )

def _infer_act_dtype(job_config) -> torch.dtype:
    mp = getattr(job_config.training, "mixed_precision_param", None)
    if isinstance(mp, str):
        mps = mp.lower()
        if mps in ("bf16", "bfloat16"):
            return torch.bfloat16
        if mps in ("fp16", "half", "float16"):
            return torch.float16
        if mps in ("fp32", "float32"):
            return torch.float32
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32

# ---------- public API (call from train.py) ----------
def run_comm_calibration(parallel_dims, job_config, model_args):
    """
    TP/DP all-reduce and PP P2P bandwidth. Same math/prints as your inline code.
    Call any time after process groups (init_distributed) and after model_args is set.
    """
    if not dist.is_initialized():
        return

    mesh = parallel_dims.world_mesh
    tp_mesh = mesh["tp"] if parallel_dims.tp_enabled else None
    dp_mesh = mesh["dp"] if parallel_dims.dp_enabled else None
    pp_mesh = mesh["pp"] if parallel_dims.pp_enabled else None
    tp_pg = getattr(tp_mesh, "process_group", None) if tp_mesh is not None else None
    dp_pg = getattr(dp_mesh, "process_group", None) if dp_mesh is not None else None

    hidden = _infer_hidden(model_args)
    tp_deg = parallel_dims.tp_degree if parallel_dims.tp_enabled else 1
    model_based_probe = max(1, (hidden * hidden) // max(tp_deg, 1)) if hidden is not None else None
    fallback_probe = 4 * 1024 * 1024  # ~8 MiB bf16
    probe_elems_tp = model_based_probe or fallback_probe
    probe_elems_dp = model_based_probe or fallback_probe

    try:
        if tp_pg is not None:
            gbps_tp = measure_allreduce_gbps(probe_elems_tp, group=tp_pg)
            logger.info(f"[calib] TP all-reduce ~{gbps_tp:.1f} GB/s (probe elems={probe_elems_tp})")
        if dp_pg is not None:
            gbps_dp = measure_allreduce_gbps(probe_elems_dp, group=dp_pg)
            logger.info(f"[calib] DP all-reduce ~{gbps_dp:.1f} GB/s (probe elems={probe_elems_dp})")
    except Exception as e:
        logger.warning(f"[calib] comm calibration skipped: {e}")

    # PP P2P (doesn't need model_parts)
    if pp_mesh is None or hidden is None:
        return
    try:
        act_dtype = _infer_act_dtype(job_config)
        bytes_per_elem = torch.empty((), dtype=act_dtype).element_size()
        B = int(job_config.training.local_batch_size)
        T = int(job_config.training.seq_len)
        H = int(hidden)
        P_bytes = B * T * H * bytes_per_elem
        numel = max(1, P_bytes // bytes_per_elem)

        pp_deg = pp_mesh.size()
        for s in range(pp_deg - 1):
            try:
                src_global = pp_mesh.get_global_rank((s,))
                dst_global = pp_mesh.get_global_rank((s + 1,))
            except Exception:
                src_global, dst_global = s, s + 1

            gbps = measure_p2p_gbps(int(numel), dtype=act_dtype, src=src_global, dst=dst_global, iters=20)
            r = dist.get_rank()
            if gbps is not None and r in (src_global, dst_global):
                role = "src" if r == src_global else "dst"
                Tcomm_ms = (P_bytes / (gbps * (1024 ** 3))) * 1e3
                logger.info(
                    f"[calib][rank {r} {role}] PP p2p {s}->{s+1}: ~{gbps:.1f} GB/s; "
                    f"payload≈{P_bytes/1e6:.2f} MB; T_comm≈{Tcomm_ms:.2f} ms "
                    f"(dtype={str(act_dtype).split('.')[-1]})"
                )
    except Exception as e:
        logger.warning(f"[calib] PP p2p calibration skipped: {e}")


def run_block_calibration_after_build(model_parts, model_args, job_config):
    """
    TFLOPs/s using a real block on THIS rank (simplest & robust).
    Call only AFTER self.model_parts exists & weights are moved/initialized.
    """
    try:
        mod = model_parts[0]
        # pick the first layer if available; otherwise use the module itself
        block = None
        if hasattr(mod, "layers"):
            it = mod.layers.items() if hasattr(mod.layers, "items") else enumerate(mod.layers)
            for _, m in it:
                block = m
                break
        if block is None:
            block = mod

        B = int(job_config.training.local_batch_size)
        T = int(job_config.training.seq_len)
        H = int(_infer_hidden(model_args) or 256)

        # supply freqs_cis only if forward() wants it
        fkw = {}
        if "freqs_cis" in set(inspect.signature(block.forward).parameters.keys()):
            n_heads = int(getattr(model_args, "n_heads", 16))
            head_dim = max(1, H // n_heads)
            theta = float(getattr(model_args, "rope_theta", 500000))
            device = next(block.parameters()).device
            fkw["freqs_cis"] = precompute_freqs_cis_llama(
                head_dim=head_dim, seqlen=T, theta=theta, device=device, dtype=torch.float32
            )

        tflops = measure_block_tflops(block=block, bsz=B, seqlen=T, hidden=H, forward_kwargs=fkw)
        r = dist.get_rank() if dist.is_initialized() else 0
        logger.info(f"[calib] rank{r} ~{tflops:.1f} TFLOPs/s on real block (bsz={B}, seq={T}, h={H})")
        return float(tflops)
    except Exception as e:
        r = dist.get_rank() if dist.is_initialized() else 0
        logger.warning(f"[calib] rank{r} block calibration skipped: {e}")
        return None

