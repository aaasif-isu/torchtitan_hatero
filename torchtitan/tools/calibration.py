# torchtitan/tools/calibration.py
from __future__ import annotations
import torch, inspect
import torch.nn as nn
import torch.distributed as dist
import statistics

def _warmup():
    torch.cuda.synchronize()

def _measure(fn, iters: int = 7, repeats_per_iter: int = 10) -> float:
    """
    Run `fn()` multiple times per timing window to create enough work,
    use several windows, and return the *median* seconds per single fn() call.
    """
    # warmup to let clocks/driver settle
    for _ in range(5):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    secs_list = []
    for _ in range(iters):
        start.record()
        for _ in range(repeats_per_iter):
            fn()
        end.record()
        torch.cuda.synchronize()
        secs = start.elapsed_time(end) / 1000.0  # total seconds for repeats
        secs_list.append(secs / repeats_per_iter)
    return statistics.median(secs_list)

@torch.no_grad()
def _random_inputs(bsz, seqlen, hidden, device):
    x = torch.randn(bsz, seqlen, hidden, device=device, dtype=torch.bfloat16)
    y = torch.randint(0, 32000, (bsz, seqlen), device=device)
    return x, y

def _call_forward_with_supported_kwargs(mod: nn.Module, x: torch.Tensor, **maybe_kwargs):
    """Call mod.forward, passing only kwargs that its signature accepts."""
    sig = inspect.signature(mod.forward)
    accepts = set(sig.parameters.keys())
    accepts.discard("self")
    use = {k: v for k, v in maybe_kwargs.items() if k in accepts}
    return mod.forward(x, **use)

@torch.no_grad()
def precompute_freqs_cis_llama(head_dim: int, seqlen: int, theta: float, device, dtype):
    """
    LLaMA-style RoPE freqs_cis: shape [seqlen, head_dim//2], complex dtype.
    """
    t = torch.arange(seqlen, device=device, dtype=torch.float32)
    idx = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = theta ** (-idx / head_dim)
    freqs = torch.outer(t, inv_freq)               # (seqlen, head_dim/2)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex cis = cos + i sin
    return freqs_cis.to(torch.complex64)

def measure_block_tflops(
    block: nn.Module,
    bsz: int,
    seqlen: int,
    hidden: int,
    *,
    forward_kwargs: dict | None = None,
    pre_sleep_cycles: int = 0, 
) -> float:
    """
    Measures TFLOPs/s for one Transformer block (fwd+bwd via trivial scalar loss).
    Uses REAL forward kwargs (e.g., freqs_cis) — no proxies.
    """
    device = next(block.parameters()).device
    x, _ = _random_inputs(bsz, seqlen, hidden, device)
    x.requires_grad_(True)
    head = nn.Linear(hidden, 1, bias=False, device=device, dtype=torch.bfloat16)

    fk = forward_kwargs or {}

    def step():
        if pre_sleep_cycles:       
            torch.cuda._sleep(pre_sleep_cycles)
        x_ = x.detach().clone().requires_grad_(True)
        out = _call_forward_with_supported_kwargs(block, x_, **fk)
        s = head(out).mean()
        s.backward()
        x_.grad = None
        for p in block.parameters():
            if p.grad is not None:
                p.grad = None
        for p in head.parameters():
            if p.grad is not None:
                p.grad = None

    _warmup()
    secs = _measure(step, iters=10, repeats_per_iter=10)


    # rough FLOPs per token for attn+MLP: ~20*h^2; bwd ~= fwd
    flops = 20.0 * (hidden ** 2) * (bsz * seqlen) * 2.0
    return flops / secs / 1e12

def measure_allreduce_gbps(tensor_numel: int, dtype=torch.bfloat16, group=None) -> float:
    """
    Measures effective all-reduce bandwidth (GB/s) for a tensor of given size.
    Call after process groups exist.
    """
    import torch.distributed as dist
    world = dist.get_world_size(group=group)
    if world == 1:
        return float("inf")
    t = torch.empty(tensor_numel, device="cuda", dtype=dtype)
    dist.all_reduce(t, group=group)
    torch.cuda.synchronize()
    start = torch.cuda.Event(True); end = torch.cuda.Event(True)
    start.record(); dist.all_reduce(t, group=group); end.record()
    torch.cuda.synchronize()
    secs = start.elapsed_time(end) / 1000.0
    bytes_moved = 2 * (world - 1) / world * t.numel() * t.element_size()
    return bytes_moved / secs / (1024 ** 3)

def measure_p2p_gbps(numel: int, *, dtype=torch.bfloat16, src: int, dst: int, iters: int = 10) -> float | None:
    """
    Measures point-to-point bandwidth between two ranks (src -> dst).
    Call on *all* ranks; returns GB/s on src and dst, None elsewhere.
    """
    assert dist.is_initialized()
    rank = dist.get_rank()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.empty(numel, device=device, dtype=dtype)

    # Warmup
    if rank in (src, dst):
        dist.barrier()
        for _ in range(3):
            if rank == src:
                req = dist.isend(t, dst=dst)
                req.wait()
            elif rank == dst:
                req = dist.irecv(t, src=src)
                req.wait()
        torch.cuda.synchronize() if device == "cuda" else None

    # Timed loop
    if rank in (src, dst):
        start = torch.cuda.Event(True); end = torch.cuda.Event(True) if device == "cuda" else (None, None)
        dist.barrier()
        if device == "cuda": start.record()
        else: import time; t0 = time.perf_counter()

        for _ in range(iters):
            if rank == src:
                req = dist.isend(t, dst=dst)
                req.wait()
            else:  # dst
                req = dist.irecv(t, src=src)
                req.wait()

        if device == "cuda":
            end.record(); torch.cuda.synchronize()
            secs = start.elapsed_time(end) / 1000.0
        else:
            secs = time.perf_counter() - t0

        bytes_moved = numel * t.element_size() * iters
        gbps = bytes_moved / secs / (1024**3)
        return gbps
    else:
        dist.barrier()
        return None



#####

# # ---- add at bottom of torchtitan/tools/calibration.py ----
# import logging, inspect
# logger = logging.getLogger(__name__)

# def run_comm_calibration(parallel_dims, job_config, model_args):
#     """TP/DP all-reduce + PP P2P bandwidth (per-rank logs). Controlled by [debug] flags."""
#     if not dist.is_initialized():
#         return
#     if not getattr(getattr(job_config, "debug", object()), "enable_calibration", False):
#         return

#     r = dist.get_rank()
#     mesh = parallel_dims.world_mesh
#     tp_mesh = mesh["tp"] if parallel_dims.tp_enabled else None
#     dp_mesh = mesh["dp"] if parallel_dims.dp_enabled else None
#     pp_mesh = mesh["pp"] if parallel_dims.pp_enabled else None

#     tp_pg = getattr(tp_mesh, "process_group", None) if tp_mesh is not None else None
#     dp_pg = getattr(dp_mesh, "process_group", None) if dp_mesh is not None else None

#     hidden = (
#         getattr(model_args, "hidden_size", None)
#         or getattr(model_args, "n_embed", None)
#         or getattr(model_args, "n_embd", None)
#         or getattr(model_args, "dim", None)
#     )
#     tp_deg = parallel_dims.tp_degree if parallel_dims.tp_enabled else 1
#     model_probe = (hidden * hidden) // max(tp_deg, 1) if hidden is not None else None
#     probe_elems = max(model_probe or 0, 4 * 1024 * 1024)  # ~8 MiB bf16

#     try:
#         if tp_pg is not None or dp_pg is not None:
#             dist.barrier()
#         if tp_pg is not None:
#             g = measure_allreduce_gbps(probe_elems, group=tp_pg)
#             logger.info(f"[calib][rank {r}] TP all-reduce ~{g:.1f} GB/s (elems={probe_elems})")
#         if dp_pg is not None:
#             g = measure_allreduce_gbps(probe_elems, group=dp_pg)
#             logger.info(f"[calib][rank {r}] DP all-reduce ~{g:.1f} GB/s (elems={probe_elems})")
#     except Exception as e:
#         logger.warning(f"[calib][rank {r}] comm calibration skipped: {e}")

#     # PP P2P
#     try:
#         if pp_mesh is None or hidden is None:
#             return
#         mp = getattr(job_config.training, "mixed_precision_param", None)
#         if isinstance(mp, str) and mp.lower() in ("fp16", "half", "float16"):
#             act_dtype = torch.float16
#         else:
#             act_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
#         bpe = torch.empty((), dtype=act_dtype).element_size()

#         B = int(job_config.training.local_batch_size)
#         T = int(job_config.training.seq_len)
#         H = int(hidden)
#         payload = B * T * H * bpe
#         numel = max(1, payload // bpe)

#         dist.barrier()
#         pp_deg = pp_mesh.size()
#         for s in range(pp_deg - 1):
#             try:
#                 src = pp_mesh.get_global_rank((s,))
#                 dst = pp_mesh.get_global_rank((s + 1,))
#             except Exception:
#                 src, dst = s, s + 1

#             g = measure_p2p_gbps(int(numel), dtype=act_dtype, src=src, dst=dst, iters=20)
#             if g is not None and r in (src, dst):
#                 role = "src" if r == src else "dst"
#                 t_ms = (payload / (g * (1024**3))) * 1e3
#                 logger.info(f"[calib][rank {r} {role}] PP p2p {s}->{s+1}: ~{g:.1f} GB/s; "
#                             f"payload≈{payload/1e6:.2f} MB; T_comm≈{t_ms:.2f} ms "
#                             f"(dtype={str(act_dtype).split('.')[-1]})")
#     except Exception as e:
#         logger.warning(f"[calib][rank {r}] PP p2p calibration skipped: {e}")


# def run_block_calibration(model_parts, model_args, job_config):
#     """Approx TFLOPs/s on one local block (per-rank). Controlled by [debug] flags."""
#     if not getattr(getattr(job_config, "debug", object()), "enable_block_calibration", False):
#         return

#     r = dist.get_rank() if dist.is_initialized() else 0
#     try:
#         mod = model_parts[0]
#         # pick first layer on this rank
#         block = None
#         if hasattr(mod, "layers"):
#             it = mod.layers.items() if hasattr(mod.layers, "items") else enumerate(mod.layers)
#             for _, m in it:
#                 block = m
#                 break
#         if block is None:
#             block = mod

#         B = int(job_config.training.local_batch_size)
#         T = int(job_config.training.seq_len)
#         H = int(
#             getattr(model_args, "hidden_size", None)
#             or getattr(model_args, "n_embed", None)
#             or getattr(model_args, "n_embd", None)
#             or getattr(model_args, "dim", 256)
#         )

#         # pass freqs_cis only if the block’s forward needs it
#         fkw = {}
#         param_names = set(inspect.signature(block.forward).parameters.keys())
#         if "freqs_cis" in param_names:
#             n_heads = int(getattr(model_args, "n_heads", 16))
#             head_dim = max(1, H // n_heads)
#             theta = float(getattr(model_args, "rope_theta", 500000))
#             device = next(block.parameters()).device
#             fkw["freqs_cis"] = precompute_freqs_cis_llama(
#                 head_dim=head_dim, seqlen=T, theta=theta, device=device, dtype=torch.float32
#             )

#         tflops = measure_block_tflops(block=block, bsz=B, seqlen=T, hidden=H, forward_kwargs=fkw)
#         logger.info(f"[calib][rank {r}] block bsz={B} seq={T} h={H} → ~{tflops:.1f} TFLOPs/s (approx)")
#     except Exception as e:
#         logger.warning(f"[calib][rank {r}] block calibration skipped: {e}")
