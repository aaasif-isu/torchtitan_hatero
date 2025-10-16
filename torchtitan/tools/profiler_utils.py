# torchtitan/tools/profiler_utils.py
from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.distributed as dist

# Optional logger (kept soft to avoid hard dependency if paths change)
try:
    from torchtitan.tools.logging import logger
except Exception:  # pragma: no cover
    class _NullLogger:
        def info(self, *a, **kw): pass
        def warning(self, *a, **kw): pass
    logger = _NullLogger()  # type: ignore


# Types
HookHandle = torch.utils.hooks.RemovableHandle
HookList   = List[HookHandle]
FwdMap     = Dict[str, List[float]]
BwdMap     = Dict[str, List[float]]


# -------------------------------
# 1) Attach timers to each block
# -------------------------------
def attach_layer_timers(module: nn.Module, prefix: str = "layers") -> Tuple[HookList, FwdMap, BwdMap]:
    """
    Attach CUDA-event timers to each transformer block under `module.<prefix>`
    or any submodules matching "<prefix>.<N>". Falls back to a heuristic scan
    for common block types if the prefix isn't present.

    Returns: (hook_handles, forward_ms_map, backward_ms_map)
    """
    hooks: HookList = []
    fwd_ms: FwdMap = {}
    bwd_ms: BwdMap = {}

    def _add_block(block: nn.Module, name: str) -> None:
        # Forward timers
        def _pre(m: nn.Module, _inp):
            m.__tt_t0 = torch.cuda.Event(enable_timing=True)
            m.__tt_t1 = torch.cuda.Event(enable_timing=True)
            m.__tt_t0.record()

        def _post(m: nn.Module, _inp, _out):
            m.__tt_t1.record()
            m.__tt_t1.synchronize()
            ms = m.__tt_t0.elapsed_time(m.__tt_t1)
            fwd_ms.setdefault(name, []).append(ms)
            if hasattr(m, "__tt_t0"): delattr(m, "__tt_t0")
            if hasattr(m, "__tt_t1"): delattr(m, "__tt_t1")

        h1 = block.register_forward_pre_hook(_pre)
        h2 = block.register_forward_hook(_post)

        # Backward timers (aggregate per block)
        def _full_bwd(m: nn.Module, gin, gout):
            if not hasattr(m, "__tt_bt0"):
                m.__tt_bt0 = torch.cuda.Event(enable_timing=True)
                m.__tt_bt1 = torch.cuda.Event(enable_timing=True)
                m.__tt_bt0.record()
            m.__tt_bt1.record()
            m.__tt_bt1.synchronize()
            ms = m.__tt_bt0.elapsed_time(m.__tt_bt1)
            bwd_ms.setdefault(name, []).append(ms)
            if hasattr(m, "__tt_bt0"): delattr(m, "__tt_bt0")
            if hasattr(m, "__tt_bt1"): delattr(m, "__tt_bt1")
            return gin

        h3 = block.register_full_backward_hook(_full_bwd)

        hooks.extend([h1, h2, h3])

    # Case A: module.<prefix> is a ModuleList (fast path)
    blocks = None
    if prefix and "." not in prefix:
        blocks = getattr(module, prefix, None)
    if isinstance(blocks, nn.ModuleList):
        for i, blk in enumerate(blocks):
            _add_block(blk, f"{prefix}.{int(i)}")
        return hooks, fwd_ms, bwd_ms

    # Case B: scan named_modules() for "<prefix>.<N>" (supports nested like "transformer.h")
    if prefix:
        pat = re.compile(rf"^{re.escape(prefix)}\.(\d+)$")
        matched = False
        for name, sub in module.named_modules():
            if pat.match(name):
                _add_block(sub, name)
                matched = True
        if matched:
            return hooks, fwd_ms, bwd_ms

    # Case C: heuristic fallback — anything that looks like a decoder block
    #   (common names or presence of attention + MLP)
    for name, sub in module.named_modules():
        cls = type(sub).__name__
        looks_like_block = (
            (hasattr(sub, "attention") and (hasattr(sub, "feed_forward") or hasattr(sub, "mlp")))
            or re.search(r"(Block|DecoderLayer|TransformerLayer|LlamaDecoderLayer|GPT.*Block)", cls) is not None
        )
        if looks_like_block and len(list(sub.children())) > 0:
            _add_block(sub, name)

    return hooks, fwd_ms, bwd_ms


# ----------------------------------------
# 2) FLOPs estimate + TFLOPs/s per layer
# ----------------------------------------
def _avg(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def summarize_layer_tflops(
    fwd_ms: FwdMap,
    bwd_ms: BwdMap,
    B: int,
    S: int,
    H: int,
    Nh: int,
    alpha: float = 3.0,
):
    """
    Estimate per-layer training FLOPs and TFLOPs/s using standard decoder-block math.

    Forward FLOPs per block (approx):
        24 * B * S * H^2   +   4 * B * S^2 * H

    Training FLOPs ~= alpha * forward_FLOPs  (alpha≈3.0 when activation checkpointing is on).
    """
    # Protect against missing dims
    if any(x <= 0 for x in [B, S, H]):
        return []

    flops_fwd = 24 * B * S * (H ** 2) + 4 * B * (S ** 2) * H
    flops_train = alpha * flops_fwd

    # sort by trailing integer if present; else keep stable order
    def _trail_idx(n: str) -> int:
        m = re.findall(r"(\d+)$", n)
        return int(m[0]) if m else 10**9

    rows = []
    names = sorted(set(list(fwd_ms.keys()) + list(bwd_ms.keys())), key=_trail_idx)
    for name in names:
        t_ms = _avg(fwd_ms.get(name, [])) + _avg(bwd_ms.get(name, []))
        tflops_s = (flops_train / 1e12) / (t_ms / 1e3) if t_ms > 0 else 0.0
        rows.append((name, int(flops_train), t_ms, tflops_s))
    return rows


# ------------------------
# 3) Dump TSV per part
# ------------------------
def dump_layer_timers_tsv(
    base_folder: str,
    leaf_folder: str,
    fwd_maps: List[FwdMap],
    bwd_maps: List[BwdMap],
    B: int,
    S: int,
    H: int,
    Nh: int,
    alpha: float = 3.0,
) -> List[str]:
    """
    Write per-layer timing + TFLOPs/s to TSV for each local pipeline part.
    Returns list of file paths written.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    out_paths: List[str] = []
    dump_dir = os.path.join(base_folder, "per_layer_timers", leaf_folder)
    os.makedirs(dump_dir, exist_ok=True)

    for part_idx, (fwd_ms, bwd_ms) in enumerate(zip(fwd_maps, bwd_maps)):
        rows = summarize_layer_tflops(fwd_ms, bwd_ms, B, S, H, Nh, alpha)
        path = os.path.join(dump_dir, f"rank{rank}_part{part_idx}_per_layer.tsv")
        with open(path, "w") as f:
            f.write("layer\tFLOPs_total(est)\tms\tTFLOPs_per_s\n")
            for name, flp, ms, tps in rows:
                f.write(f"{name}\t{flp}\t{ms:.3f}\t{tps:.2f}\n")
        out_paths.append(path)

    return out_paths


# ---------------------------------------------------
# 4) One-liners to call from your Trainer
# ---------------------------------------------------
def init_layer_timers(trainer) -> None:
    """
    ONE-LINER #1 (call in Trainer.__init__ after self.model_parts exist):
        from torchtitan.tools.profiler_utils import init_layer_timers
        init_layer_timers(self)

    Auto-discovers block containers and attaches timers to each local stage.
    """
    trainer._layer_timer_hooks: HookList = []
    trainer._fwd_ms_maps: List[FwdMap] = []
    trainer._bwd_ms_maps: List[BwdMap] = []

    prof_cfg = getattr(trainer.job_config, "profiling", None)
    if not (prof_cfg and getattr(prof_cfg, "enable_profiling", False)):
        logger.info("[per-layer] profiling disabled; timers not attached")
        return

    parts = trainer.model_parts if getattr(trainer.parallel_dims, "pp_enabled", False) else [trainer.model_parts[0]]

    # Try several common prefixes, then fallback heuristics
    candidate_prefixes = ["layers", "blocks", "transformer.h", "model.layers", ""]
    total_hooks = 0
    for part in parts:
        hooks: HookList = []
        fwd_map: FwdMap = {}
        bwd_map: BwdMap = {}
        for pref in candidate_prefixes:
            hooks, fwd_map, bwd_map = attach_layer_timers(part, prefix=pref)
            if hooks:
                break  # success with this prefix
        trainer._layer_timer_hooks += hooks
        trainer._fwd_ms_maps.append(fwd_map)
        trainer._bwd_ms_maps.append(bwd_map)
        total_hooks += len(hooks)

    logger.info(f"[per-layer] attached {total_hooks} hooks across {len(parts)} part(s)")

def init_layer_timers_on_model(trainer, root_model, prefixes=("layers","blocks","transformer.h","model.layers")):
    """
    Attach per-layer timers to the *root* model before pipelining,
    so hooks remain on the actual decoder blocks even after partitioning.
    Use this instead of init_layer_timers(self) if your pipeliner dispatches
    into root submodules via FQNs (e.g., 'layers.0', 'layers.1', ...).
    """
    trainer._layer_timer_hooks = []
    trainer._fwd_ms_maps = []
    trainer._bwd_ms_maps = []

    prof_cfg = getattr(trainer.job_config, "profiling", None)
    if not (prof_cfg and getattr(prof_cfg, "enable_profiling", False)):
        return

    # Attach once on the root model; we’ll treat the whole thing as one “part”.
    for pref in list(prefixes) + [""]:
        hooks, fwd_ms, bwd_ms = attach_layer_timers(root_model, prefix=pref)
        if hooks:
            trainer._layer_timer_hooks += hooks
            trainer._fwd_ms_maps.append(fwd_ms)
            trainer._bwd_ms_maps.append(bwd_ms)
            try:
                from torchtitan.tools.logging import logger
                logger.info(f"[per-layer] (root) attached {len(hooks)} hooks using prefix='{pref}'")
            except Exception:
                pass
            break


def maybe_dump_layer_tsv(trainer, step_num: int) -> None:
    """
    ONE-LINER #2 (call in Trainer.train() right after torch_profiler.step()):
        from torchtitan.tools.profiler_utils import maybe_dump_layer_tsv
        maybe_dump_layer_tsv(self, torch_profiler.step_num)

    Dumps once per profiling cycle (uses job_config.profiling.profile_freq).
    """
    prof_cfg = getattr(trainer.job_config, "profiling", None)
    if not (prof_cfg and getattr(prof_cfg, "enable_profiling", False)):
        return

    profile_freq = int(getattr(prof_cfg, "profile_freq", 1))
    if step_num % profile_freq != 0:
        return

    # Derive model dims
    B  = int(trainer.job_config.training.local_batch_size)
    S  = int(trainer.job_config.training.seq_len)
    H  = int(getattr(trainer.model_args, "hidden_size", 0)
             or getattr(trainer.model_args, "n_embd", 0)
             or getattr(trainer.model_args, "dim", 0))
    Nh = int(getattr(trainer.model_args, "n_heads", 0)
             or getattr(trainer.model_args, "num_heads", 0))

    chkpt_on = bool(getattr(trainer.job_config.training, "activation_checkpointing", True))
    alpha = 3.0 if chkpt_on else 2.5

    leaf = f"iter_{step_num}"
    paths = dump_layer_timers_tsv(
        base_folder=trainer.job_config.job.dump_folder,
        leaf_folder=leaf,
        fwd_maps=trainer._fwd_ms_maps,
        bwd_maps=trainer._bwd_ms_maps,
        B=B, S=S, H=H, Nh=Nh, alpha=alpha,
    )

    for p in paths:
        logger.info(f"[per-layer] wrote {p}")
