# torchtitan/tools/per_layer_flops.py
from __future__ import annotations
import json, os, re
from typing import Dict, Iterable, Optional, Tuple, Union

import torch
from fvcore.nn import FlopCountAnalysis

# ---- patterns we auto-detect for layers ----
_LAYER_PATTERNS = [
    r"^layers\.(\d+)",            # LLaMA-style
    r"^blocks\.(\d+)",            # NeoX-style
    r"^transformer\.h\.(\d+)",    # GPT-2/HF
    r"^model\.layers\.(\d+)",     # some wrappers
]
_LAYER_RE = [re.compile(p) for p in _LAYER_PATTERNS]

def _auto_prefix(keys: Iterable[str]) -> Optional[str]:
    for pat in _LAYERS_RE:
        for k in keys:
            if pat.match(k):
                # return the literal prefix before ".(\\d+)"
                return pat.pattern.split(r"\(")[0].lstrip("^").rstrip("\\.")
    return None

def _sum_to_layer_totals(by_module: Dict[str, int], layer_prefix: str) -> Dict[str, int]:
    """Sum any submodule FLOPs that start with '{prefix}.{N}' into '{prefix}.{N}'."""
    out: Dict[str, int] = {}
    pref = re.compile(rf"^{re.escape(layer_prefix)}\.(\d+)")
    for name, v in by_module.items():
        m = pref.match(name)
        if m:
            key = f"{layer_prefix}.{m.group(1)}"
            out[key] = out.get(key, 0) + int(v)
    return out

def _save_kv(d: Dict[str, int], out_path: str) -> str:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if out_path.endswith(".tsv"):
        with open(out_path, "w") as f:
            f.write("layer\tFLOPs\n")
            for k in sorted(d, key=lambda s: int(re.findall(r"(\d+)$", s)[0]) if re.findall(r"(\d+)$", s) else 10**9):
                f.write(f"{k}\t{d[k]}\n")
    else:
        with open(out_path, "w") as f:
            json.dump(dict(sorted(d.items(), key=lambda kv: int(re.findall(r'(\d+)$', kv[0])[0]) if re.findall(r'(\d+)$', kv[0]) else 10**9)), f, indent=2)
    return out_path

# ----------------------------- PUBLIC API -------------------------------- #

def compute_per_layer_totals(
    model: torch.nn.Module,
    inputs: Optional[Union[Tuple, torch.Tensor]] = None,
    kwargs: Optional[dict] = None,
    *,
    layer_prefix: Optional[str] = None,
    alpha: Optional[float] = None,   # e.g., 3.0 to approximate training FLOPs
) -> Dict[str, int]:
    """
    Return a dict like {'layers.0': FLOPs, 'layers.1': FLOPs, ...}.
    Uses fvcore to get forward FLOPs; if alpha is set, scales values (e.g., to training FLOPs).
    Auto-detects layer prefix if not provided; if detection fails, returns per-module totals (never empty).
    """
    model.eval()
    if inputs is None:
        inputs = tuple()
    if not isinstance(inputs, tuple):
        inputs = (inputs,)

    with torch.no_grad():
        fca = FlopCountAnalysis(model, inputs if kwargs is None else (inputs, kwargs))
        fca.unsupported_ops_warnings(False)

        # raw per-submodule forward FLOPs
        by_module: Dict[str, int] = {k: int(v) for k, v in fca.by_module().items()}
        if not by_module:
            # keep at least a total to avoid empties
            by_module = {"__TOTAL__": int(fca.total())}

        # choose layer prefix
        if layer_prefix is None:
            layer_prefix = _auto_prefix(by_module.keys())

        # group into clean layer totals; fallback to per-module if no match
        per_layer = _sum_to_layer_totals(by_module, layer_prefix) if layer_prefix else {}
        if not per_layer:
            per_layer = by_module  # fallback: better than returning empty

        if alpha is not None:
            per_layer = {k: int(v * float(alpha)) for k, v in per_layer.items()}

        # stable sort by trailing integer if present
        def _k(s: str):
            m = re.findall(r"(\d+)$", s)
            return (0, int(m[0])) if m else (1, s)
        return dict(sorted(per_layer.items(), key=lambda kv: _k(kv[0])))

def compute_and_save_per_layer_totals(
    model: torch.nn.Module,
    inputs: Optional[Union[Tuple, torch.Tensor]] = None,
    kwargs: Optional[dict] = None,
    *,
    out_path: str = "outputs/per_layer_flops.json",
    layer_prefix: Optional[str] = None,
    alpha: Optional[float] = None,
) -> Dict[str, int]:
    """
    ONE CALL: compute per-layer FLOPs (forward-only or scaled) and save to JSON/TSV.
    Returns the dict that was saved.
    """
    per_layer = compute_per_layer_totals(
        model, inputs, kwargs, layer_prefix=layer_prefix, alpha=alpha
    )
    _save_kv(per_layer, out_path)
    return per_layer
