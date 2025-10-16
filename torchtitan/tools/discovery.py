# torchtitan/tools/discovery.py
from __future__ import annotations
import json, os, socket, time, platform, shutil, subprocess
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist

# ----------------- Optional NVML (best-effort) -----------------
try:
    import pynvml
    try:
        pynvml.nvmlInit()
        _HAS_NVML = True
    except Exception:
        _HAS_NVML = False
except Exception:
    pynvml = None  # type: ignore
    _HAS_NVML = False

def _nvml_safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default

def _resolve_physical_index(local_idx: int) -> int:
    """
    Map LOCAL_RANK (CUDA device index within the process) to the physical GPU index
    when CUDA_VISIBLE_DEVICES is set.
    """
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis:
        try:
            return int(vis.split(",")[local_idx].strip())
        except Exception:
            pass
    return local_idx

# ----------------- Dataclasses -----------------
@dataclass
class GpuInfo:
    local_index: int
    name: str
    capability: str
    sm_count: int
    total_mem_gib: float
    free_mem_gib: float
    pci_bus_id: Optional[str] = None
    nvlink_links: Optional[int] = None
    mig_mode: Optional[str] = None
    pstate: Optional[str] = None
    sm_clock_mhz: Optional[int] = None
    mem_clock_mhz: Optional[int] = None
    power_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    temperature_c: Optional[int] = None

@dataclass
class RankInfo:
    rank: int
    world_size: int
    local_rank: int
    node: str
    pid: int
    cuda_driver: Optional[str]
    torch_cuda: Optional[str]
    torch_version: str
    gpu: Any  # keep flexible (dict or GpuInfo)

# ----------------- Helpers -----------------
def _smi_query(local_idx: int) -> Dict[str, Any]:
    """
    Query telemetry via `nvidia-smi`. Returns {} if smi unavailable or fails.
    """
    if shutil.which("nvidia-smi") is None:
        return {}
    gpu_id = _resolve_physical_index(local_idx)
    cmd = [
        "nvidia-smi",
        "--query-gpu=pstate,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
        "--format=csv,noheader,nounits",
        "-i", str(gpu_id),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=2.0).stdout.strip()
        if not out:
            return {}
        parts = [p.strip() for p in out.split(",")]
        if len(parts) < 6:
            return {}
        pstate, sm, mem, pwr, plim, temp = parts[:6]
        return {
            "pstate": pstate or None,
            "sm_clock_mhz": int(sm) if sm else None,
            "mem_clock_mhz": int(mem) if mem else None,
            "power_w": float(pwr) if pwr else None,
            "power_limit_w": float(plim) if plim else None,
            "temperature_c": int(temp) if temp else None,
        }
    except Exception:
        return {}

def _gpu_info(local_idx: int) -> Dict[str, Any]:
    """
    Return a dict of GPU facts. Never raises if telemetry is unavailable.
    """
    assert torch.cuda.is_available(), "CUDA is required for discovery"
    with torch.cuda.device(local_idx):
        name = torch.cuda.get_device_name(local_idx)
        cc = torch.cuda.get_device_capability(local_idx)
        capability = f"{cc[0]}.{cc[1]}"
        props = torch.cuda.get_device_properties(local_idx)
        sm_count = getattr(props, "multi_processor_count", 0)
        # PyTorch 2.3+ has torch.cuda.mem_get_info()
        free_b, total_b = torch.cuda.mem_get_info()
    base: Dict[str, Any] = {
        "name": name,
        "capability": capability,
        "sm_count": int(sm_count),
        "free_mem_gib": free_b / (1024 ** 3),
        "total_mem_gib": total_b / (1024 ** 3),
        "pci_bus_id": None,
        "nvlink_links": None,
        "mig_mode": None,
        "pstate": None,
        "sm_clock_mhz": None,
        "mem_clock_mhz": None,
        "power_w": None,
        "power_limit_w": None,
        "temperature_c": None,
    }

    # Best-effort NVML enrichment
    if _HAS_NVML:
        phys = _resolve_physical_index(local_idx)
        h = _nvml_safe(lambda: pynvml.nvmlDeviceGetHandleByIndex(phys))
        if h is not None:
            base["pstate"] = str(_nvml_safe(lambda: pynvml.nvmlDeviceGetPerformanceState(h)))
            base["sm_clock_mhz"] = _nvml_safe(lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
            base["mem_clock_mhz"] = _nvml_safe(lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM))
            power_mw = _nvml_safe(lambda: pynvml.nvmlDeviceGetPowerUsage(h))
            plimit_mw = _nvml_safe(lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(h))
            base["power_w"] = round(power_mw / 1000.0, 1) if power_mw is not None else None
            base["power_limit_w"] = round(plimit_mw / 1000.0, 1) if plimit_mw is not None else None
            base["temperature_c"] = _nvml_safe(lambda: pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
            # NVLink (optional)
            try:
                nlinks = _nvml_safe(lambda: pynvml.nvmlDeviceGetMaxNvLinkLinks(h))
                if isinstance(nlinks, int):
                    active = 0
                    for i in range(nlinks):
                        if _nvml_safe(lambda: pynvml.nvmlDeviceGetNvLinkState(h, i), False):
                            active += 1
                    base["nvlink_links"] = active
            except Exception:
                pass
            # MIG mode (optional)
            try:
                Conf = _nvml_safe(lambda: pynvml.nvmlDeviceGetMigMode(h))
                if isinstance(Conf, tuple) and len(Conf) >= 1:
                    base["mig_mode"] = str(Conf[0])
            except Exception:
                pass
            # PCI bus id (optional)
            try:
                pci = _nvml_safe(lambda: pynvml.nvmlDeviceGetPciInfo_v3(h))
                if pci and hasattr(pci, "busId"):
                    base["pci_bus_id"] = pci.busId.decode() if isinstance(pci.busId, bytes) else str(pci.busId)
            except Exception:
                pass

    # Fallback to nvidia-smi if telemetry still missing
    if base["pstate"] is None:
        smi = _smi_query(local_idx)
        if smi:
            base.update({k: smi.get(k, base[k]) for k in smi})

    return base

# ----------------- Public API -----------------
def quick_discover(save_dir: Optional[str] = None) -> Dict[str, Any]:
    """Collect per-rank, per-GPU static facts. Cheap and safe."""
    assert torch.distributed.is_initialized()
    r = dist.get_rank()
    ws = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    node = socket.gethostname()

    torch.cuda.set_device(local_rank)
    info = RankInfo(
        rank=r,
        world_size=ws,
        local_rank=local_rank,
        node=node,
        pid=os.getpid(),
        cuda_driver=os.environ.get("CUDA_DRIVER_VERSION"),
        torch_cuda=getattr(torch.version, "cuda", None),
        torch_version=torch.__version__,
        gpu=_gpu_info(local_rank),  # dict is fine; we keep RankInfo.gpu as Any
    )

    # Gather to all (robust) then let rank0 write once
    gathered: List[List[Dict[str, Any]]] = [None] * ws  # type: ignore
    dist.all_gather_object(gathered, [asdict(info)])
    flat = [x for sub in gathered for x in sub]

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "backend": dist.get_backend(),
        "env": {
            "MASTER_ADDR": os.environ.get("MASTER_ADDR"),
            "MASTER_PORT": os.environ.get("MASTER_PORT"),
            "NCCL_IB_HCA": os.environ.get("NCCL_IB_HCA"),
            "NCCL_SOCKET_IFNAME": os.environ.get("NCCL_SOCKET_IFNAME"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "ranks": flat,
    }

    if r == 0 and save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "discovery_manifest.json")
        with open(path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[discovery] wrote {path}")

    return manifest

def pretty_print_manifest(manifest: dict, rank: int):
    if rank != 0:
        return
    print("\n[discovery] ===== Hardware Manifest =====")
    print(f"created_at: {manifest.get('created_at')} | backend: {manifest.get('backend')}")
    env = manifest.get("env", {})
    print(f"MASTER_ADDR={env.get('MASTER_ADDR')}  MASTER_PORT={env.get('MASTER_PORT')}")
    # group by node
    by_node: Dict[str, List[Dict[str, Any]]] = {}
    for r in manifest["ranks"]:
        key = r["node"]
        by_node.setdefault(key, []).append(r)
    for node, items in by_node.items():
        items = sorted(items, key=lambda x: x["rank"])
        line = []
        for r in items:
            g = r["gpu"]
            line.append(
                f"rank{r['rank']}(local{r['local_rank']}): {g['name']} cc{g['capability']} "
                f"{g['free_mem_gib']:.1f}/{g['total_mem_gib']:.1f}GiB "
                f"pstate={g.get('pstate')} sm={g.get('sm_clock_mhz')}MHz mem={g.get('mem_clock_mhz')}MHz "
                f"power={g.get('power_w')}W/{g.get('power_limit_w')}W temp={g.get('temperature_c')}C "
                f"nvlinks={g.get('nvlink_links')}"
            )
        print(f"{node}: " + " | ".join(line))
    print("[discovery] =================================\n")
