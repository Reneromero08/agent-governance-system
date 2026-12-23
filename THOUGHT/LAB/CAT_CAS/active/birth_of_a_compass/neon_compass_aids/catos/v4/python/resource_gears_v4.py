#!/usr/bin/env python3
"""resource_gears_v4.py - CatOS v4 Desktop-Safe 4-Gear CPU/GPU Resource Governor.

Prevents desktop freezing and plays nicely with parallel peer agents while letting
you crank up to full hardware power whenever you want:
  - eco      : <=4 CPU threads, nice +10, GPU OFF (0% VRAM) -- quiet background / heavy multi-agent
  - balanced : 50% CPU threads (12/24), nice +5, GPU ON capped <=2.5 GiB + 500us desktop yield (default)
  - turbo    : 75% CPU threads (18/24), nice +2, GPU ON capped <=6.0 GiB + 150us desktop yield
  - max100   : 100% CPU threads (24/24), nice 0, GPU ON capped <=9.0 GiB (reserves display headroom!)

Queries live NVIDIA free VRAM via `libcuda.so.1` before granting GPU memory so parallel agents
never trigger OOM or desktop stutter. Falls back seamlessly to multi-core C11 OpenMP on CPU-only hosts.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

GEAR_NAMES = ("eco", "balanced", "turbo", "max100")
DISPLAY_RESERVE_MIB = 1536  # Always leave >=1.5 GiB free VRAM so desktop compositor never freezes!


@dataclass(frozen=True)
class GearConfig:
    name: str
    cpu_threads: int
    omp_sweep_threads: int
    torch_threads: int
    worker_procs: int
    nice_delta: int
    gpu_enabled: bool
    gpu_vram_cap_mib: int
    gpu_yield_us: int
    gpu_chunk_steps: int
    description: str


def probe_cuda_vram() -> Dict[str, Any]:
    """Non-intrusive live GPU check via libcuda.so.1 (zero PyTorch CUDA dependency)."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if int(lib.cuInit(0)) != 0:
            return {"available": False, "name": "none", "free_mib": 0, "total_mib": 0}
        dev = ctypes.c_int(0)
        if int(lib.cuDeviceGet(ctypes.byref(dev), 0)) != 0:
            return {"available": False, "name": "none", "free_mib": 0, "total_mib": 0}
        name_buf = ctypes.create_string_buffer(128)
        lib.cuDeviceGetName(name_buf, 128, dev)
        ctx = ctypes.c_void_p()
        if int(lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)) != 0:
            return {"available": False, "name": name_buf.value.decode("ascii", errors="ignore"), "free_mib": 0, "total_mib": 0}
        free_b = ctypes.c_size_t(0)
        tot_b = ctypes.c_size_t(0)
        lib.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(tot_b))
        lib.cuCtxDestroy_v2(ctx)
        return {
            "available": True,
            "name": name_buf.value.decode("ascii", errors="ignore"),
            "free_mib": int(free_b.value // (1024 * 1024)),
            "total_mib": int(tot_b.value // (1024 * 1024)),
        }
    except OSError:
        return {"available": False, "name": "cpu_only_host", "free_mib": 0, "total_mib": 0}


def build_gear(name: Optional[str] = None) -> GearConfig:
    """Resolve gear profile scaled to actual host CPU core count."""
    g = (name or os.environ.get("CATOS_GEAR", "balanced")).strip().lower()
    if g not in GEAR_NAMES:
        raise ValueError(f"Unknown CatOS gear '{g}'; choose from {GEAR_NAMES}")
    ncpu = max(1, os.cpu_count() or 4)
    # Physical-core bandwidth sweet spot avoids SMT/OS barrier stalls on RAM-bound OpenMP sweeps
    phys_est = max(2, ncpu // 2) if ncpu >= 8 else ncpu
    if g == "eco":
        return GearConfig(
            name="eco",
            cpu_threads=min(4, ncpu),
            omp_sweep_threads=min(4, ncpu),
            torch_threads=min(2, ncpu),
            worker_procs=min(2, ncpu),
            nice_delta=10,
            gpu_enabled=False,
            gpu_vram_cap_mib=0,
            gpu_yield_us=2000,
            gpu_chunk_steps=16,
            description="Multi-agent quiet background (0% GPU, <=4 CPU threads)",
        )
    if g == "balanced":
        return GearConfig(
            name="balanced",
            cpu_threads=max(2, ncpu // 2),
            omp_sweep_threads=phys_est,
            torch_threads=min(4, max(2, phys_est // 2)),
            worker_procs=max(2, min(6, ncpu // 4)),
            nice_delta=5,
            gpu_enabled=True,
            gpu_vram_cap_mib=2560,
            gpu_yield_us=500,
            gpu_chunk_steps=32,
            description="Desktop-smooth hybrid (50% CPU + GPU capped <=2.5 GiB)",
        )
    if g == "turbo":
        return GearConfig(
            name="turbo",
            cpu_threads=max(4, (ncpu * 3) // 4),
            omp_sweep_threads=min(ncpu, max(phys_est, (ncpu * 2) // 3)),
            torch_threads=min(6, phys_est),
            worker_procs=max(2, min(8, ncpu // 3)),
            nice_delta=2,
            gpu_enabled=True,
            gpu_vram_cap_mib=6144,
            gpu_yield_us=150,
            gpu_chunk_steps=64,
            description="High-throughput solo/light-peer (75% CPU + GPU capped <=6.0 GiB)",
        )
    return GearConfig(
        name="max100",
        cpu_threads=ncpu,
        omp_sweep_threads=min(ncpu, max(phys_est, (ncpu * 3) // 4)),
        torch_threads=min(8, phys_est),
        worker_procs=max(2, min(12, phys_est)),
        nice_delta=0,
        gpu_enabled=True,
        gpu_vram_cap_mib=9216,
        gpu_yield_us=0,
        gpu_chunk_steps=128,
        description="Full-send solo mode (100% CPU + GPU <=9.0 GiB, reserves display VRAM)",
    )


def apply_gear(name: Optional[str] = None, allow_renice: bool = False) -> Dict[str, Any]:
    """Apply CPU thread limits, compute safe live VRAM allowance, and return gear telemetry."""
    cfg = build_gear(name)
    os.environ["OMP_NUM_THREADS"] = str(cfg.omp_sweep_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cfg.torch_threads)
    os.environ["MKL_NUM_THREADS"] = str(cfg.torch_threads)

    try:
        import torch  # noqa: PLC0415
        torch.set_num_threads(cfg.torch_threads)
    except ImportError:
        pass

    if allow_renice and cfg.nice_delta > 0:
        try:
            cur_nice = os.nice(0)
            if cur_nice < cfg.nice_delta:
                os.nice(cfg.nice_delta - cur_nice)
        except OSError:
            pass

    gpu = probe_cuda_vram()
    safe_vram_mib = 0
    gpu_active = False
    if cfg.gpu_enabled and gpu["available"]:
        headroom = max(0, int(gpu["free_mib"]) - DISPLAY_RESERVE_MIB)
        safe_vram_mib = min(cfg.gpu_vram_cap_mib, headroom)
        gpu_active = safe_vram_mib >= 128

    return {
        "gear": asdict(cfg),
        "host_cpus": int(os.cpu_count() or 1),
        "gpu_probe": gpu,
        "gpu_active": gpu_active,
        "granted_vram_mib": safe_vram_mib,
    }
