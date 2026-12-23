#!/usr/bin/env python3
"""resource_gears_v4.py - CatOS v4 Self-Aware Fair-Share & 4-Gear CPU/GPU Governor.

Supports both automatic self-aware peer sharing (`auto`, default) and manual gears:
  - auto     : Self-aware fair-share across all running CatOS instances!
               Sets one desktop-safe ceiling (default 75% CPU = 18/24 threads, reserving
               >= 1.5 GiB display VRAM), senses live host load + free VRAM, auto-prunes
               crashed PIDs, and splits capacity 1/N dynamically:
                 1 instance  -> 100% of safe ceiling (e.g. 18 threads, full safe VRAM)
                 2 instances -> 1/2 each (9 threads, 1/2 safe VRAM)
                 3 instances -> 1/3 each (6 threads, 1/3 safe VRAM)
               Also provides a lightweight `fcntl.flock` GPU turn-taking lock so parallel
               instances share the RTX 3060 smoothly without desktop micro-stutter.
  - eco      : <=4 CPU threads, nice +10, GPU OFF (0% VRAM) -- quiet background override
  - balanced : 50% CPU threads (12/24), nice +5, GPU ON capped <=2.5 GiB + 500us yield
  - turbo    : 75% CPU threads (18/24), nice +2, GPU ON capped <=6.0 GiB + 150us yield
  - max100   : 100% CPU cap (18T SMT-tuned sweep), nice 0, GPU <=9.0 GiB (reserves display)
"""
from __future__ import annotations

import contextlib
import ctypes
import fcntl
import json
import os
import time
import uuid
import weakref
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

GEAR_NAMES = ("auto", "eco", "balanced", "turbo", "max100")
DISPLAY_RESERVE_MIB = 1536  # Always leave >=1.5 GiB free VRAM so desktop compositor never freezes!
DEFAULT_AUTO_CPU_PCT = 75   # Desktop-safe total CatOS ceiling across all instances (18/24 threads)
LEASE_STALE_SEC = 60.0

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
DEFAULT_LEASE_PATH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v4_leases.json"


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


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def probe_host_load() -> Dict[str, Any]:
    """Read live 1-min and 5-min host load average without external binaries."""
    ncpu = max(1, os.cpu_count() or 4)
    try:
        l1, l5, _ = os.getloadavg()
    except OSError:
        l1, l5 = 0.0, 0.0
    return {
        "ncpu": ncpu,
        "load_1m": round(float(l1), 2),
        "load_5m": round(float(l5), 2),
        "busy_ratio": round(float(l1) / ncpu, 3),
    }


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
            return {
                "available": False,
                "name": name_buf.value.decode("ascii", errors="ignore"),
                "free_mib": 0,
                "total_mib": 0,
            }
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


def _resolve_auto_limits(
    cpu_pct: Optional[int] = None,
    reserve_vram_mib: Optional[int] = None,
) -> Tuple[int, int]:
    pct_raw = cpu_pct if cpu_pct is not None else int(os.environ.get("CATOS_AUTO_CPU_PCT", str(DEFAULT_AUTO_CPU_PCT)))
    pct = max(25, min(95, int(pct_raw)))
    res_raw = (
        reserve_vram_mib
        if reserve_vram_mib is not None
        else int(os.environ.get("CATOS_RESERVE_VRAM_MIB", str(DISPLAY_RESERVE_MIB)))
    )
    res_mib = max(1024, int(res_raw))
    return pct, res_mib


def compute_auto_fair_share(
    active_peers: int,
    ncpu: int,
    host_load_1m: float,
    gpu_probe: Dict[str, Any],
    cpu_pct: Optional[int] = None,
    reserve_vram_mib: Optional[int] = None,
) -> Tuple[GearConfig, Dict[str, Any]]:
    """Pure deterministic 1/N fair-share budget allocator obeying desktop ceiling + live host load/VRAM."""
    pct, res_mib = _resolve_auto_limits(cpu_pct, reserve_vram_mib)
    n_peers = max(1, int(active_peers))
    ncpu_safe = max(1, int(ncpu))

    # 1. Desktop-safe total CatOS ceiling across ALL active instances
    safe_cpu_total = max(2, int(round(ncpu_safe * pct / 100.0)))
    # Physical-core/bandwidth sweet spot avoids 24T SMT barrier stalls on RAM-bound sweeps
    safe_omp_total = min(safe_cpu_total, max(2, (ncpu_safe * 3) // 4))

    # 2. Trim gently if external non-CatOS processes are heavily saturating CPU (> 70% load)
    ext_trimmed = 0
    eff_cpu_total = safe_cpu_total
    if host_load_1m > ncpu_safe * 0.70:
        excess = max(0.0, host_load_1m - max(1.0, n_peers * 1.5) - ncpu_safe * 0.45)
        floor_total = max(2, ncpu_safe // 4)
        eff_cpu_total = max(floor_total, int(round(safe_cpu_total - excess)))
        ext_trimmed = max(0, safe_cpu_total - eff_cpu_total)

    # 3. Exact 1/N fair-share split across live CatOS peers
    share_cpu = max(1, eff_cpu_total // n_peers)
    share_omp = max(1, min(share_cpu, safe_omp_total // n_peers))
    share_torch = max(1, min(4, share_cpu))
    share_workers = max(1, min(6, share_cpu // 2)) if share_cpu >= 4 else 1

    # 4. Live VRAM fair-share strictly above the desktop display reserve
    gpu_avail = bool(gpu_probe.get("available", False))
    free_mib = int(gpu_probe.get("free_mib", 0)) if gpu_avail else 0
    safe_vram_total = max(0, free_mib - res_mib) if gpu_avail else 0
    share_vram = safe_vram_total // n_peers
    gpu_enabled = bool(gpu_avail and share_vram >= 128)
    gpu_yield_us = 150 if n_peers == 1 else (300 if n_peers == 2 else 500)
    gpu_chunk_steps = 64 if n_peers == 1 else (32 if n_peers == 2 else 16)

    cfg = GearConfig(
        name="auto",
        cpu_threads=share_cpu,
        omp_sweep_threads=share_omp,
        torch_threads=share_torch,
        worker_procs=share_workers,
        nice_delta=3 if n_peers == 1 else 6,
        gpu_enabled=gpu_enabled,
        gpu_vram_cap_mib=share_vram,
        gpu_yield_us=gpu_yield_us,
        gpu_chunk_steps=gpu_chunk_steps,
        description=(
            f"Self-aware fair-share (1/{n_peers} of {eff_cpu_total}/{ncpu_safe} CPU threads, "
            f"{share_vram} MiB VRAM, >= {res_mib} MiB display reserve)"
        ),
    )
    meta = {
        "active_peers": n_peers,
        "desktop_cpu_ceiling": safe_cpu_total,
        "effective_cpu_total": eff_cpu_total,
        "external_load_trimmed_threads": ext_trimmed,
        "host_load_1m": round(float(host_load_1m), 2),
        "desktop_vram_reserve_mib": res_mib,
        "safe_vram_total_mib": safe_vram_total,
        "share_fraction": round(1.0 / n_peers, 4),
    }
    return cfg, meta


class FairShareGovernorV4:
    """Process-safe self-aware peer registry + dynamic 1/N resource governor + GPU turn lock.

    Uses `fcntl.flock` + atomic `os.replace` on a repo-local lease file under
    `LAW/CONTRACTS/_runs/_tmp/`, auto-prunes dead PIDs (`os.kill(pid, 0)`), and
    lets multiple live CatOS processes share CPU and RTX 3060 smoothly without freezing desktop.
    """

    def __init__(
        self,
        gear: Optional[str] = None,
        registry_path: Optional[Path] = None,
        cpu_pct: Optional[int] = None,
        reserve_vram_mib: Optional[int] = None,
        auto_register: bool = True,
    ) -> None:
        self.gear_name = (gear or os.environ.get("CATOS_GEAR", "auto")).strip().lower()
        if self.gear_name not in GEAR_NAMES:
            raise ValueError(f"Unknown CatOS gear '{self.gear_name}'; choose from {GEAR_NAMES}")
        self.registry_path = Path(registry_path) if registry_path is not None else DEFAULT_LEASE_PATH
        self.lock_path = self.registry_path.with_suffix(".lock")
        self.gpu_lock_path = self.registry_path.with_suffix(".gpu.lock")
        self.cpu_pct = cpu_pct
        self.reserve_vram_mib = reserve_vram_mib
        self.instance_id = f"pid{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self._registered = False
        self.last_info: Dict[str, Any] = {}
        self.last_cfg: GearConfig = build_gear("balanced")

        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        if auto_register:
            self.register()
        # Weakref finalize automatically runs on garbage collection and interpreter exit (atexit=True)
        self._finalizer = weakref.finalize(
            self,
            _cleanup_lease_static,
            self.registry_path,
            self.lock_path,
            self.instance_id,
        )

    def __enter__(self) -> "FairShareGovernorV4":
        if not self._registered:
            self.register()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def _mutate_leases(self, action: str) -> int:
        """Atomically prune dead/stale leases and register/heartbeat/remove this instance."""
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        with open(self.lock_path, "a+", encoding="ascii") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                data: Dict[str, Dict[str, Any]] = {}
                if self.registry_path.is_file():
                    try:
                        raw = json.loads(self.registry_path.read_text(encoding="ascii"))
                        if isinstance(raw, dict) and isinstance(raw.get("leases"), dict):
                            data = dict(raw["leases"])
                    except (OSError, ValueError):
                        data = {}

                # Prune crashed/dead PIDs immediately and stale heartbeats (> 60s)
                live: Dict[str, Dict[str, Any]] = {}
                for iid, rec in data.items():
                    if not isinstance(rec, dict):
                        continue
                    pid = int(rec.get("pid", 0))
                    hb = float(rec.get("heartbeat_at", 0.0))
                    if _pid_alive(pid) and (now - hb) <= LEASE_STALE_SEC:
                        live[iid] = rec

                if action in ("register", "heartbeat"):
                    prev = live.get(self.instance_id, {})
                    live[self.instance_id] = {
                        "pid": os.getpid(),
                        "gear": self.gear_name,
                        "started_at": float(prev.get("started_at", now)),
                        "heartbeat_at": now,
                    }
                    self._registered = True
                elif action == "release":
                    live.pop(self.instance_id, None)
                    self._registered = False

                payload = json.dumps({"updated_at": now, "leases": live}, indent=2)
                tmp_path = self.registry_path.with_name(f".{self.registry_path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
                tmp_path.write_text(payload, encoding="ascii")
                os.replace(tmp_path, self.registry_path)
                return max(1, len(live)) if action != "release" else len(live)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def active_peer_count(self) -> int:
        return self._mutate_leases("inspect")

    def register(self) -> Dict[str, Any]:
        return self.rebalance(action="register")

    def release(self) -> None:
        if self._registered:
            try:
                self._mutate_leases("release")
            except OSError:
                self._registered = False

    def set_gear(self, gear: str) -> Dict[str, Any]:
        g = gear.strip().lower()
        if g not in GEAR_NAMES:
            raise ValueError(f"Unknown CatOS gear '{g}'; choose from {GEAR_NAMES}")
        self.gear_name = g
        return self.rebalance(action="heartbeat" if self._registered else "register")

    def rebalance(self, action: str = "heartbeat", allow_renice: bool = False) -> Dict[str, Any]:
        """Refresh lease heartbeat, prune dead peers, recompute 1/N share (or manual gear), and apply."""
        n_peers = self._mutate_leases(action if self._registered or action == "register" else "register")
        load = probe_host_load()
        gpu = probe_cuda_vram()

        if self.gear_name == "auto":
            cfg, fs_meta = compute_auto_fair_share(
                active_peers=n_peers,
                ncpu=load["ncpu"],
                host_load_1m=load["load_1m"],
                gpu_probe=gpu,
                cpu_pct=self.cpu_pct,
                reserve_vram_mib=self.reserve_vram_mib,
            )
            granted_vram = cfg.gpu_vram_cap_mib if cfg.gpu_enabled else 0
            gpu_active = bool(cfg.gpu_enabled)
        else:
            cfg = build_gear(self.gear_name)
            _, res_mib = _resolve_auto_limits(self.cpu_pct, self.reserve_vram_mib)
            headroom = max(0, int(gpu["free_mib"]) - res_mib) if gpu["available"] else 0
            granted_vram = min(cfg.gpu_vram_cap_mib, headroom) if (cfg.gpu_enabled and gpu["available"]) else 0
            gpu_active = bool(cfg.gpu_enabled and gpu["available"] and granted_vram >= 128)
            fs_meta = {
                "active_peers": n_peers,
                "desktop_cpu_ceiling": cfg.cpu_threads,
                "effective_cpu_total": cfg.cpu_threads,
                "external_load_trimmed_threads": 0,
                "host_load_1m": load["load_1m"],
                "desktop_vram_reserve_mib": res_mib,
                "safe_vram_total_mib": headroom,
                "share_fraction": 1.0,
            }

        _apply_process_limits(cfg, allow_renice=allow_renice)
        self.last_cfg = cfg
        self.last_info = {
            "gear": asdict(cfg),
            "host_cpus": load["ncpu"],
            "host_load": load,
            "gpu_probe": gpu,
            "gpu_active": gpu_active,
            "granted_vram_mib": granted_vram,
            "fair_share": {
                **fs_meta,
                "instance_id": self.instance_id,
                "registry_path": str(self.registry_path),
            },
        }
        return self.last_info

    @contextlib.contextmanager
    def gpu_turn(self, timeout_s: float = 5.0) -> Iterator[bool]:
        """Serialize GPU kernel bursts across concurrent CatOS processes to prevent desktop stutter."""
        self.gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        acquired = False
        with open(self.gpu_lock_path, "a+", encoding="ascii") as gf:
            while True:
                try:
                    fcntl.flock(gf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        acquired = False
                        break
                    time.sleep(0.002)
            try:
                yield acquired
            finally:
                if acquired:
                    fcntl.flock(gf.fileno(), fcntl.LOCK_UN)


def _cleanup_lease_static(registry_path: Path, lock_path: Path, instance_id: str) -> None:
    try:
        if not registry_path.is_file():
            return
        with open(lock_path, "a+", encoding="ascii") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                raw = json.loads(registry_path.read_text(encoding="ascii"))
                leases = dict(raw.get("leases", {})) if isinstance(raw, dict) else {}
                if instance_id in leases:
                    leases.pop(instance_id, None)
                    tmp = registry_path.with_name(f".{registry_path.name}.{os.getpid()}.cleanup.tmp")
                    tmp.write_text(json.dumps({"updated_at": time.time(), "leases": leases}, indent=2), encoding="ascii")
                    os.replace(tmp, registry_path)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _apply_process_limits(cfg: GearConfig, allow_renice: bool = False) -> None:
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


def build_gear(name: Optional[str] = None, active_peers: int = 1) -> GearConfig:
    """Resolve gear profile scaled to actual host CPU core count (and peer count for `auto`)."""
    g = (name or os.environ.get("CATOS_GEAR", "auto")).strip().lower()
    if g not in GEAR_NAMES:
        raise ValueError(f"Unknown CatOS gear '{g}'; choose from {GEAR_NAMES}")
    ncpu = max(1, os.cpu_count() or 4)
    if g == "auto":
        load = probe_host_load()
        gpu = probe_cuda_vram()
        cfg, _ = compute_auto_fair_share(active_peers=active_peers, ncpu=ncpu, host_load_1m=load["load_1m"], gpu_probe=gpu)
        return cfg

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


def apply_gear(
    name: Optional[str] = None,
    allow_renice: bool = False,
    registry_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Apply CPU thread limits, compute safe live VRAM allowance, and return gear telemetry."""
    g = (name or os.environ.get("CATOS_GEAR", "auto")).strip().lower()
    if g == "auto":
        with FairShareGovernorV4(gear="auto", registry_path=registry_path) as gov:
            return gov.rebalance(action="heartbeat", allow_renice=allow_renice)

    cfg = build_gear(g)
    _apply_process_limits(cfg, allow_renice=allow_renice)

    gpu = probe_cuda_vram()
    _, res_mib = _resolve_auto_limits()
    safe_vram_mib = 0
    gpu_active = False
    if cfg.gpu_enabled and gpu["available"]:
        headroom = max(0, int(gpu["free_mib"]) - res_mib)
        safe_vram_mib = min(cfg.gpu_vram_cap_mib, headroom)
        gpu_active = safe_vram_mib >= 128

    return {
        "gear": asdict(cfg),
        "host_cpus": int(os.cpu_count() or 1),
        "gpu_probe": gpu,
        "gpu_active": gpu_active,
        "granted_vram_mib": safe_vram_mib,
    }
