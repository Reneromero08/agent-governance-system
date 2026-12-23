#!/usr/bin/env python3
"""catos_v4_engine.py - Unified CatOS v4 Live Engine, Parallel Runner, & CLI.

Unites every verified CatOS v4 subsystem under one clean desktop-safe 4-gear engine:
  - 4-Gear CPU/GPU Power Governor (`eco`, `balanced`, `turbo`, `max100`)
  - Multi-Core Zero-AVX C11 OpenMP + Desktop-Safe RTX 3060 PTX Catalytic RAM (`catalytic_ram_v4`)
  - True O(1)-RAM Unbounded-Depth `EigenBuddyV3` (`unbounded_depth_v4`)
  - Permanent Fast-Indexed `.holo` v4 Cognitive Drive (`holo_drive_v4`, ~0.94 ms queries)
  - Real `FORMALGEN` + Lean 4.35 Gatekeeper (`formalgen_gate_v41`)
  - DoS-Safe AST-Sandboxed Executable Tenant-5 Runtime (`ckr_sandbox_v42`)
  - Real Arithmetic L-Functions (`arithmetic_lfunc_v42`) & Wall-2 Hunter (`open_synthesizer_v42`)
  - Multi-Process Parallel Multi-Seed Worker Runner (`parallel_run_seeds`)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
LAB_ROOT = V4_DIR.parents[5]
DEFAULT_ENGINE_DRIVE = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v4_engine.holo"

for _p in (str(V4_DIR / "python"), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import catalytic_ram_v4 as cr4  # noqa: E402
import holo_drive_v4 as hv4  # noqa: E402
import unbounded_depth_v4 as ud4  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v3 import EigenBuddyV3  # noqa: E402
from resource_gears_v4 import GEAR_NAMES, apply_gear, build_gear  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Parallel Multi-Seed Worker Helper (Safe `spawn` pool, 1 thread/worker!)
# ---------------------------------------------------------------------------

def _worker_train_eigen_v3_r2_seed(args: Dict[str, Any]) -> Dict[str, Any]:
    """Isolated single-seed EigenBuddyV3 R2 unseen-prime-moduli trainer (strictly 1 thread/worker)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    seed = int(args["seed"])
    epochs = int(args.get("epochs", 18))
    d = int(args.get("d", 32))
    t0 = time.perf_counter()

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def _gen_mod(primes: Sequence[int], n_per: int) -> Dict[str, torch.Tensor]:
        xs, ys = [], []
        for q in primes:
            a = rng.integers(0, q, size=(n_per,))
            b = rng.integers(0, q, size=(n_per,))
            c = (a + b) % q
            th_a = 2.0 * math.pi * a / q
            th_b = 2.0 * math.pi * b / q
            th_c = 2.0 * math.pi * c / q
            # Pair of tokens: [za, zb] with unit phase repeated across channels
            fa = np.stack([np.cos(th_a), np.sin(th_a)], axis=-1).astype(np.float32)
            fb = np.stack([np.cos(th_b), np.sin(th_b)], axis=-1).astype(np.float32)
            xs.append(np.stack([fa, fb], axis=1))
            ys.append(np.stack([np.cos(th_c), np.sin(th_c)], axis=-1).astype(np.float32))
        return {
            "x": torch.from_numpy(np.concatenate(xs, axis=0)),
            "y": torch.from_numpy(np.concatenate(ys, axis=0)),
        }

    tr = _gen_mod((7, 11, 13, 17, 19), 96)
    te = _gen_mod((23, 29, 31, 37, 41, 43, 47, 53, 59), 48)

    core = EigenBuddyV3(d=d, heads=4, layers=1, rounds=1, geo_init=True, use_cayley=False, quant_scale=0.0)
    proj = nn.Linear(2, 2 * d, bias=False)
    readout = nn.Linear(2 * d, 2)
    params = list(core.parameters()) + list(proj.parameters()) + list(readout.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3, weight_decay=1e-4)

    n_tr = tr["x"].shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, 64):
            bi = perm[s : s + 64]
            opt.zero_grad()
            h = proj(tr["x"][bi])
            z = torch.complex(h[..., :d], h[..., d:])
            z_out, _ = core(z)
            pred = readout(torch.cat([z_out[:, -1].real, z_out[:, -1].imag], dim=-1))
            loss = F.mse_loss(pred, tr["y"][bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

    core.eval()
    with torch.no_grad():
        h = proj(te["x"])
        z = torch.complex(h[..., :d], h[..., d:])
        z_out, _ = core(z)
        pred = readout(torch.cat([z_out[:, -1].real, z_out[:, -1].imag], dim=-1))
        cos_sim = F.cosine_similarity(pred, te["y"], dim=-1)
        acc = float((cos_sim > 0.90).float().mean().item())
        # Verify full-stack reversibility on test batch!
        z_inv = core.inverse(z_out)
        rev_err = float((z - z_inv).abs().max().item())

    return {
        "seed": seed,
        "unseen_prime_acc": round(acc, 4),
        "rev_max_err": round(rev_err, 8),
        "worker_sec": round(time.perf_counter() - t0, 3),
    }


def _run_preforked_pool_direct(
    tasks: Sequence[Dict[str, Any]],
    n_workers: int,
) -> Dict[str, Any]:
    """Run a warmed copy-on-write fork pool (eliminates N-way NTFS FUSE lazy-import storms)."""
    # Resolve all PyTorch/AdamW lazy imports ONCE in RAM before fork!
    _ = _worker_train_eigen_v3_r2_seed({"seed": 0, "epochs": 1, "d": int(tasks[0].get("d", 32))})
    ctx = mp.get_context("fork")
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        rows = list(ex.map(_worker_train_eigen_v3_r2_seed, tasks))
    return {"fork_wall_sec": time.perf_counter() - t0, "rows": rows}


def benchmark_parallel_multiseed(
    gear: str = "balanced",
    seeds: Sequence[int] = (441, 442, 443, 444, 445, 446),
    epochs: int = 45,
    safe_subprocess_fork: bool = True,
) -> Dict[str, Any]:
    """Compare serial vs gear-governed multi-core parallel EigenBuddyV3 training.

    Uses a single clean single-threaded helper process (when `safe_subprocess_fork=True`)
    so parent CUDA/OpenMP contexts NEVER collide with `fork()`, AND runs a 1-epoch pre-fork
    warmup so all PyTorch lazy imports live in copy-on-write RAM (zero NTFS FUSE import storm!).
    """
    import subprocess  # noqa: PLC0415

    cfg = build_gear(gear)
    tasks = [{"seed": int(s), "epochs": int(epochs), "d": 32} for s in seeds]
    n_workers = min(len(tasks), max(1, cfg.worker_procs))

    env_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    prev_torch_threads = torch.get_num_threads()
    try:
        for k in env_keys:
            os.environ[k] = "1"
        torch.set_num_threads(1)

        # Warm lazy imports once before timing serial baseline fairly
        _ = _worker_train_eigen_v3_r2_seed({"seed": 0, "epochs": 1, "d": 32})

        # 1. Serial baseline (1 seed at a time, 1 thread)
        t_ser0 = time.perf_counter()
        ser_rows = [_worker_train_eigen_v3_r2_seed(t) for t in tasks]
        ser_sec = time.perf_counter() - t_ser0

        # 2. Parallel pool obeying active gear worker_procs
        if safe_subprocess_fork:
            child_env = dict(os.environ)
            for k in env_keys:
                child_env[k] = "1"
            helper_code = (
                "import json, sys; "
                f"sys.path.insert(0, {str(V4_DIR / 'python')!r}); "
                "import catos_v4_engine as e; "
                f"out = e._run_preforked_pool_direct({tasks!r}, {n_workers}); "
                "print(json.dumps(out))"
            )
            t_par0 = time.perf_counter()
            r = subprocess.run(
                [sys.executable, "-B", "-O", "-c", helper_code],
                env=child_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=True,
            )
            par_total_sec = time.perf_counter() - t_par0
            payload = json.loads(r.stdout.strip().splitlines()[-1])
            par_fork_sec = float(payload["fork_wall_sec"])
            par_rows = payload["rows"]
        else:
            payload = _run_preforked_pool_direct(tasks, n_workers)
            par_fork_sec = float(payload["fork_wall_sec"])
            par_total_sec = par_fork_sec
            par_rows = payload["rows"]
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        torch.set_num_threads(prev_torch_threads)

    fork_speedup = ser_sec / max(1e-6, par_fork_sec)
    e2e_speedup = ser_sec / max(1e-6, par_total_sec)
    mean_acc = float(np.mean([r["unseen_prime_acc"] for r in par_rows]))
    max_rev = max(float(r["rev_max_err"]) for r in par_rows)
    return {
        "passed": bool(fork_speedup >= 3.0 and mean_acc >= 0.92 and max_rev < 1e-4),
        "gear": gear,
        "n_seeds": len(tasks),
        "worker_procs": n_workers,
        "serial_sec": round(ser_sec, 3),
        "parallel_fork_sec": round(par_fork_sec, 3),
        "parallel_with_helper_boot_sec": round(par_total_sec, 3),
        "parallel_speedup_x": round(fork_speedup, 2),
        "e2e_with_boot_speedup_x": round(e2e_speedup, 2),
        "mean_unseen_prime_acc": round(mean_acc, 4),
        "max_rev_err": max_rev,
        "seed_results": par_rows,
    }


# ---------------------------------------------------------------------------
# 2. Unified CatOS v4 Live Engine
# ---------------------------------------------------------------------------

class CatOSV4Engine:
    """Unified desktop-safe CatOS v4 live engine connecting Self-Aware Gears, .holo v4, EigenBuddyV3, & FORMALGEN."""

    def __init__(self, gear: str = "auto", registry_path: Optional[Path] = None) -> None:
        self.ram = cr4.CatalyticRamEngineV4(gear=gear, registry_path=registry_path)
        self.governor = self.ram.governor
        self.gear_info = self.ram.gear_info
        self.gear_cfg = self.ram.gear_cfg
        self.torus = hv4.TorusV4Plugin()
        self._ckr: Optional[Any] = None
        self._formalgen: Optional[Any] = None
        self._llm_driver: Optional[Any] = None

    def __enter__(self) -> "CatOSV4Engine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.ram.close()

    def rebalance(self) -> Dict[str, Any]:
        self.gear_info = self.ram.rebalance()
        self.gear_cfg = self.ram.gear_cfg
        return self.gear_info

    @property
    def ckr(self) -> Any:
        if self._ckr is None:
            from eigen_holo_os_v41 import CkrSchedPlugin  # noqa: PLC0415
            self._ckr = CkrSchedPlugin()
        return self._ckr

    @property
    def formalgen(self) -> Any:
        if self._formalgen is None:
            from formalgen_gate_v41 import FormalGenGateV41  # noqa: PLC0415
            self._formalgen = FormalGenGateV41()
        return self._formalgen

    @property
    def llm_driver(self) -> Any:
        if self._llm_driver is None:
            from open_synthesizer_v42 import FreeTokenBackendV42  # noqa: PLC0415
            self._llm_driver = FreeTokenBackendV42()
        return self._llm_driver

    def set_gear(self, gear: str) -> Dict[str, Any]:
        self.gear_info = self.ram.set_gear(gear)
        self.gear_cfg = self.ram.gear_cfg
        return self.gear_info

    def status(self) -> Dict[str, Any]:
        self.rebalance()
        import cuda_torch_v47 as ct47  # noqa: PLC0415
        import eigen_hunter_gpu_v47 as eh47  # noqa: PLC0415
        import eigen_hunter_v48 as eh48  # noqa: PLC0415
        return {
            "catos_version": "4.9",
            "governor_mode": self.governor.gear_name,
            "gear_status": self.gear_info,
            "plugins": {
                "torus_v4_so": str(self.torus.so_path),
                "eigen_v3_omp_so": str(self.ram.cpu_so),
                "eigen_v3_gpu_ptx_so": str(self.ram.gpu_so),
                "eigen_hunter_gpu_ptx_so": str(eh47.SO_PATH),
                "eigen_hunter_v48_ptx_so": str(eh48.SO_PATH),
                "ebv4_triton_v49_py": str(V4_DIR / "python" / "ebv4_turbo_v49.py"),
                "cuda_torch_gpu_venv": str(ct47.GPU_VENV_PY) if ct47.gpu_venv_available() else "not_installed",
            },
            "external_llm_driver": {
                "name": self.llm_driver.name,
                "configured": self.llm_driver.is_configured(),
            },
        }

    def run_knowability_cycle(
        self,
        root_dir: Path,
        holo_path: Path,
        cycle_idx: int = 1,
        verify_lfunc: bool = True,
        verify_wall2: bool = True,
        borrow_holo: bool = True,
    ) -> Dict[str, Any]:
        """Run one integrated live CatOS v4 cycle (Mount -> Query -> FORMALGEN -> O(1) V3 -> Borrow .holo -> Frontiers)."""
        t0 = time.perf_counter()
        holo_path = Path(holo_path)
        holo_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Mount real workspace into .holo v4 & run indexed query
        drv, minfo = hv4.HoloDriveV4.from_directory(
            Path(root_dir), holo_path, tenant_id=1, master_nonce=b"CATOS_V44_ENGINE", plugin=self.torus
        )
        tq0 = time.perf_counter()
        hits = drv.query("EigenBuddyV3 catalytic reversible Feistel", top_k=3)
        query_ms = round((time.perf_counter() - tq0) * 1000.0, 3)

        # 2. Fail-closed FORMALGEN Lean 4.35 chain certification
        fg = self.formalgen.certify_chain(["cat_cas_xor_tape", "holo_borrow_return"])

        # 3. O(1)-RAM EigenBuddyV3 live step + Q16 0-bit exact restore
        torch.manual_seed(44000 + cycle_idx)
        ev3 = EigenBuddyV3(d=32, heads=4, layers=1, rounds=1, use_cayley=False, quant_scale=65536.0).double().eval()
        w0 = torch.complex(
            torch.round(torch.randn(2, 32, dtype=torch.float64) * 65536.0) / 65536.0,
            torch.round(torch.randn(2, 32, dtype=torch.float64) * 65536.0) / 65536.0,
        )
        toks = [torch.complex(torch.randn(2, 32, dtype=torch.float64) * 0.5, torch.randn(2, 32, dtype=torch.float64) * 0.5) for _ in range(16)]
        with torch.no_grad():
            w = w0
            for tk in toks:
                w = ev3.catalytic_step_forward(tk, w)
            wr = w
            for tk in reversed(toks):
                wr = ev3.catalytic_step_inverse(tk, wr)
        v3_err = float((w0 - wr).abs().max().item())

        # Log verified episode & flush drive to disk before live borrowing
        drv.append_verified_episode({
            "verified": bool(fg["certified"] and v3_err == 0.0),
            "cycle": cycle_idx,
            "gear": self.gear_cfg.name,
            "query_ms": query_ms,
            "formalgen_receipt": fg["receipt_hash"],
            "eigen_v3_restore_err": v3_err,
        })
        drv.save()
        drv.close()

        # 4. Borrow the REAL saved .holo v4 file bytes directly as a catalytic dirty tape!
        holo_borrow = (
            self.ram.borrow_live_holo_drive_roundtrip(holo_path, k_clean_bits=4096)
            if borrow_holo
            else {"passed": True, "skipped": True}
        )

        # 5. Optional real frontier verification (19 arithmetic L-functions + Wall-2 Hunter)
        lfunc_summary: Dict[str, Any] = {"skipped": True, "passed": True}
        if verify_lfunc:
            from arithmetic_lfunc_v42 import run_real_arithmetic_lfunc_suite  # noqa: PLC0415
            lf_dir = holo_path.parent / f"_v44_lfunc_c{cycle_idx}"
            lf_dir.mkdir(parents=True, exist_ok=True)
            lf = run_real_arithmetic_lfunc_suite(lf_dir, self.formalgen, self.torus, self.ckr)
            pc = lf["probe_scores"]["lfunc_probe_composed_w2_w9"]
            pf = lf["probe_scores"]["lfunc_probe_w9_filtered"]
            lfunc_summary = {
                "passed": bool(lf["passed"]),
                "composed_score": f"{pc['correct']}/{pc['total']}",
                "w9_filtered_score": f"{pf['correct']}/{pf['total']}",
                "elapsed_sec": lf["elapsed_sec"],
            }

        wall2_summary: Dict[str, Any] = {"skipped": True, "passed": True}
        if verify_wall2:
            from open_synthesizer_v42 import run_autonomous_wall2_hunter  # noqa: PLC0415
            w2_dir = holo_path.parent / f"_v44_wall2_c{cycle_idx}"
            w2_dir.mkdir(parents=True, exist_ok=True)
            w2 = run_autonomous_wall2_hunter(w2_dir, self.formalgen, self.torus, self.ckr)
            wall2_summary = {
                "passed": bool(w2["passed"]),
                "matched_verdicts": f"{w2['exact_verdict_matches']}/{w2['candidates_evaluated']}",
                "false_crossings": w2["false_crossings"],
                "wall2_branch_status": w2["wall2_branch_status"],
                "elapsed_sec": w2["elapsed_sec"],
            }

        passed = bool(
            len(hits) >= 1
            and fg["certified"]
            and v3_err == 0.0
            and holo_borrow["passed"]
            and lfunc_summary["passed"]
            and wall2_summary["passed"]
        )
        return {
            "passed": passed,
            "cycle": cycle_idx,
            "gear": self.gear_cfg.name,
            "gpu_active": self.gear_info["gpu_active"],
            "holo_mount": {
                "n_pages": minfo["n_pages"],
                "query_ms": query_ms,
                "top_hit": hits[0]["rel_path"] if hits else None,
            },
            "formalgen_lean_certified": fg["certified"],
            "formalgen_receipt": fg["receipt_hash"][:16],
            "eigen_v3_q16_restore_err": v3_err,
            "live_holo_catalytic_borrow": holo_borrow,
            "arithmetic_lfunctions": lfunc_summary,
            "wall2_hunter": wall2_summary,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }


    def run_wall2_microscope(self) -> Dict[str, Any]:
        """Run Move 2: Desktop-safe RTX 3060 PTX Wall-2 S_5 & TreeEval microscope under active gear."""
        import wall2_gpu_microscope_v46 as w2m  # noqa: PLC0415
        with w2m.Wall2GpuMicroscopeV46(gear=self.governor.gear_name, registry_path=self.governor.registry_path) as mic:
            return mic.run_full_wall2_microscope_suite()

    def run_nonabelian_v3(self) -> Dict[str, Any]:
        """Run Move 1A: Non-abelian S_5 & multi-step nonlinear XOR EigenBuddyV3 catalytic benchmarks."""
        import eigen_v3_nonabelian_v46 as na46  # noqa: PLC0415
        s5 = na46.run_nonabelian_s5_catalytic_benchmark()
        xor = na46.run_nonlinear_xor_horizon_benchmark()
        return {"passed": bool(s5["passed"] and xor["passed"]), "nonabelian_s5": s5, "nonlinear_xor_horizons": xor}

    def run_open_world_repair(self, work_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Run Move 1B: Zero-LLM w_other surprise -> residual synthesis -> FORMALGEN -> cold-restart transfer."""
        import open_world_repair_v46 as ow46  # noqa: PLC0415
        wdir = work_dir or (REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v46_open_world")
        return ow46.run_open_world_repair_cycle_v46(
            work_dir=wdir,
            gear=self.governor.gear_name,
            formalgen=self.formalgen,
            torus_plugin=self.torus,
            ckr_plugin=self.ckr,
        )

    def run_v47_plugin12_suite(self) -> Dict[str, Any]:
        """Run CatOS v4.7 Plugin #12: Fused RTX 3060 PTX 4-Shear SL Trainer & C-Wall 3 Gate Hunter."""
        import eigen_hunter_gpu_v47 as eh47  # noqa: PLC0415
        return eh47.run_plugin12_parity_and_speed_benchmark(gear=self.governor.gear_name)

    def run_v47_cuda_torch_paired(self) -> Dict[str, Any]:
        """Run CatOS v4.7 Isolated RTX 3060 CUDA PyTorch vs CPU Paired Benchmark under --gear auto."""
        import cuda_torch_v47 as ct47  # noqa: PLC0415
        return ct47.run_paired_cpu_vs_cuda_benchmark(gear=self.governor.gear_name)

    def run_v48_turbo_suite(self) -> Dict[str, Any]:
        """Run CatOS v4.8 Plugin #13: Turbo Single-Launch S_5 L=256..1024 + GPU Wall-3 SA & S_32 Lift."""
        import eigen_hunter_v48 as eh48  # noqa: PLC0415
        return eh48.run_v48_turbo_and_wall3_sa_suite(gear=self.governor.gear_name)

    def run_v49_ebv4_turbo_suite(self) -> Dict[str, Any]:
        """Run CatOS v4.9: Fused Triton EBv4 + O(log T) Pebbling + SL(2d) Commutator + Matched Transformer."""
        import ebv4_turbo_v49 as eb49  # noqa: PLC0415
        return eb49.run_v49_ebv4_turbo_suite(gear=self.governor.gear_name)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CatOS v4 Unified Self-Aware Fair-Share Live Engine")
    ap.add_argument("--gear", choices=GEAR_NAMES, default="auto", help="Resource gear (auto|eco|balanced|turbo|max100)")
    ap.add_argument("--status", action="store_true", help="Print hardware, gear, live peer share, GPU headroom, and plugins")
    ap.add_argument("--cycles", type=int, default=0, help="Run N integrated Knowability cycles")
    ap.add_argument("--skip-frontiers", action="store_true", help="Skip L-function & Wall-2 frontier sweeps inside cycles")
    ap.add_argument("--benchmark-gears", action="store_true", help="Benchmark all 4 static gears on 64 MiB CPU OpenMP + RTX 3060 PTX")
    ap.add_argument("--demo-unbounded", action="store_true", help="Run O(1)-RAM unbounded-depth + 64 MiB catalytic RAM demo")
    ap.add_argument("--parallel-bench", action="store_true", help="Benchmark parallel multi-seed EigenBuddyV3 speedup")
    ap.add_argument("--wall2-microscope", action="store_true", help="Run RTX 3060 PTX Wall-2 S_5 & TreeEval microscope")
    ap.add_argument("--nonabelian-v3", action="store_true", help="Run EigenBuddyV3 non-abelian S_5 & nonlinear XOR benchmarks")
    ap.add_argument("--open-world-repair", action="store_true", help="Run zero-LLM w_other surprise -> FORMALGEN self-repair cycle")
    ap.add_argument("--v47-plugin12", action="store_true", help="Run CatOS v4.7 Plugin #12 PTX 4-shear trainer + C-Wall 3 hunter")
    ap.add_argument("--v47-cuda-torch", action="store_true", help="Run CatOS v4.7 isolated RTX 3060 CUDA PyTorch paired benchmark")
    ap.add_argument("--v48-turbo", action="store_true", help="Run CatOS v4.8 Plugin #13 turbo L=256..1024 + GPU Wall-3 SA & S_32 lift")
    ap.add_argument("--v49-ebv4-turbo", action="store_true", help="Run CatOS v4.9 fused Triton EBv4 + O(log T) pebbling + SL(2d) commutator suite")
    ap.add_argument("--mount-dir", default=str(V4_DIR), help="Workspace directory to mount in .holo v4")
    ap.add_argument("--drive", default=str(DEFAULT_ENGINE_DRIVE), help="Output .holo v4 drive path")
    args = ap.parse_args(argv)

    out: Dict[str, Any] = {}
    ran_any = False
    with CatOSV4Engine(gear=args.gear) as eng:
        if args.status:
            out["status"] = eng.status()
            ran_any = True
        if args.demo_unbounded:
            out["unbounded_depth_o1"] = ud4.verify_o1_unbounded_depth_suite()
            out["cpu_gpu_parity"] = eng.ram.verify_cpu_gpu_bit_parity()
            ran_any = True
        if args.benchmark_gears:
            out["gear_and_tape_scaling"] = eng.ram.benchmark_tape_scaling_and_gears()
            ran_any = True
        if args.parallel_bench:
            out["parallel_multiseed"] = benchmark_parallel_multiseed(gear=args.gear)
            ran_any = True
        if args.wall2_microscope:
            out["wall2_gpu_microscope"] = eng.run_wall2_microscope()
            ran_any = True
        if args.nonabelian_v3:
            out["nonabelian_v3"] = eng.run_nonabelian_v3()
            ran_any = True
        if args.open_world_repair:
            out["open_world_repair"] = eng.run_open_world_repair()
            ran_any = True
        if args.v47_plugin12:
            out["v47_plugin12"] = eng.run_v47_plugin12_suite()
            ran_any = True
        if args.v47_cuda_torch:
            out["v47_cuda_torch"] = eng.run_v47_cuda_torch_paired()
            ran_any = True
        if args.v48_turbo:
            out["v48_turbo"] = eng.run_v48_turbo_suite()
            ran_any = True
        if args.v49_ebv4_turbo:
            out["v49_ebv4_turbo"] = eng.run_v49_ebv4_turbo_suite()
            ran_any = True
        if args.cycles > 0:
            cyc_rows = []
            for idx in range(1, args.cycles + 1):
                cyc_rows.append(
                    eng.run_knowability_cycle(
                        root_dir=Path(args.mount_dir),
                        holo_path=Path(args.drive),
                        cycle_idx=idx,
                        verify_lfunc=not args.skip_frontiers,
                        verify_wall2=not args.skip_frontiers,
                        borrow_holo=True,
                    )
                )
            out["cycles"] = cyc_rows
            ran_any = True

        if not ran_any:
            out["status"] = eng.status()

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
