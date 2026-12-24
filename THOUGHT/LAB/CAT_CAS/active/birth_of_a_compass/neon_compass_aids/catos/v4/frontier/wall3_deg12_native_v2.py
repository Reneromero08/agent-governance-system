#!/usr/bin/env python3
"""wall3_deg12_native_v2.py - Fair-Share Governed Python Wrapper for Zero-AVX C11/OpenMP
`plugin_wall3_deg12_exact.so` (Exact M_5(F_2) Degree-1+2 Linear Polisher & <1ms CPU 33.5M Verifier).

Runs strictly Phenom-safe (0 AVX / 0 BMI / 0 POPCNT instructions) under `FairShareGovernorV4`
(`--gear auto` 1/N peer CPU thread splitting).
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
PLUGINS_DIR = V4_DIR / "plugins"
BUILD_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v4_build"
FRONTIER_DIR = Path(__file__).resolve().parent
for _p in (str(V4_DIR / "python"), str(FRONTIER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_LIB_CACHE: Optional[ctypes.CDLL] = None


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def ensure_wall3_native_plugin(rebuild: bool = False) -> Path:
    """Ensure `plugin_wall3_deg12_exact.so` is compiled into governed `catos_v4_build/` with strict zero-AVX/BMI C11 + OpenMP."""
    src = PLUGINS_DIR / "plugin_wall3_deg12_exact.c"
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    so = BUILD_DIR / "plugin_wall3_deg12_exact.so"
    _req(src.is_file(), f"Missing C11 source: {src}")
    if rebuild or (not so.is_file()) or (src.stat().st_mtime > so.stat().st_mtime):
        cmd = [
            "gcc", "-O3", "-std=c11", "-march=x86-64",
            "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
            "-fopenmp", "-Wall", "-Wextra", "-Werror",
            "-fPIC", "-shared", str(src), "-o", str(so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        _req(res.returncode == 0, f"gcc failed ({res.returncode}): {res.stderr}")
    return so


def load_wall3_native_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    so = ensure_wall3_native_plugin(rebuild=False)
    lib = ctypes.CDLL(str(so))
    lib.wall3_verify_all_33m_bilinear_cpu.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.wall3_verify_all_33m_bilinear_cpu.restype = ctypes.c_uint32
    lib.wall3_polish_chains_deg12_omp.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.wall3_polish_chains_deg12_omp.restype = ctypes.c_int
    lib.wall3_polish_chains_triple_leap_omp.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.wall3_polish_chains_triple_leap_omp.restype = ctypes.c_int
    lib.wall3_polish_paired_exhaustive_omp.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.wall3_polish_paired_exhaustive_omp.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def verify_all_33m_cpu_native(witness: Sequence[int], n_threads: int = 12) -> Dict[str, Any]:
    """Exhaustively verify sum_i det_5(A_i ^ B) == 1 across all 33,554,432 B on pure zero-AVX CPU."""
    lib = load_wall3_native_lib()
    arr = np.asarray([int(x) & 0x1FFFFFF for x in witness], dtype=np.uint32)
    t_len = int(arr.shape[0])
    t0 = time.perf_counter()
    fails = int(
        lib.wall3_verify_all_33m_bilinear_cpu(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            t_len,
            max(1, int(n_threads)),
        )
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    total_b = 1 << 25
    return {
        "t": t_len,
        "n_threads": max(1, int(n_threads)),
        "checked_B_count": total_b,
        "fail_count": fails,
        "exact_all_33m_passed": bool(fails == 0),
        "elapsed_ms": round(dt_ms, 3),
        "effective_det5_per_sec": round((total_b * t_len) / max(1e-9, dt_ms / 1000.0), 1),
    }


def polish_chains_deg12_native(
    chains_u32: np.ndarray,
    max_null_enum: int = 4096,
    n_threads: int = 12,
) -> Dict[str, Any]:
    """Polish ALL C(t_len, 2) pairs across `chains_u32` (shape [N, t_len]) using zero-AVX OpenMP C11."""
    lib = load_wall3_native_lib()
    arr = np.ascontiguousarray(chains_u32, dtype=np.uint32)
    _req(arr.ndim == 2, f"Expected 2D array, got shape {arr.shape}")
    n_chains, t_len = int(arr.shape[0]), int(arr.shape[1])
    out_chains = np.zeros_like(arr)
    out_viols = np.zeros((n_chains,), dtype=np.int32)
    out_cons = np.zeros((n_chains,), dtype=np.int32)
    t0 = time.perf_counter()
    rc = int(
        lib.wall3_polish_chains_deg12_omp(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n_chains,
            t_len,
            int(max_null_enum),
            max(1, int(n_threads)),
            out_chains.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_viols.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_cons.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    _req(rc == 0, f"wall3_polish_chains_deg12_omp failed with rc={rc}")
    n_pairs = n_chains * (t_len * (t_len - 1) // 2)
    return {
        "n_chains": n_chains,
        "t_len": t_len,
        "total_pairs_solved": n_pairs,
        "consistent_pairs_found": int(out_cons.sum()),
        "best_viol": int(out_viols.min()),
        "best_idx": int(out_viols.argmin()),
        "best_chains": out_chains,
        "best_viols": out_viols,
        "elapsed_ms": round(dt_ms, 3),
        "pairs_per_sec": round(n_pairs / max(1e-9, dt_ms / 1000.0), 1),
    }


def polish_chains_triple_leap_native(
    chains_u32: np.ndarray,
    bit_mask: int = 0x73FFFF,
    max_null_enum: int = 4096,
    max_triple_probes: int = 64,
    min_det1: int = 3,
    n_threads: int = 12,
) -> Dict[str, Any]:
    """2-matrix masked exact linear polish + 3-matrix atomic leaps inside `bit_mask` (zero-AVX OpenMP C11)."""
    lib = load_wall3_native_lib()
    arr = np.ascontiguousarray(chains_u32, dtype=np.uint32)
    _req(arr.ndim == 2, f"Expected 2D array, got shape {arr.shape}")
    n_chains, t_len = int(arr.shape[0]), int(arr.shape[1])
    out_chains = np.zeros_like(arr)
    out_viols = np.zeros((n_chains,), dtype=np.int32)
    out_cons = np.zeros((n_chains,), dtype=np.int32)
    out_thits = np.zeros((n_chains,), dtype=np.int32)
    t0 = time.perf_counter()
    rc = int(
        lib.wall3_polish_chains_triple_leap_omp(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n_chains,
            t_len,
            int(bit_mask) & 0x1FFFFFF,
            int(max_null_enum),
            int(max_triple_probes),
            int(min_det1),
            max(1, int(n_threads)),
            out_chains.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_viols.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_cons.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_thits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    _req(rc == 0, f"wall3_polish_chains_triple_leap_omp failed with rc={rc}")
    n_probes = n_chains * ((t_len * (t_len - 1) // 2) + int(max_triple_probes))
    return {
        "n_chains": n_chains,
        "t_len": t_len,
        "bit_mask_hex": hex(int(bit_mask) & 0x1FFFFFF),
        "total_solves": n_probes,
        "consistent_pairs_found": int(out_cons.sum()),
        "triple_leap_improvements": int(out_thits.sum()),
        "best_viol": int(out_viols.min()),
        "best_idx": int(out_viols.argmin()),
        "best_chains": out_chains,
        "best_viols": out_viols,
        "elapsed_ms": round(dt_ms, 3),
        "solves_per_sec": round(n_probes / max(1e-9, dt_ms / 1000.0), 1),
    }


def polish_paired_exhaustive_native(
    chains_u32: np.ndarray,
    min_det1: int = 5,
    no_freeze_21: bool = True,
    n_threads: int = 12,
) -> Dict[str, Any]:
    """Factored 2,097,152-space exact paired-(TR, BL) polisher (64 TR x 64 BL x 512 TL_1 in ~10us/pair!)."""
    lib = load_wall3_native_lib()
    arr = np.ascontiguousarray(chains_u32, dtype=np.uint32)
    _req(arr.ndim == 2 and (arr.shape[1] % 2 == 0), f"Expected 2D even-t array, got {arr.shape}")
    n_chains, t_len = int(arr.shape[0]), int(arr.shape[1])
    out_chains = np.zeros_like(arr)
    out_viols = np.zeros((n_chains,), dtype=np.int32)
    out_hits = np.zeros((n_chains,), dtype=np.int32)
    t0 = time.perf_counter()
    rc = int(
        lib.wall3_polish_paired_exhaustive_omp(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n_chains,
            t_len,
            int(min_det1),
            1 if no_freeze_21 else 0,
            max(1, int(n_threads)),
            out_chains.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_viols.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_hits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    _req(rc == 0, f"wall3_polish_paired_exhaustive_omp failed with rc={rc}")
    return {
        "n_chains": n_chains,
        "t_len": t_len,
        "exact_tr_bl_hits": int(out_hits.sum()),
        "best_viol": int(out_viols.min()),
        "best_idx": int(out_viols.argmin()),
        "best_chains": out_chains,
        "best_viols": out_viols,
        "elapsed_ms": round(dt_ms, 3),
    }


def benchmark_native_cpu_plugin(gear: str = "auto") -> Dict[str, Any]:
    """Verify exact parity and measure speedups under FairShareGovernorV4."""
    from resource_gears_v4 import FairShareGovernorV4  # noqa: PLC0415
    from wall3_det5_triton_hunter import (  # noqa: PLC0415
        complete_pair_deg1_deg2_exact,
        evaluate_tuple_det5_py,
        make_s14_witness,
    )

    gov = FairShareGovernorV4(gear=gear)
    try:
        n_thr = max(1, int(gov.last_cfg.omp_sweep_threads))
        s14 = make_s14_witness()
        s14_bad = list(s14)
        s14_bad[0] ^= 1

        # Warmup + 20-iter timing of CPU 33.5M Bilinear Verifier
        _ = verify_all_33m_cpu_native(s14, n_threads=n_thr)
        t0 = time.perf_counter()
        for _ in range(20):
            r_ok = verify_all_33m_cpu_native(s14, n_threads=n_thr)
        s14_avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        r_bad = verify_all_33m_cpu_native(s14_bad, n_threads=n_thr)
        _req(r_ok["fail_count"] == 0 and r_bad["fail_count"] == 10321920, "CPU 33.5M bilinear parity failed")

        # 32 corrupted S14 chains (2 matrices randomized each -> must recover 32/32 exact viol=0!)
        rng = np.random.default_rng(778)
        chains_s14 = np.tile(np.asarray(s14, dtype=np.uint32), (32, 1))
        for c in range(32):
            chains_s14[c, c % 14] = np.uint32(rng.integers(0, 1 << 25))
            chains_s14[c, (c + 5) % 14] = np.uint32(rng.integers(0, 1 << 25))

        t0 = time.perf_counter()
        for c in range(2):
            ch = [int(x) for x in chains_s14[c]]
            found = False
            for i in range(14):
                for j in range(i + 1, 14):
                    fixed = [ch[k] for k in range(14) if k != i and k != j]
                    rr = complete_pair_deg1_deg2_exact(fixed, max_null_enum=4096)
                    if rr["consistent"] and rr["best_viol"] == 0:
                        found = True
                        break
                if found:
                    break
            _req(found, "Python S14 recovery sanity check failed")
        py_s14_32_est_ms = (time.perf_counter() - t0) * 1000.0 * 16.0

        c_s14 = polish_chains_deg12_native(chains_s14, max_null_enum=4096, n_threads=n_thr)
        all_32_valid = all(
            evaluate_tuple_det5_py([int(x) for x in c_s14["best_chains"][c]])["is_exact_witness"]
            for c in range(32)
        )
        _req(all_32_valid and c_s14["best_viol"] == 0, "C11 S14 exact recovery parity failed")

        # Full 128-chain x 66-pair = 8,448-pair polish throughput test (t=12)
        chains_12 = rng.integers(0, 1 << 25, size=(128, 12), dtype=np.uint32)
        t0 = time.perf_counter()
        for c in range(2):
            ch = [int(x) for x in chains_12[c]]
            for i in range(12):
                for j in range(i + 1, 12):
                    _ = complete_pair_deg1_deg2_exact([ch[k] for k in range(12) if k != i and k != j], max_null_enum=4096)
        py_128_est_ms = (time.perf_counter() - t0) * 1000.0 * 64.0
        c_128 = polish_chains_deg12_native(chains_12, max_null_enum=4096, n_threads=n_thr)

        return {
            "passed": True,
            "gear": gear,
            "omp_threads": n_thr,
            "cpu_bilinear_33m_s14_ms": round(s14_avg_ms, 3),
            "cpu_bilinear_33m_s14_eff_det5_per_sec": round((33554432 * 14) / (s14_avg_ms / 1000.0), 1),
            "cpu_bilinear_33m_1bit_bad_fails": int(r_bad["fail_count"]),
            "s14_32chain_recovery_exact": bool(all_32_valid),
            "s14_32chain_c_ms": c_s14["elapsed_ms"],
            "s14_32chain_speedup_x": round(py_s14_32_est_ms / max(1e-6, c_s14["elapsed_ms"]), 1),
            "t12_128chains_8448pairs_py_est_ms": round(py_128_est_ms, 2),
            "t12_128chains_8448pairs_c_ms": c_128["elapsed_ms"],
            "t12_128chains_pairs_per_sec": c_128["pairs_per_sec"],
            "t12_128chains_speedup_x": round(py_128_est_ms / max(1e-6, c_128["elapsed_ms"]), 1),
        }
    finally:
        gov.release()


if __name__ == "__main__":
    import json

    print(json.dumps(benchmark_native_cpu_plugin(gear="auto"), indent=2))
