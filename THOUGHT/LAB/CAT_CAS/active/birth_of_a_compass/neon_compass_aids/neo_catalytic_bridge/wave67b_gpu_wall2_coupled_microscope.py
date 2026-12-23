#!/usr/bin/env python3
"""wave67b_gpu_wall2_coupled_microscope.py - RTX 3060 PTX Wall-2 3rd Core Family Microscope (`coupled_2tape_nonoblivious`) + KBQA Address-Predictability Scan.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave67_frontier_breakthrough.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Extend CatOS v4.6's RTX 3060 PTX Wall-2 microscope to the missing 3rd unrestricted core family (`coupled_2tape_nonoblivious` from immutable `core_wall2_harness.py`) with zero AVX/BMI, verify 1,024/1,024 bit-for-bit parity (Python === CPU OpenMP === RTX 3060 PTX), benchmark 262,144 trajectories under CatOS v4.5 `--gear auto` fair-share lock, and run an exhaustive 65,536-pair (w=8, 2^8 x 2^8) KBQA adaptive head-address predictability scan measuring H(h0, h1) and H(h0, h1 | local_cut) across steps=4..64
BRANCH_STATUS: OPEN
OFF_MOONSHOT: GPU-accelerated diagnostic microscope for Wall-2 3rd family & KBQA address-predictability measurement (no Wall-2 crossing claimed)

CONSTRUCTION INPUTS: wall2_coupled_gpu_v67.c (zero-AVX C11 OpenMP + inline PTX 7.0), read-only immutable
  core_wall2_harness.py (`oracle_coupled_2tape_nonoblivious`, `S5`), and CatOS v4.5 FairShareGovernorV4 (`gear='auto'`).
VERIFICATION INPUTS: objdump -d zero-AVX/BMI audit, 1,024-case bit-for-bit differential parity against
  core_wall2_harness.py, 262,144-trajectory GPU throughput vs Python, and exhaustive 65,536-pair w=8
  head-position entropy & local-cut conditional entropy scan (wall2_branch_status = OPEN).
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_PY = THIS_DIR.parent / "catos" / "v4" / "python"
LAB_ROOT = THIS_DIR.parents[4]
REPO_ROOT = THIS_DIR.parents[6]
WALL2_CORE_DIR = LAB_ROOT / "CAT_CAS" / "active" / "c_wall_2_multitape" / "moonshot_core"
C_SRC = THIS_DIR / "wall2_coupled_gpu_v67.c"
BUILD_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave67_w2_coupled_build"

for _p in (str(CATOS_V4_PY), str(WALL2_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core_wall2_harness as w2h  # noqa: E402
import holo_drive_v4 as hv4  # noqa: E402
from resource_gears_v4 import FairShareGovernorV4  # noqa: E402

BANNED_INSN_RE = re.compile(
    r"\b(ymm\d+|zmm\d+|vmov\w*|vadd\w*|vmul\w*|vpadd\w*|vpxor\w*|vsub\w*|"
    r"vfmadd\w*|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)


class W2CS5Table(ctypes.Structure):
    _fields_ = [
        ("mul", ctypes.c_uint8 * (120 * 120)),
        ("nlL", ctypes.c_uint8 * 120),
        ("nlR", ctypes.c_uint8 * 120),
        ("id_elem", ctypes.c_uint32),
        ("gL0", ctypes.c_uint32),
        ("gL1", ctypes.c_uint32),
        ("gR0", ctypes.c_uint32),
        ("gR1", ctypes.c_uint32),
    ]


def _make_table() -> W2CS5Table:
    s5 = w2h.S5
    tbl = W2CS5Table()
    for i in range(120):
        row = s5.mul[i]
        off = i * 120
        for j in range(120):
            tbl.mul[off + j] = row[j]
        tbl.nlL[i] = s5.nlL[i]
        tbl.nlR[i] = s5.nlR[i]
    tbl.id_elem = s5.id_elem
    tbl.gL0, tbl.gL1 = s5.gL0, s5.gL1
    tbl.gR0, tbl.gR1 = s5.gR0, s5.gR1
    return tbl


def _build_and_audit_plugin() -> Tuple[Path, int]:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    so_path = BUILD_DIR / "plugin_wall2_coupled_v67.so"
    if (not so_path.is_file()) or so_path.stat().st_mtime < C_SRC.stat().st_mtime:
        cmd = [
            "gcc", *hv4.C_FLAGS, "-O3", "-fopenmp", "-fPIC", "-shared",
            str(C_SRC), "-ldl", "-o", str(so_path),
        ]
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
        if r.returncode != 0:
            raise RuntimeError(f"Compile failed:\n{r.stderr}")
    dis = subprocess.run(["objdump", "-d", str(so_path)], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
    banned = sum(1 for ln in dis.stdout.splitlines() if "\t" in ln and BANNED_INSN_RE.search(ln.split("\t", 2)[-1]))
    return so_path, banned


def _entropy_bits(counts: np.ndarray) -> float:
    tot = float(counts.sum())
    if tot <= 0.0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-np.sum(p * np.log2(p)))


def _unpack_bits(val: int, w: int) -> Tuple[int, ...]:
    return tuple((val >> i) & 1 for i in range(w))


def _pack_bits(bits: Sequence[int]) -> int:
    out = 0
    for i, b in enumerate(bits):
        if b:
            out |= (1 << i)
    return out


def run_wave67b_gpu_wall2_coupled_microscope() -> Dict[str, Any]:
    """Audit zero-AVX coupled_2tape_nonoblivious GPU plugin, run 262k benchmark, & KBQA entropy scan."""
    t0 = time.perf_counter()
    so_path, banned_avx = _build_and_audit_plugin()
    lib = ctypes.CDLL(str(so_path))

    tbl = _make_table()
    tbl_p = ctypes.byref(tbl)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)

    lib.w2c_cpu_coupled_2tape_batch.argtypes = [
        ctypes.POINTER(W2CS5Table), u32p, u32p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u32p, u32p, u8p, u8p, u8p, u32p, ctypes.c_int,
    ]
    lib.w2c_cpu_coupled_2tape_batch.restype = ctypes.c_int

    lib.w2c_gpu_coupled_2tape_batch.argtypes = [
        ctypes.POINTER(W2CS5Table), u32p, u32p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        u32p, u32p, u8p, u8p, u8p, u32p, ctypes.POINTER(ctypes.c_double),
    ]
    lib.w2c_gpu_coupled_2tape_batch.restype = ctypes.c_int

    harness_sha = hashlib.sha256((WALL2_CORE_DIR / "core_wall2_harness.py").read_bytes()).hexdigest()

    gov = FairShareGovernorV4(gear="auto")
    try:
        info = gov.rebalance()
        cfg = gov.last_cfg
        use_gpu = bool(info["gpu_active"])
        vram_mib = int(info.get("granted_vram_mib", 0))
        yield_us = int(cfg.gpu_yield_us)
        n_threads = int(cfg.omp_sweep_threads)

        def _run_batch(in0: np.ndarray, in1: np.ndarray, w: int, steps: int, force_cpu: bool = False):
            n = len(in0)
            o0 = np.zeros(n, dtype=np.uint32)
            o1 = np.zeros(n, dtype=np.uint32)
            fq = np.zeros(n, dtype=np.uint8)
            fh0 = np.zeros(n, dtype=np.uint8)
            fh1 = np.zeros(n, dtype=np.uint8)
            rev = np.zeros(n, dtype=np.uint32)
            if use_gpu and not force_cpu:
                kms = ctypes.c_double(0.0)
                with gov.gpu_turn(timeout_s=5.0) as got_turn:
                    assert got_turn, "Timed out waiting for GPU turn lock"
                    rc = int(lib.w2c_gpu_coupled_2tape_batch(
                        tbl_p, in0.ctypes.data_as(u32p), in1.ctypes.data_as(u32p),
                        n, w, steps, vram_mib, yield_us,
                        o0.ctypes.data_as(u32p), o1.ctypes.data_as(u32p),
                        fq.ctypes.data_as(u8p), fh0.ctypes.data_as(u8p), fh1.ctypes.data_as(u8p),
                        rev.ctypes.data_as(u32p), ctypes.byref(kms),
                    ))
                assert rc == 0, f"GPU batch failed rc={rc}"
                return o0, o1, fq, fh0, fh1, rev, float(kms.value)
            tc0 = time.perf_counter()
            rc = int(lib.w2c_cpu_coupled_2tape_batch(
                tbl_p, in0.ctypes.data_as(u32p), in1.ctypes.data_as(u32p),
                n, w, steps,
                o0.ctypes.data_as(u32p), o1.ctypes.data_as(u32p),
                fq.ctypes.data_as(u8p), fh0.ctypes.data_as(u8p), fh1.ctypes.data_as(u8p),
                rev.ctypes.data_as(u32p), n_threads,
            ))
            assert rc == 0, f"CPU batch failed rc={rc}"
            return o0, o1, fq, fh0, fh1, rev, (time.perf_counter() - tc0) * 1000.0

        # 1. Exact 1,024-case bit-for-bit parity: Python oracle === CPU OpenMP === RTX 3060 PTX!
        rng = np.random.default_rng(672026)
        n_par = 1024
        w_par, s_par = 16, 48
        p_in0 = rng.integers(0, 1 << w_par, size=(n_par,), dtype=np.uint32)
        p_in1 = rng.integers(0, 1 << w_par, size=(n_par,), dtype=np.uint32)

        c0, c1, cq, ch0, ch1, crev, cpu_par_ms = _run_batch(p_in0, p_in1, w_par, s_par, force_cpu=True)
        g0, g1, gq, gh0, gh1, grev, gpu_par_ms = _run_batch(p_in0, p_in1, w_par, s_par, force_cpu=False)

        t_py0 = time.perf_counter()
        py_matches = 0
        for i in range(n_par):
            eq, et0, et1, erev = w2h.oracle_coupled_2tape_nonoblivious(
                _unpack_bits(int(p_in0[i]), w_par),
                _unpack_bits(int(p_in1[i]), w_par),
                s_par,
            )
            if eq == int(c0[i] * 0 + cq[i]) and _pack_bits(et0) == int(c0[i]) and _pack_bits(et1) == int(c1[i]) and erev == int(crev[i]):
                py_matches += 1
        py_ms_1024 = (time.perf_counter() - t_py0) * 1000.0

        cpu_gpu_exact = bool(
            np.array_equal(c0, g0)
            and np.array_equal(c1, g1)
            and np.array_equal(cq, gq)
            and np.array_equal(ch0, gh0)
            and np.array_equal(ch1, gh1)
            and np.array_equal(crev, grev)
        )

        # 2. High-Throughput 262,144-Trajectory Batch (w=16, steps=64 -> 16.78M coupled non-oblivious steps!)
        n_big = 262144
        w_big, s_big = 16, 64
        b_in0 = rng.integers(0, 1 << w_big, size=(n_big,), dtype=np.uint32)
        b_in1 = rng.integers(0, 1 << w_big, size=(n_big,), dtype=np.uint32)
        _, _, _, _, _, _, cpu_big_ms = _run_batch(b_in0, b_in1, w_big, s_big, force_cpu=True)
        _, _, _, _, _, big_rev, gpu_big_ms = _run_batch(b_in0, b_in1, w_big, s_big, force_cpu=False)

        total_steps_big = n_big * s_big
        py_est_ms_big = py_ms_1024 * (n_big / n_par) * (s_big / s_par)
        speedup_vs_py = py_est_ms_big / max(1e-6, gpu_big_ms)
        gpu_m_steps_s = (total_steps_big / max(1e-6, gpu_big_ms / 1000.0)) / 1e6
        cpu_m_steps_s = (total_steps_big / max(1e-6, cpu_big_ms / 1000.0)) / 1e6

        # 3. Exhaustive 65,536-Pair w=8 KBQA Adaptive Address-Predictability Scan (ALL 2^8 x 2^8 tape pairs!)
        # Measures:
        #   - H(h0, h1): joint head-position entropy (max = log2(64) = 6.0 bits)
        #   - H(h0, h1 | cut_8b): conditional entropy given 8 local cut bits (low 4 bits of t0 + high 4 bits of t1)
        #   - I((h0, h1); cut_8b) = H(h0, h1) - H(h0, h1 | cut_8b): bits predictable from an 8-bit local cut
        #   - H(q): S_5 control state entropy (max = log2(120) = 6.9069 bits)
        grid = np.arange(65536, dtype=np.uint32)
        ex_in0 = grid & 0xFF
        ex_in1 = (grid >> 8) & 0xFF
        # 8-bit local boundary cut: low 4 bits of t0 (near h0=0) + high 4 bits of t1 (near h1=7)
        cut_8b = (ex_in0 & 0x0F) | (((ex_in1 >> 4) & 0x0F) << 4)

        kbqa_scan_rows: List[Dict[str, Any]] = []
        for st in (4, 8, 16, 32, 64):
            _, _, fq_s, fh0_s, fh1_s, rev_s, ms_s = _run_batch(ex_in0, ex_in1, 8, st, force_cpu=False)
            head_pair = fh0_s.astype(np.int32) * 8 + fh1_s.astype(np.int32)  # 0..63
            h_heads = _entropy_bits(np.bincount(head_pair, minlength=64))
            h_q = _entropy_bits(np.bincount(fq_s.astype(np.int32), minlength=120))
            distinct_q = int(np.count_nonzero(np.bincount(fq_s.astype(np.int32), minlength=120)))
            distinct_heads = int(np.count_nonzero(np.bincount(head_pair, minlength=64)))

            # Conditional entropy H(h0, h1 | cut_8b) across all 256 cut classes (256 tapes each)
            joint_idx = cut_8b.astype(np.int32) * 64 + head_pair
            joint_cnt = np.bincount(joint_idx, minlength=256 * 64).reshape(256, 64)
            cond_h = float(np.mean([_entropy_bits(joint_cnt[c]) for c in range(256)]))
            mi_cut = max(0.0, h_heads - cond_h)

            # Worst-case & average Bayes-optimal guess accuracy of (h0, h1) given the 8-bit local cut
            cut_best_acc = float(np.sum(np.max(joint_cnt, axis=1)) / 65536.0)
            uncond_best_acc = float(np.max(np.bincount(head_pair, minlength=64)) / 65536.0)

            kbqa_scan_rows.append({
                "steps": st,
                "kernel_ms": round(ms_s, 3),
                "distinct_q_of_120": distinct_q,
                "H_q_bits": round(h_q, 4),
                "distinct_head_pairs_of_64": distinct_heads,
                "H_head_pair_bits": round(h_heads, 4),
                "H_head_given_8b_cut_bits": round(cond_h, 4),
                "MI_head_vs_8b_cut_bits": round(mi_cut, 4),
                "bayes_acc_head_from_8b_cut": round(cut_best_acc, 4),
                "uncond_mode_acc_head": round(uncond_best_acc, 4),
                "mean_reversals": round(float(rev_s.mean()), 2),
            })
    finally:
        gov.release()

    # Verify late-step non-oblivious head dispersion (by step 64, 8-bit local cut leaves > 4.5 bits uncertainty!)
    row64 = kbqa_scan_rows[-1]
    passed = bool(
        banned_avx == 0
        and py_matches == n_par
        and cpu_gpu_exact
        and row64["distinct_q_of_120"] == 120
        and row64["H_head_given_8b_cut_bits"] > 4.5
        and row64["mean_reversals"] > 8.0
    )
    return {
        "passed": passed,
        "wall2_branch_status": "OPEN",
        "core_family": "coupled_2tape_nonoblivious (Axis-15b, 3rd core_wall2_harness family)",
        "core_wall2_harness_sha256": harness_sha[:16],
        "plugin_zero_avx_bmi": banned_avx == 0,
        "banned_avx_bmi_count": banned_avx,
        "active_backend": "rtx_3060_ptx" if use_gpu else "cpu_openmp",
        "parity_1024_cases": {
            "python_exact_matches": f"{py_matches}/{n_par}",
            "cpu_equals_gpu_exact": cpu_gpu_exact,
            "python_ms": round(py_ms_1024, 2),
            "cpu_openmp_ms": round(cpu_par_ms, 3),
            "gpu_ptx_ms": round(gpu_par_ms, 3),
        },
        "throughput_262k_w16_steps64": {
            "n_trajectories": n_big,
            "total_coupled_steps": total_steps_big,
            "cpu_openmp_ms": round(cpu_big_ms, 2),
            "cpu_m_steps_per_sec": round(cpu_m_steps_s, 1),
            "gpu_ptx_kernel_ms": round(gpu_big_ms, 3),
            "gpu_m_steps_per_sec": round(gpu_m_steps_s, 1),
            "speedup_vs_python_x": round(speedup_vs_py, 1),
            "mean_reversals": round(float(big_rev.mean()), 2),
        },
        "kbqa_exhaustive_65536_w8_address_predictability": kbqa_scan_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_wave67b_gpu_wall2_coupled_microscope(), indent=2))
