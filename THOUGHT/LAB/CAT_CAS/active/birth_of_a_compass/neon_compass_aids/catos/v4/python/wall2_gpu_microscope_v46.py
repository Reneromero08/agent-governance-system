#!/usr/bin/env python3
"""wall2_gpu_microscope_v46.py - Move 2: Desktop-Safe RTX 3060 PTX Wall-2 S_5 & TreeEval Microscope.

Points CatOS v4's self-aware `--gear auto` RTX 3060 PTX engine (Plugin #11 `plugin_wall2_s5_gpu.so`,
zero `nvcc`, zero AVX/BMI, `fcntl.flock` GPU turn lock, automatic OpenMP CPU fallback) directly at
the real unrestricted `C-Wall 2` math from immutable `core_wall2_harness.py`:
  1. Bit-for-bit verification of CPU OpenMP & RTX 3060 PTX against `core_wall2_harness.py`
     (`oracle_balanced_s5_pingpong` and `oracle_tall_skinny_treeeval`).
  2. High-throughput GPU execution: 262,144 exact `balanced_s5_pingpong` trajectories (forward +
     exact algebraic backward reversal = 134.2M `S_5` transitions) and 262,144 `tall_skinny_treeeval`
     instances in milliseconds.
  3. Exhaustive `2^16 = 65,536` `w = 16` tape Wall-2 microscope comparing non-abelian `S_5` vs
     matched 120-element Abelian `Z_120` control across depths `t = 1, 2, 4, 8, 16`: measures exact
     state-space mixing `|Im(q)|`, Shannon entropy `H(q)`, and left-right recursive-suspension
     boundary cut distinctness (`max = 256` per right half) with honest `wall2_branch_status = OPEN`.
"""
from __future__ import annotations

import ctypes
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
LAB_ROOT = V4_DIR.parents[5]
WALL2_CORE_DIR = LAB_ROOT / "CAT_CAS" / "active" / "c_wall_2_multitape" / "moonshot_core"
W2_GPU_SRC = V4_DIR / "plugins" / "plugin_wall2_s5_gpu.c"
W2_GPU_HDR = V4_DIR / "include" / "catos_wall2_gpu.h"
DEFAULT_V46_BUILD = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v46_build"

for _p in (str(V4_DIR / "python"), str(WALL2_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core_wall2_harness as w2h  # noqa: E402
import holo_drive_v4 as hv4  # noqa: E402
from resource_gears_v4 import FairShareGovernorV4  # noqa: E402


class W2S5Table(ctypes.Structure):
    _fields_ = [
        ("mul", ctypes.c_uint8 * (120 * 120)),
        ("nlL", ctypes.c_uint8 * 120),
        ("nlR", ctypes.c_uint8 * 120),
        ("id_elem", ctypes.c_uint32),
        ("gL0", ctypes.c_uint32),
        ("gL1", ctypes.c_uint32),
        ("gR0", ctypes.c_uint32),
        ("gR1", ctypes.c_uint32),
        ("inv_gL0", ctypes.c_uint32),
        ("inv_gL1", ctypes.c_uint32),
        ("inv_gR0", ctypes.c_uint32),
        ("inv_gR1", ctypes.c_uint32),
    ]


def _find_inverse(mul: Sequence[Sequence[int]], g: int, id_elem: int) -> int:
    for h in range(120):
        if mul[g][h] == id_elem and mul[h][g] == id_elem:
            return h
    raise RuntimeError(f"Element {g} has no inverse")


def make_s5_table() -> W2S5Table:
    """Build exact ctypes W2S5Table directly from immutable core_wall2_harness.S5."""
    s5 = w2h.S5
    tbl = W2S5Table()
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
    tbl.inv_gL0 = _find_inverse(s5.mul, s5.gL0, s5.id_elem)
    tbl.inv_gL1 = _find_inverse(s5.mul, s5.gL1, s5.id_elem)
    tbl.inv_gR0 = _find_inverse(s5.mul, s5.gR0, s5.id_elem)
    tbl.inv_gR1 = _find_inverse(s5.mul, s5.gR1, s5.id_elem)
    return tbl


def make_abelian_z120_table() -> W2S5Table:
    """Matched 120-element commutative Z_120 control (identical nlL/nlR, commutative group law!)."""
    s5 = w2h.S5
    tbl = W2S5Table()
    for i in range(120):
        off = i * 120
        for j in range(120):
            tbl.mul[off + j] = (i + j) % 120
        tbl.nlL[i] = s5.nlL[i]
        tbl.nlR[i] = s5.nlR[i]
    tbl.id_elem = 0
    # 4 coprime/distinct additive generators matching the orders of gL0..gR1
    tbl.gL0, tbl.gL1, tbl.gR0, tbl.gR1 = 24, 60, 40, 30
    tbl.inv_gL0, tbl.inv_gL1 = (120 - 24) % 120, (120 - 60) % 120
    tbl.inv_gR0, tbl.inv_gR1 = (120 - 40) % 120, (120 - 30) % 120
    return tbl


def build_wall2_gpu_plugin(build_dir: Optional[Path] = None) -> Path:
    bdir = build_dir or DEFAULT_V46_BUILD
    bdir.mkdir(parents=True, exist_ok=True)
    so_path = bdir / "plugin_wall2_s5_gpu.so"
    src_mtime = max(W2_GPU_SRC.stat().st_mtime, W2_GPU_HDR.stat().st_mtime)
    if so_path.is_file() and so_path.stat().st_mtime >= src_mtime:
        return so_path
    cmd = [
        "gcc", *hv4.C_FLAGS, "-O3", "-fopenmp", "-fPIC", "-shared",
        str(W2_GPU_SRC), "-ldl", "-o", str(so_path),
    ]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"Failed compiling plugin_wall2_s5_gpu.so:\n{r.stderr}")
    return so_path


def _pack_bits_u32(bits: Sequence[int]) -> int:
    v = 0
    for i, b in enumerate(bits):
        if b & 1:
            v |= (1 << i)
    return v


def _unpack_bits_u32(val: int, w: int) -> Tuple[int, ...]:
    return tuple((val >> i) & 1 for i in range(w))


def _shannon_entropy_u8(arr: np.ndarray, n_bins: int) -> Tuple[int, float]:
    counts = np.bincount(arr.astype(np.int64), minlength=n_bins)
    nz = counts[counts > 0].astype(np.float64)
    p = nz / nz.sum()
    ent = float(-(p * np.log2(p)).sum())
    return int(len(nz)), ent


class Wall2GpuMicroscopeV46:
    """Gear-governed RTX 3060 PTX + OpenMP microscope for exact Wall-2 S_5 & TreeEval search."""

    def __init__(
        self,
        gear: str = "auto",
        registry_path: Optional[Path] = None,
        build_dir: Optional[Path] = None,
    ) -> None:
        self.governor = FairShareGovernorV4(gear=gear, registry_path=registry_path)
        self.so_path = build_wall2_gpu_plugin(build_dir or DEFAULT_V46_BUILD)
        self.lib = ctypes.CDLL(str(self.so_path))
        self.s5_tbl = make_s5_table()
        self.z120_tbl = make_abelian_z120_table()

        tbl_p = ctypes.POINTER(W2S5Table)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        dbl_p = ctypes.POINTER(ctypes.c_double)

        self.lib.w2_cpu_s5_pingpong_batch.argtypes = [
            tbl_p, u32_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int, u32_p, u8_p, u32_p, u8_p, ctypes.c_int,
        ]
        self.lib.w2_cpu_s5_pingpong_batch.restype = ctypes.c_int

        self.lib.w2_gpu_s5_pingpong_batch.argtypes = [
            tbl_p, u32_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32,
            u32_p, u8_p, u32_p, u8_p, dbl_p,
        ]
        self.lib.w2_gpu_s5_pingpong_batch.restype = ctypes.c_int

        self.lib.w2_cpu_treeeval_batch.argtypes = [
            tbl_p, u64_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, u8_p, ctypes.c_int,
        ]
        self.lib.w2_cpu_treeeval_batch.restype = ctypes.c_int

        self.lib.w2_gpu_treeeval_batch.argtypes = [
            tbl_p, u64_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, u8_p, dbl_p,
        ]
        self.lib.w2_gpu_treeeval_batch.restype = ctypes.c_int

    def __enter__(self) -> "Wall2GpuMicroscopeV46":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.governor.release()

    def run_s5_batch(
        self,
        init_tapes: np.ndarray,
        width_w: int,
        t_sweeps: int,
        do_reverse: bool = True,
        table: Optional[W2S5Table] = None,
        force_cpu: bool = False,
    ) -> Dict[str, Any]:
        tapes = np.ascontiguousarray(init_tapes, dtype=np.uint32)
        n = len(tapes)
        tbl = self.s5_tbl if table is None else table
        ft = np.zeros(n, dtype=np.uint32)
        fq = np.zeros(n, dtype=np.uint8)
        rt = np.zeros(n, dtype=np.uint32) if do_reverse else None
        rq = np.zeros(n, dtype=np.uint8) if do_reverse else None

        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        rt_p = rt.ctypes.data_as(u32_p) if rt is not None else None
        rq_p = rq.ctypes.data_as(u8_p) if rq is not None else None

        info = self.governor.rebalance()
        use_gpu = (not force_cpu) and bool(info["gpu_active"])
        backend = "cpu_openmp"
        kernel_ms = 0.0
        t0 = time.perf_counter()

        if use_gpu:
            with self.governor.gpu_turn(timeout_s=5.0) as got_turn:
                if got_turn:
                    kms = ctypes.c_double(0.0)
                    rc = int(self.lib.w2_gpu_s5_pingpong_batch(
                        ctypes.byref(tbl),
                        tapes.ctypes.data_as(u32_p), n, int(width_w), int(t_sweeps),
                        1 if do_reverse else 0,
                        int(info["granted_vram_mib"]),
                        int(self.governor.last_cfg.gpu_yield_us),
                        ft.ctypes.data_as(u32_p), fq.ctypes.data_as(u8_p),
                        rt_p, rq_p, ctypes.byref(kms),
                    ))
                    if rc == 0:
                        backend = "rtx_3060_ptx"
                        kernel_ms = float(kms.value)
        if backend == "cpu_openmp":
            rc = int(self.lib.w2_cpu_s5_pingpong_batch(
                ctypes.byref(tbl),
                tapes.ctypes.data_as(u32_p), n, int(width_w), int(t_sweeps),
                1 if do_reverse else 0,
                ft.ctypes.data_as(u32_p), fq.ctypes.data_as(u8_p),
                rt_p, rq_p, int(self.governor.last_cfg.omp_sweep_threads),
            ))
            if rc != 0:
                raise RuntimeError(f"w2_cpu_s5_pingpong_batch failed rc={rc}")
            kernel_ms = (time.perf_counter() - t0) * 1000.0

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "backend": backend,
            "final_tapes": ft,
            "final_q": fq,
            "restored_tapes": rt,
            "restored_q": rq,
            "kernel_ms": kernel_ms,
            "wall_ms": wall_ms,
        }

    def run_treeeval_batch(
        self,
        packed_leaves: np.ndarray,
        n_leaves: int,
        height_h: int,
        bits_b: int,
        force_cpu: bool = False,
    ) -> Dict[str, Any]:
        inp = np.ascontiguousarray(packed_leaves, dtype=np.uint64)
        n = len(inp)
        out = np.zeros(n, dtype=np.uint8)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        u8_p = ctypes.POINTER(ctypes.c_uint8)

        info = self.governor.rebalance()
        use_gpu = (not force_cpu) and bool(info["gpu_active"])
        backend = "cpu_openmp"
        kernel_ms = 0.0
        t0 = time.perf_counter()

        if use_gpu:
            with self.governor.gpu_turn(timeout_s=5.0) as got_turn:
                if got_turn:
                    kms = ctypes.c_double(0.0)
                    rc = int(self.lib.w2_gpu_treeeval_batch(
                        ctypes.byref(self.s5_tbl),
                        inp.ctypes.data_as(u64_p), n, int(n_leaves), int(height_h), int(bits_b),
                        int(info["granted_vram_mib"]),
                        int(self.governor.last_cfg.gpu_yield_us),
                        out.ctypes.data_as(u8_p), ctypes.byref(kms),
                    ))
                    if rc == 0:
                        backend = "rtx_3060_ptx"
                        kernel_ms = float(kms.value)
        if backend == "cpu_openmp":
            rc = int(self.lib.w2_cpu_treeeval_batch(
                ctypes.byref(self.s5_tbl),
                inp.ctypes.data_as(u64_p), n, int(n_leaves), int(height_h), int(bits_b),
                out.ctypes.data_as(u8_p), int(self.governor.last_cfg.omp_sweep_threads),
            ))
            if rc != 0:
                raise RuntimeError(f"w2_cpu_treeeval_batch failed rc={rc}")
            kernel_ms = (time.perf_counter() - t0) * 1000.0

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {"backend": backend, "roots": out, "kernel_ms": kernel_ms, "wall_ms": wall_ms}

    def run_full_wall2_microscope_suite(self) -> Dict[str, Any]:
        """Verify bit-parity vs core_wall2_harness, benchmark 262k GPU batch, & scan all 65,536 w=16 S_5 vs Z_120 tapes!"""
        t0 = time.perf_counter()
        rng = np.random.default_rng(202646)

        # 1. Exact Bit-For-Bit Parity vs Immutable Python core_wall2_harness.py!
        n_par = 256
        w_par, t_par = 16, 16
        tapes_par = rng.integers(0, 1 << w_par, size=(n_par,), dtype=np.uint32)
        t_py0 = time.perf_counter()
        py_ft, py_fq = [], []
        for val in tapes_par:
            q, tup = w2h.oracle_balanced_s5_pingpong(_unpack_bits_u32(int(val), w_par), t_par)
            py_fq.append(q)
            py_ft.append(_pack_bits_u32(tup))
        py_s5_ms = (time.perf_counter() - t_py0) * 1000.0
        py_ft_arr = np.array(py_ft, dtype=np.uint32)
        py_fq_arr = np.array(py_fq, dtype=np.uint8)

        cpu_par = self.run_s5_batch(tapes_par, w_par, t_par, do_reverse=True, force_cpu=True)
        gpu_par = self.run_s5_batch(tapes_par, w_par, t_par, do_reverse=True, force_cpu=False)

        s5_cpu_match = bool(
            np.array_equal(py_ft_arr, cpu_par["final_tapes"])
            and np.array_equal(py_fq_arr, cpu_par["final_q"])
            and np.array_equal(tapes_par, cpu_par["restored_tapes"])
            and bool(np.all(cpu_par["restored_q"] == self.s5_tbl.id_elem))
        )
        s5_gpu_match = bool(
            np.array_equal(py_ft_arr, gpu_par["final_tapes"])
            and np.array_equal(py_fq_arr, gpu_par["final_q"])
            and np.array_equal(tapes_par, gpu_par["restored_tapes"])
            and bool(np.all(gpu_par["restored_q"] == self.s5_tbl.id_elem))
        )

        # TreeEval bit-parity check vs core_wall2_harness.oracle_tall_skinny_treeeval!
        nl, hh, bb = 16, 16, 3
        mask_b = (1 << bb) - 1
        raw_leaves = rng.integers(0, 1 << bb, size=(n_par, nl), dtype=np.uint64)
        packed_par = np.zeros(n_par, dtype=np.uint64)
        for i in range(nl):
            packed_par |= (raw_leaves[:, i] & mask_b) << np.uint64(i * bb)
        t_pyt0 = time.perf_counter()
        py_roots = np.array([
            w2h.oracle_tall_skinny_treeeval([int(x) for x in raw_leaves[r]], hh, bb)
            for r in range(n_par)
        ], dtype=np.uint8)
        py_te_ms = (time.perf_counter() - t_pyt0) * 1000.0
        cpu_te = self.run_treeeval_batch(packed_par, nl, hh, bb, force_cpu=True)
        gpu_te = self.run_treeeval_batch(packed_par, nl, hh, bb, force_cpu=False)
        te_parity_ok = bool(np.array_equal(py_roots, cpu_te["roots"]) and np.array_equal(py_roots, gpu_te["roots"]))

        # 2. High-Throughput 262,144-Trajectory RTX 3060 PTX Batch Benchmark (Forward + Exact Backward!)
        n_big = 262144
        tapes_big = rng.integers(0, 1 << 16, size=(n_big,), dtype=np.uint32)
        res_big_cpu = self.run_s5_batch(tapes_big, 16, 16, do_reverse=True, force_cpu=True)
        res_big_gpu = self.run_s5_batch(tapes_big, 16, 16, do_reverse=True, force_cpu=False)
        big_exact_rev = bool(
            np.array_equal(tapes_big, res_big_gpu["restored_tapes"])
            and bool(np.all(res_big_gpu["restored_q"] == self.s5_tbl.id_elem))
            and np.array_equal(res_big_cpu["final_tapes"], res_big_gpu["final_tapes"])
            and np.array_equal(res_big_cpu["final_q"], res_big_gpu["final_q"])
        )
        # Forward + backward = 2 * 16 * 16 = 512 exact S_5 cell transitions per trajectory!
        total_s5_trans = n_big * 16 * 16 * 2  # 134,217,728 exact S_5 transitions
        py_rate_m_s = (n_par * 16 * 16) / max(1e-6, py_s5_ms * 1000.0)  # M transitions/sec
        cpu_rate_m_s = total_s5_trans / max(1e-6, res_big_cpu["kernel_ms"] * 1000.0)
        gpu_rate_m_s = total_s5_trans / max(1e-6, res_big_gpu["kernel_ms"] * 1000.0)

        # 262,144 TreeEval instances (H=16, b=3, n_leaves=16 -> 67.1M nonlinear S_5 tree node ops!)
        packed_big_te = rng.integers(0, 1 << 48, size=(n_big,), dtype=np.uint64)
        te_big_gpu = self.run_treeeval_batch(packed_big_te, 16, 16, 3, force_cpu=False)
        te_distinct, te_ent = _shannon_entropy_u8(te_big_gpu["roots"], 8)

        # 3. Real Wall-2 Frontier Microscope: Exhaustive ALL 2^16 = 65,536 w=16 Tapes (S_5 vs Z_120!)
        # Measures state mixing |Im(q)|, Shannon entropy H(q), AND left-right recursive-suspension
        # boundary cut distinctness (fixing right half R in 0..255, sweeping all 256 left halves L)!
        all_65536 = np.arange(65536, dtype=np.uint32)
        microscope_rows: List[Dict[str, Any]] = []
        for t_d in (1, 2, 4, 8, 16):
            r_s5 = self.run_s5_batch(all_65536, 16, t_d, do_reverse=False, table=self.s5_tbl, force_cpu=False)
            r_ab = self.run_s5_batch(all_65536, 16, t_d, do_reverse=False, table=self.z120_tbl, force_cpu=False)
            s5_im, s5_ent = _shannon_entropy_u8(r_s5["final_q"], 120)
            ab_im, ab_ent = _shannon_entropy_u8(r_ab["final_q"], 120)

            # For each fixed right-half R (high 8 bits), count distinct boundary pairs (final_q, final_R)
            # across all 256 left halves L (low 8 bits): max=256 means ZERO compressible boundary collisions!
            s5_codes = (r_s5["final_q"].astype(np.uint32) << 8) | ((r_s5["final_tapes"] >> 8) & 0xFF)
            ab_codes = (r_ab["final_q"].astype(np.uint32) << 8) | ((r_ab["final_tapes"] >> 8) & 0xFF)
            # Reshape as (256 R_init, 256 L_init) since all_65536 = R_init * 256 + L_init
            s5_mat = s5_codes.reshape(256, 256)
            ab_mat = ab_codes.reshape(256, 256)
            s5_cut_uniq = float(np.mean([len(np.unique(s5_mat[r])) for r in range(0, 256, 4)]))
            ab_cut_uniq = float(np.mean([len(np.unique(ab_mat[r])) for r in range(0, 256, 4)]))

            microscope_rows.append({
                "t_sweeps": t_d,
                "s5_distinct_q": s5_im,
                "s5_entropy_bits": round(s5_ent, 4),
                "s5_mean_cut_states_of_256": round(s5_cut_uniq, 2),
                "z120_abelian_distinct_q": ab_im,
                "z120_abelian_entropy_bits": round(ab_ent, 4),
                "z120_mean_cut_states_of_256": round(ab_cut_uniq, 2),
                "gpu_kernel_ms": round(r_s5["kernel_ms"], 2),
            })

        s5_final = microscope_rows[-1]
        passed = bool(
            s5_cpu_match
            and s5_gpu_match
            and te_parity_ok
            and big_exact_rev
            and s5_final["s5_distinct_q"] == 120
            and s5_final["s5_entropy_bits"] >= 6.85
            and s5_final["s5_mean_cut_states_of_256"] >= 245.0
            and te_distinct == 8
            and (gpu_rate_m_s / max(1e-6, py_rate_m_s)) >= 100.0
        )
        return {
            "passed": passed,
            "wall2_branch_status": "OPEN",
            "active_backend": res_big_gpu["backend"],
            "parity_vs_core_wall2_harness": {
                "s5_cpu_exact": s5_cpu_match,
                "s5_gpu_exact": s5_gpu_match,
                "treeeval_cpu_gpu_exact": te_parity_ok,
            },
            "throughput_262k_s5_fwd_rev": {
                "n_trajectories": n_big,
                "total_s5_transitions": total_s5_trans,
                "exact_zero_bit_backward_rev_all": big_exact_rev,
                "python_m_trans_per_sec": round(py_rate_m_s, 3),
                "cpu_openmp_m_trans_per_sec": round(cpu_rate_m_s, 1),
                "gpu_ptx_m_trans_per_sec": round(gpu_rate_m_s, 1),
                "speedup_vs_python_x": round(gpu_rate_m_s / max(1e-6, py_rate_m_s), 1),
                "gpu_kernel_ms": round(res_big_gpu["kernel_ms"], 2),
                "cpu_kernel_ms": round(res_big_cpu["kernel_ms"], 2),
            },
            "treeeval_262k_h16_b3": {
                "backend": te_big_gpu["backend"],
                "kernel_ms": round(te_big_gpu["kernel_ms"], 2),
                "distinct_roots_of_8": te_distinct,
                "root_entropy_bits": round(te_ent, 4),
                "py_256_ms": round(py_te_ms, 2),
            },
            "exhaustive_65536_w16_s5_vs_z120_microscope": microscope_rows,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
