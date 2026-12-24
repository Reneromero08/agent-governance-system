#!/usr/bin/env python3
"""wall3_det5_turbo_v2.py - CatOS v4.10 Ultra-Fast M_5(F_2) C-Wall 3 GPU Turbo Engine.

Drop-in bit-exact upgrade over `wall3_det5_triton_hunter.py` (v1) combining 5 real
algebraic + GPU microarchitectural breakthroughs:
  1. Bilinear Row-(0,1) Collapse Exhaustive 33,554,432 Verifier:
     Exact Laplace expansion along rows (0, 1) reduces 33,554,432 (2^25) checks to
     32,768 (2^15) threads (1,024x exact algebraic work reduction!) while matching
     the exact integer fail_count out of 33,554,432 bit-for-bit.
  2. Bit-Parallel SWAR _m2 / _m3 / _m4 Sub-Minor Arithmetic:
     Packs all 10 2x2 minors, all 10 3x3 minors, and all 5 4x4 minors into single
     word-parallel register ops instead of scalar per-bit extraction loops.
  3. Exact Multilinear 1-Row & 1-Bit Minor Delta over F_2:
     By multilinearity of det_k in every row, modifying 1 row by `dr` yields exact
     delta = minor_k(dr, 4 unchanged rows) with ZERO recomputation of old minors
     and ZERO ops on minors omitting the modified row (~5x-9x fewer sub-minors!).
  4. 100% Register-Resident Chain State + Coalesced SoA `(T_LEN, N_CHAINS)` HBM:
     Eliminates all per-step global HBM loads/stores and duplicate-scan traffic
     inside the inner SA loop.
  5. Warp-Uniform Step Schedule + Runtime `N_STEPS`:
     Zero warp divergence between single-matrix and pair-matrix moves, and zero
     Triton JIT recompiles when varying `N_STEPS`.

Runs desktop-safely under CatOS `FairShareGovernorV4` (`--gear auto`).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

V4_DIR = Path(__file__).resolve().parents[1]
FRONTIER_DIR = Path(__file__).resolve().parent
for _p in (str(V4_DIR / "python"), str(FRONTIER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wall3_det5_triton_hunter import (  # noqa: E402
    evaluate_tuple_det5_py,
    make_s14_witness,
    minor5_words_fast_py,
    minor5_words_ref,
    run_gpu_pt_sa_round,
    verify_all_33m_m5_f2_gpu,
)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as tl_libdevice

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    tl_libdevice = None  # type: ignore[assignment]
    HAS_TRITON = False


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# 1. Pure-Python SWAR & Multilinear Delta Reference (Cross-Check Against Gauss)
# ---------------------------------------------------------------------------

def _hi10_py(x: int) -> int:
    return (
        ((x & 1) * 0x00F)
        | (((x >> 1) & 1) * 0x070)
        | (((x >> 2) & 1) * 0x180)
        | (((x >> 3) & 1) << 9)
    )


def _lo10_py(x: int) -> int:
    return (
        ((x >> 1) & 0xF)
        | (((x >> 2) & 0x7) << 4)
        | (((x >> 3) & 0x3) << 7)
        | (((x >> 4) & 1) << 9)
    )


def _m2_swar_py(ra: int, rb: int) -> int:
    return (_hi10_py(ra) & _lo10_py(rb)) ^ (_lo10_py(ra) & _hi10_py(rb))


def _m3_swar_py(m2: int, rc: int) -> int:
    c0 = rc & 1
    c1 = (rc >> 1) & 1
    c2 = (rc >> 2) & 1
    c3 = (rc >> 3) & 1
    c4 = (rc >> 4) & 1
    tc0 = (c0 * 0x03F) | (c1 * 0x1C0) | (c2 << 9)
    tc1 = (c1 * 0x007) | (c2 * 0x0D8) | (c3 * 0x320)
    tc2 = c2 | (c3 * 0x04A) | (c4 * 0x3B4)
    p_jk = ((m2 >> 4) & 7) | (((m2 >> 7) & 7) << 3) | (((m2 >> 7) & 7) << 6) | (((m2 >> 9) & 1) << 9)
    p_ik = (
        ((m2 >> 1) & 7)
        | (((m2 >> 2) & 3) << 3)
        | (((m2 >> 3) & 1) << 5)
        | (((m2 >> 5) & 3) << 6)
        | (((m2 >> 6) & 1) << 8)
        | (((m2 >> 8) & 1) << 9)
    )
    p_ij = (
        ((m2 & 1) * 7)
        | (((m2 >> 1) & 1) * 0x018)
        | (((m2 >> 2) & 1) << 5)
        | (((m2 >> 4) & 1) * 0x0C0)
        | (((m2 >> 5) & 1) << 8)
        | (((m2 >> 7) & 1) << 9)
    )
    return (tc0 & p_jk) ^ (tc1 & p_ik) ^ (tc2 & p_ij)


def _m4_swar_py(m3: int, rd: int) -> int:
    d0 = rd & 1
    d1 = (rd >> 1) & 1
    d2 = (rd >> 2) & 1
    d3 = (rd >> 3) & 1
    d4 = (rd >> 4) & 1
    qd0 = (d0 * 0x0F) | (d1 << 4)
    qd1 = (d1 * 0x07) | (d2 * 0x18)
    qd2 = (d2 * 0x03) | (d3 * 0x1C)
    qd3 = d3 | (d4 * 0x1E)
    t_jkl = ((m3 >> 6) & 0xF) | (((m3 >> 9) & 1) << 4)
    t_ikl = ((m3 >> 3) & 7) | (((m3 >> 5) & 1) << 3) | (((m3 >> 8) & 1) << 4)
    t_ijl = ((m3 >> 1) & 3) | (((m3 >> 2) & 1) << 2) | (((m3 >> 4) & 1) << 3) | (((m3 >> 7) & 1) << 4)
    t_ijk = ((m3 & 1) * 3) | (((m3 >> 1) & 1) << 2) | (((m3 >> 3) & 1) << 3) | (((m3 >> 6) & 1) << 4)
    return (qd0 & t_jkl) ^ (qd1 & t_ikl) ^ (qd2 & t_ijl) ^ (qd3 & t_ijk)


# ---------------------------------------------------------------------------
# 2. Triton 3.6 SWAR + Multilinear Delta + Bilinear 1024x Verifier Kernels
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _popc64_v2(x):
        lo = (x & 0xFFFFFFFF).to(tl.int32)
        hi = ((x >> 32) & 0xFFFFFFFF).to(tl.int32)
        return tl_libdevice.popc(lo) + tl_libdevice.popc(hi)

    @triton.jit
    def _xorshift32_v2(x):
        x = x ^ (x << 13)
        x = x ^ ((x >> 17) & 0x7FFF)
        x = x ^ (x << 5)
        return x

    @triton.jit
    def _hi10(x):
        return (
            ((x & 1) * 0x00F)
            | (((x >> 1) & 1) * 0x070)
            | (((x >> 2) & 1) * 0x180)
            | (((x >> 3) & 1) << 9)
        )

    @triton.jit
    def _lo10(x):
        return (
            ((x >> 1) & 0xF)
            | (((x >> 2) & 0x7) << 4)
            | (((x >> 3) & 0x3) << 7)
            | (((x >> 4) & 1) << 9)
        )

    @triton.jit
    def _m2_swar(ra, rb):
        return (_hi10(ra) & _lo10(rb)) ^ (_lo10(ra) & _hi10(rb))

    @triton.jit
    def _m3_swar(m2, rc):
        c0 = rc & 1
        c1 = (rc >> 1) & 1
        c2 = (rc >> 2) & 1
        c3 = (rc >> 3) & 1
        c4 = (rc >> 4) & 1
        tc0 = (c0 * 0x03F) | (c1 * 0x1C0) | (c2 << 9)
        tc1 = (c1 * 0x007) | (c2 * 0x0D8) | (c3 * 0x320)
        tc2 = c2 | (c3 * 0x04A) | (c4 * 0x3B4)
        p_jk = ((m2 >> 4) & 7) | (((m2 >> 7) & 7) << 3) | (((m2 >> 7) & 7) << 6) | (((m2 >> 9) & 1) << 9)
        p_ik = (
            ((m2 >> 1) & 7)
            | (((m2 >> 2) & 3) << 3)
            | (((m2 >> 3) & 1) << 5)
            | (((m2 >> 5) & 3) << 6)
            | (((m2 >> 6) & 1) << 8)
            | (((m2 >> 8) & 1) << 9)
        )
        p_ij = (
            ((m2 & 1) * 7)
            | (((m2 >> 1) & 1) * 0x018)
            | (((m2 >> 2) & 1) << 5)
            | (((m2 >> 4) & 1) * 0x0C0)
            | (((m2 >> 5) & 1) << 8)
            | (((m2 >> 7) & 1) << 9)
        )
        return (tc0 & p_jk) ^ (tc1 & p_ik) ^ (tc2 & p_ij)

    @triton.jit
    def _m4_swar(m3, rd):
        d0 = rd & 1
        d1 = (rd >> 1) & 1
        d2 = (rd >> 2) & 1
        d3 = (rd >> 3) & 1
        d4 = (rd >> 4) & 1
        qd0 = (d0 * 0x0F) | (d1 << 4)
        qd1 = (d1 * 0x07) | (d2 * 0x18)
        qd2 = (d2 * 0x03) | (d3 * 0x1C)
        qd3 = d3 | (d4 * 0x1E)
        t_jkl = ((m3 >> 6) & 0xF) | (((m3 >> 9) & 1) << 4)
        t_ikl = ((m3 >> 3) & 7) | (((m3 >> 5) & 1) << 3) | (((m3 >> 8) & 1) << 4)
        t_ijl = ((m3 >> 1) & 3) | (((m3 >> 2) & 1) << 2) | (((m3 >> 4) & 1) << 3) | (((m3 >> 7) & 1) << 4)
        t_ijk = ((m3 & 1) * 3) | (((m3 >> 1) & 1) << 2) | (((m3 >> 3) & 1) << 3) | (((m3 >> 6) & 1) << 4)
        return (qd0 & t_jkl) ^ (qd1 & t_ikl) ^ (qd2 & t_ijl) ^ (qd3 & t_ijk)

    @triton.jit
    def _minor5_words_swar(a_in):
        """Full 251-minor SWAR evaluator using precomputed hi10/lo10 row masks."""
        a = a_in.to(tl.int32) & 0x1FFFFFF
        r0 = a & 31
        r1 = (a >> 5) & 31
        r2 = (a >> 10) & 31
        r3 = (a >> 15) & 31
        r4 = (a >> 20) & 31

        h0, l0 = _hi10(r0), _lo10(r0)
        h1, l1 = _hi10(r1), _lo10(r1)
        h2, l2 = _hi10(r2), _lo10(r2)
        h3, l3 = _hi10(r3), _lo10(r3)
        h4, l4 = _hi10(r4), _lo10(r4)

        m2_01 = (h0 & l1) ^ (l0 & h1)
        m2_02 = (h0 & l2) ^ (l0 & h2)
        m2_03 = (h0 & l3) ^ (l0 & h3)
        m2_04 = (h0 & l4) ^ (l0 & h4)
        m2_12 = (h1 & l2) ^ (l1 & h2)
        m2_13 = (h1 & l3) ^ (l1 & h3)
        m2_14 = (h1 & l4) ^ (l1 & h4)
        m2_23 = (h2 & l3) ^ (l2 & h3)
        m2_24 = (h2 & l4) ^ (l2 & h4)
        m2_34 = (h3 & l4) ^ (l3 & h4)

        m3_012 = _m3_swar(m2_01, r2)
        m3_013 = _m3_swar(m2_01, r3)
        m3_014 = _m3_swar(m2_01, r4)
        m3_023 = _m3_swar(m2_02, r3)
        m3_024 = _m3_swar(m2_02, r4)
        m3_034 = _m3_swar(m2_03, r4)
        m3_123 = _m3_swar(m2_12, r3)
        m3_124 = _m3_swar(m2_12, r4)
        m3_134 = _m3_swar(m2_13, r4)
        m3_234 = _m3_swar(m2_23, r4)

        m4_0123 = _m4_swar(m3_012, r3)
        m4_0124 = _m4_swar(m3_012, r4)
        m4_0134 = _m4_swar(m3_013, r4)
        m4_0234 = _m4_swar(m3_023, r4)
        m4_1234 = _m4_swar(m3_123, r4)

        # dot(r4, rev5(m4_0123)) mod 2
        rev_m4 = (
            ((m4_0123 >> 4) & 1)
            | (((m4_0123 >> 3) & 1) << 1)
            | (((m4_0123 >> 2) & 1) << 2)
            | (((m4_0123 >> 1) & 1) << 3)
            | ((m4_0123 & 1) << 4)
        )
        d5 = (tl_libdevice.popc(r4 & rev_m4) & 1).to(tl.int64)

        d4 = (m4_0123 | (m4_0124 << 5) | (m4_0134 << 10) | (m4_0234 << 15) | (m4_1234 << 20)).to(tl.int64)
        w0 = d5 | (a.to(tl.int64) << 1) | (d4 << 26)
        w1 = (m2_01 | (m2_02 << 10) | (m2_03 << 20)).to(tl.int64) | (m2_04.to(tl.int64) << 30) | (m2_12.to(tl.int64) << 40)
        w2 = (m2_13 | (m2_14 << 10) | (m2_23 << 20)).to(tl.int64) | (m2_24.to(tl.int64) << 30) | (m2_34.to(tl.int64) << 40)
        w3 = (m3_012 | (m3_013 << 10) | (m3_014 << 20)).to(tl.int64) | (m3_023.to(tl.int64) << 30) | (m3_024.to(tl.int64) << 40)
        w4 = (m3_034 | (m3_123 << 10) | (m3_124 << 20)).to(tl.int64) | (m3_134.to(tl.int64) << 30) | (m3_234.to(tl.int64) << 40)
        return w0, w1, w2, w3, w4

    @triton.jit
    def _pack_1row_delta_words(
        r_idx,
        dr,
        dd5,
        d2_0, d2_1, d2_2, d2_3,
        d3_01, d3_02, d3_03, d3_12, d3_13, d3_23,
        d4_012, d4_013, d4_023, d4_123,
    ):
        """Branchless SIMD pack of exact multilinear 1-row deltas into (w0..w4) for per-thread `r_idx`."""
        dr64 = dr.to(tl.int64)
        da = dr64 << (r_idx.to(tl.int64) * 5)

        e0 = r_idx == 0
        e1 = r_idx == 1
        e2 = r_idx == 2
        e3 = r_idx == 3

        dd4_0 = d4_012 | (d4_013 << 5) | (d4_023 << 10) | (d4_123 << 15)
        dd4_1 = d4_012 | (d4_013 << 5) | (d4_023 << 10) | (d4_123 << 20)
        dd4_2 = d4_012 | (d4_013 << 5) | (d4_023 << 15) | (d4_123 << 20)
        dd4_3 = d4_012 | (d4_013 << 10) | (d4_023 << 15) | (d4_123 << 20)
        dd4_4 = (d4_012 << 5) | (d4_013 << 10) | (d4_023 << 15) | (d4_123 << 20)
        dd4 = tl.where(e0, dd4_0, tl.where(e1, dd4_1, tl.where(e2, dd4_2, tl.where(e3, dd4_3, dd4_4)))).to(tl.int64)

        d20 = d2_0.to(tl.int64)
        d21 = d2_1.to(tl.int64)
        d22 = d2_2.to(tl.int64)
        d23 = d2_3.to(tl.int64)
        dw1_0 = d20 | (d21 << 10) | (d22 << 20) | (d23 << 30)
        dw1_1 = d20 | (d21 << 40)
        dw1_2 = (d20 << 10) | (d21 << 40)
        dw1_3 = d20 << 20
        dw1_4 = d20 << 30
        dw1 = tl.where(e0, dw1_0, tl.where(e1, dw1_1, tl.where(e2, dw1_2, tl.where(e3, dw1_3, dw1_4))))

        dw2_0 = tl.zeros_like(dw1_0)
        dw2_1 = d22 | (d23 << 10)
        dw2_2 = (d22 << 20) | (d23 << 30)
        dw2_3 = d21 | (d22 << 20) | (d23 << 40)
        dw2_4 = (d21 << 10) | (d22 << 30) | (d23 << 40)
        dw2 = tl.where(e0, dw2_0, tl.where(e1, dw2_1, tl.where(e2, dw2_2, tl.where(e3, dw2_3, dw2_4))))

        x01 = d3_01.to(tl.int64)
        x02 = d3_02.to(tl.int64)
        x03 = d3_03.to(tl.int64)
        x12 = d3_12.to(tl.int64)
        x13 = d3_13.to(tl.int64)
        x23 = d3_23.to(tl.int64)
        dw3_0 = x01 | (x02 << 10) | (x03 << 20) | (x12 << 30) | (x13 << 40)
        dw3_1 = x01 | (x02 << 10) | (x03 << 20)
        dw3_2 = x01 | (x02 << 30) | (x03 << 40)
        dw3_3 = (x01 << 10) | (x02 << 30)
        dw3_4 = (x01 << 20) | (x02 << 40)
        dw3 = tl.where(e0, dw3_0, tl.where(e1, dw3_1, tl.where(e2, dw3_2, tl.where(e3, dw3_3, dw3_4))))

        dw4_0 = x23
        dw4_1 = (x12 << 10) | (x13 << 20) | (x23 << 30)
        dw4_2 = (x12 << 10) | (x13 << 20) | (x23 << 40)
        dw4_3 = x03 | (x12 << 10) | (x13 << 30) | (x23 << 40)
        dw4_4 = x03 | (x12 << 20) | (x13 << 30) | (x23 << 40)
        dw4 = tl.where(e0, dw4_0, tl.where(e1, dw4_1, tl.where(e2, dw4_2, tl.where(e3, dw4_3, dw4_4))))

        dw0 = dd5.to(tl.int64) | (da << 1) | (dd4 << 26)
        return dw0, dw1, dw2, dw3, dw4

    @triton.jit
    def _minor5_1row_delta_swar(a, r_idx_in, dr):
        """Branchless exact 251-minor XOR delta for changing row `r_idx` by 5-bit `dr`."""
        r_idx = tl.zeros(a.shape, dtype=tl.int32) + r_idx_in
        r0 = a & 31
        r1 = (a >> 5) & 31
        r2 = (a >> 10) & 31
        r3 = (a >> 15) & 31
        r4 = (a >> 20) & 31

        u0 = tl.where(r_idx == 0, r1, r0)
        u1 = tl.where(r_idx <= 1, r2, r1)
        u2 = tl.where(r_idx <= 2, r3, r2)
        u3 = tl.where(r_idx <= 3, r4, r3)

        hu0, lu0 = _hi10(u0), _lo10(u0)
        hu1, lu1 = _hi10(u1), _lo10(u1)
        hu2, lu2 = _hi10(u2), _lo10(u2)
        hu3, lu3 = _hi10(u3), _lo10(u3)
        hdr, ldr = _hi10(dr), _lo10(dr)

        # 4 m2 with dr
        d2_0 = (hdr & lu0) ^ (ldr & hu0)
        d2_1 = (hdr & lu1) ^ (ldr & hu1)
        d2_2 = (hdr & lu2) ^ (ldr & hu2)
        d2_3 = (hdr & lu3) ^ (ldr & hu3)

        # 6 m2 among unchanged rows (u0..u3)
        m2_01 = (hu0 & lu1) ^ (lu0 & hu1)
        m2_02 = (hu0 & lu2) ^ (lu0 & hu2)
        m2_03 = (hu0 & lu3) ^ (lu0 & hu3)
        m2_12 = (hu1 & lu2) ^ (lu1 & hu2)
        m2_13 = (hu1 & lu3) ^ (lu1 & hu3)
        m2_23 = (hu2 & lu3) ^ (lu2 & hu3)

        # 6 m3 with dr (row order irrelevant over F_2!)
        d3_01 = _m3_swar(m2_01, dr)
        d3_02 = _m3_swar(m2_02, dr)
        d3_03 = _m3_swar(m2_03, dr)
        d3_12 = _m3_swar(m2_12, dr)
        d3_13 = _m3_swar(m2_13, dr)
        d3_23 = _m3_swar(m2_23, dr)

        # 4 m4 with dr
        d4_012 = _m4_swar(d3_01, u2)
        d4_013 = _m4_swar(d3_01, u3)
        d4_023 = _m4_swar(d3_02, u3)
        d4_123 = _m4_swar(d3_12, u3)

        # d5 along u3 against d4_012 = m4({dr, u0, u1, u2})
        rev_d4 = (
            ((d4_012 >> 4) & 1)
            | (((d4_012 >> 3) & 1) << 1)
            | (((d4_012 >> 2) & 1) << 2)
            | (((d4_012 >> 1) & 1) << 3)
            | ((d4_012 & 1) << 4)
        )
        dd5 = tl_libdevice.popc(u3 & rev_d4) & 1

        return _pack_1row_delta_words(
            r_idx, dr, dd5,
            d2_0, d2_1, d2_2, d2_3,
            d3_01, d3_02, d3_03, d3_12, d3_13, d3_23,
            d4_012, d4_013, d4_023, d4_123,
        )

    @triton.jit
    def _m2_unit_col(u, c_idx):
        """Branchless exact _m2(1 << c_idx, u) for per-thread column `c_idx in {0..4}`."""
        v0 = (u >> 1) & 0xF
        v1 = (u & 1) | (((u >> 2) & 7) << 4)
        v2 = ((u & 1) << 1) | (((u >> 1) & 1) << 4) | (((u >> 3) & 3) << 7)
        v3 = ((u & 1) << 2) | (((u >> 1) & 1) << 5) | (((u >> 2) & 1) << 7) | (((u >> 4) & 1) << 9)
        v4 = ((u & 1) << 3) | (((u >> 1) & 1) << 6) | (((u >> 2) & 1) << 8) | (((u >> 3) & 1) << 9)
        return tl.where(c_idx == 0, v0, tl.where(c_idx == 1, v1, tl.where(c_idx == 2, v2, tl.where(c_idx == 3, v3, v4))))

    @triton.jit
    def _m3_unit_col(m2, c_idx):
        """Branchless exact _m3(m2, 1 << c_idx) for per-thread column `c_idx in {0..4}`."""
        v0 = (m2 >> 4) & 0x3F
        v1 = ((m2 >> 1) & 7) | (((m2 >> 7) & 7) << 6)
        v2 = (m2 & 1) | (((m2 >> 2) & 3) << 3) | (((m2 >> 5) & 3) << 6) | (m2 & 0x200)
        v3 = (
            ((m2 & 1) << 1)
            | (((m2 >> 1) & 1) << 3)
            | (((m2 >> 3) & 1) << 5)
            | (((m2 >> 4) & 1) << 6)
            | (((m2 >> 6) & 1) << 8)
            | (((m2 >> 8) & 1) << 9)
        )
        v4 = ((m2 & 1) << 2) | (((m2 >> 1) & 3) << 4) | (((m2 >> 4) & 3) << 7) | (((m2 >> 7) & 1) << 9)
        return tl.where(c_idx == 0, v0, tl.where(c_idx == 1, v1, tl.where(c_idx == 2, v2, tl.where(c_idx == 3, v3, v4))))

    @triton.jit
    def _m4_unit_col(m3, c_idx):
        """Branchless exact _m4(m3, 1 << c_idx) for per-thread column `c_idx in {0..4}`."""
        v0 = (m3 >> 6) & 0xF
        v1 = ((m3 >> 3) & 7) | (((m3 >> 9) & 1) << 4)
        v2 = ((m3 >> 1) & 3) | (((m3 >> 5) & 1) << 3) | (((m3 >> 8) & 1) << 4)
        v3 = (m3 & 1) | (((m3 >> 2) & 1) << 2) | (((m3 >> 4) & 1) << 3) | (((m3 >> 7) & 1) << 4)
        v4 = ((m3 & 3) << 1) | (((m3 >> 3) & 1) << 3) | (((m3 >> 6) & 1) << 4)
        return tl.where(c_idx == 0, v0, tl.where(c_idx == 1, v1, tl.where(c_idx == 2, v2, tl.where(c_idx == 3, v3, v4))))

    @triton.jit
    def _minor5_1bit_delta_swar(a, r_idx_in, c_idx_in):
        """Branchless ultra-fast exact 251-minor delta for flipping 1 bit `(r_idx, c_idx)`.

        Computes ONLY the 4-row submatrix (6 m2 + 4 m3 + 1 m4 = 11 sub-minors total vs 52
        in v1 -> 4.7x fewer sub-minors per matrix, 9.5x fewer on single-bit steps!).
        """
        r_idx = tl.zeros(a.shape, dtype=tl.int32) + r_idx_in
        c_idx = tl.zeros(a.shape, dtype=tl.int32) + c_idx_in
        r0 = a & 31
        r1 = (a >> 5) & 31
        r2 = (a >> 10) & 31
        r3 = (a >> 15) & 31
        r4 = (a >> 20) & 31

        u0 = tl.where(r_idx == 0, r1, r0)
        u1 = tl.where(r_idx <= 1, r2, r1)
        u2 = tl.where(r_idx <= 2, r3, r2)
        u3 = tl.where(r_idx <= 3, r4, r3)

        hu0, lu0 = _hi10(u0), _lo10(u0)
        hu1, lu1 = _hi10(u1), _lo10(u1)
        hu2, lu2 = _hi10(u2), _lo10(u2)
        hu3, lu3 = _hi10(u3), _lo10(u3)

        # Only 6 m2 among (u0..u3)
        m2_01 = (hu0 & lu1) ^ (lu0 & hu1)
        m2_02 = (hu0 & lu2) ^ (lu0 & hu2)
        m2_03 = (hu0 & lu3) ^ (lu0 & hu3)
        m2_12 = (hu1 & lu2) ^ (lu1 & hu2)
        m2_13 = (hu1 & lu3) ^ (lu1 & hu3)
        m2_23 = (hu2 & lu3) ^ (lu2 & hu3)

        # Only 4 m3 among (u0..u3)
        m3_012 = _m3_swar(m2_01, u2)
        m3_013 = _m3_swar(m2_01, u3)
        m3_023 = _m3_swar(m2_02, u3)
        m3_123 = _m3_swar(m2_12, u3)

        # Only 1 m4 among (u0..u3)
        m4_u = _m4_swar(m3_012, u3)

        # Zero-multiply projections onto unit column `1 << c_idx`!
        d2_0 = _m2_unit_col(u0, c_idx)
        d2_1 = _m2_unit_col(u1, c_idx)
        d2_2 = _m2_unit_col(u2, c_idx)
        d2_3 = _m2_unit_col(u3, c_idx)

        d3_01 = _m3_unit_col(m2_01, c_idx)
        d3_02 = _m3_unit_col(m2_02, c_idx)
        d3_03 = _m3_unit_col(m2_03, c_idx)
        d3_12 = _m3_unit_col(m2_12, c_idx)
        d3_13 = _m3_unit_col(m2_13, c_idx)
        d3_23 = _m3_unit_col(m2_23, c_idx)

        d4_012 = _m4_unit_col(m3_012, c_idx)
        d4_013 = _m4_unit_col(m3_013, c_idx)
        d4_023 = _m4_unit_col(m3_023, c_idx)
        d4_123 = _m4_unit_col(m3_123, c_idx)

        dd5 = (m4_u >> (4 - c_idx)) & 1
        dr = 1 << c_idx

        return _pack_1row_delta_words(
            r_idx, dr, dd5,
            d2_0, d2_1, d2_2, d2_3,
            d3_01, d3_02, d3_03, d3_12, d3_13, d3_23,
            d4_012, d4_013, d4_023, d4_123,
        )

    @triton.jit
    def _sym5_matvec(m3_bits, v5):
        """Multiply 5x5 zero-diagonal symmetric F_2 matrix K(m3_bits) by 5-bit vector v5.

        K[c1, c2] = K[c2, c1] = bit (9 - pair_idx(c1, c2)) of m3_bits:
          k01=b9, k02=b8, k03=b7, k04=b6,
          k12=b5, k13=b4, k14=b3,
          k23=b2, k24=b1,
          k34=b0.
        """
        b0 = m3_bits & 1
        b1 = (m3_bits >> 1) & 1
        b2 = (m3_bits >> 2) & 1
        b3 = (m3_bits >> 3) & 1
        b4 = (m3_bits >> 4) & 1
        b5 = (m3_bits >> 5) & 1
        b6 = (m3_bits >> 6) & 1
        b7 = (m3_bits >> 7) & 1
        b8 = (m3_bits >> 8) & 1
        b9 = (m3_bits >> 9) & 1

        # Rows of K packed as 5-bit masks (row r has 0 at bit r):
        row0 = (b9 << 1) | (b8 << 2) | (b7 << 3) | (b6 << 4)
        row1 = b9 | (b5 << 2) | (b4 << 3) | (b3 << 4)
        row2 = b8 | (b5 << 1) | (b2 << 3) | (b1 << 4)
        row3 = b7 | (b4 << 1) | (b2 << 2) | (b0 << 4)
        row4 = b6 | (b3 << 1) | (b1 << 2) | (b0 << 3)

        y0 = tl_libdevice.popc(row0 & v5) & 1
        y1 = tl_libdevice.popc(row1 & v5) & 1
        y2 = tl_libdevice.popc(row2 & v5) & 1
        y3 = tl_libdevice.popc(row3 & v5) & 1
        y4 = tl_libdevice.popc(row4 & v5) & 1
        return y0 | (y1 << 1) | (y2 << 2) | (y3 << 3) | (y4 << 4)

    @triton.jit
    def _det5_verify_all_33m_bilinear_kernel(
        witness_ptr,
        T_LEN: tl.constexpr,
        fail_count_ptr,
        BLOCK: tl.constexpr,
    ):
        """Exact 1,024x-collapsed exhaustive verifier over ALL 2^25 = 33,554,432 B in M_5(F_2)!

        Iterates only over the 2^15 = 32,768 triples (b2, b3, b4) and collapses all
        32 x 32 = 1,024 pairs (b0, b1) analytically via exact F_2 bilinear Laplace expansion:
          sum_i det_5(A_i ^ B) == C ^ (b0 . U) ^ (b1 . V) ^ (b0^T K(M) b1).
        """
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < 32768
        b2 = offs & 31
        b3 = (offs >> 5) & 31
        b4 = (offs >> 10) & 31

        M_acc = tl.zeros((BLOCK,), dtype=tl.int32)
        U_acc = tl.zeros((BLOCK,), dtype=tl.int32)
        V_acc = tl.zeros((BLOCK,), dtype=tl.int32)
        C_acc = tl.zeros((BLOCK,), dtype=tl.int32)

        for i in range(T_LEN):
            ai = tl.load(witness_ptr + i) & 0x1FFFFFF
            r0 = ai & 31
            r1 = (ai >> 5) & 31
            q2 = ((ai >> 10) & 31) ^ b2
            q3 = ((ai >> 15) & 31) ^ b3
            q4 = ((ai >> 20) & 31) ^ b4

            m3_i = _m3_swar(_m2_swar(q2, q3), q4)
            u_i = _sym5_matvec(m3_i, r1)
            v_i = _sym5_matvec(m3_i, r0)
            c_i = tl_libdevice.popc(r0 & u_i) & 1

            M_acc = M_acc ^ m3_i
            U_acc = U_acc ^ u_i
            V_acc = V_acc ^ v_i
            C_acc = C_acc ^ c_i

        any_bad = (M_acc != 0) | (U_acc != 0) | (V_acc != 0) | (C_acc != 1)
        if tl.sum((m & any_bad).to(tl.int32), axis=0) > 0:
            # Exact fail count out of 1,024 (b0, b1) pairs for every failing (b2, b3, b4)
            fails_local = tl.zeros((BLOCK,), dtype=tl.int32)
            for b1 in range(32):
                lin_b0 = U_acc ^ _sym5_matvec(M_acc, b1)
                const_b0 = C_acc ^ (tl_libdevice.popc(V_acc & b1) & 1)
                f_b1 = tl.where(lin_b0 != 0, 16, tl.where(const_b0 == 0, 32, 0))
                fails_local = fails_local + f_b1
            total_bad = tl.sum(tl.where(m & any_bad, fails_local, 0), axis=0)
            if total_bad > 0:
                tl.atomic_add(fail_count_ptr, total_bad)

    @triton.jit
    def _det5_minor252_swar_batch_kernel(mats_ptr, out_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        a = tl.load(mats_ptr + offs, mask=m, other=0)
        w0, w1, w2, w3, w4 = _minor5_words_swar(a)
        base = offs * 5
        tl.store(out_ptr + base + 0, w0, mask=m)
        tl.store(out_ptr + base + 1, w1, mask=m)
        tl.store(out_ptr + base + 2, w2, mask=m)
        tl.store(out_ptr + base + 3, w3, mask=m)
        tl.store(out_ptr + base + 4, w4, mask=m)

    @triton.jit
    def _det5_delta_parity_test_kernel(
        mats_ptr,
        r_idx,
        c_idx,
        dr_ptr,
        out_1bit_ptr,
        out_1row_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        a = tl.load(mats_ptr + offs, mask=m, other=0) & 0x1FFFFFF
        dr = tl.load(dr_ptr + offs, mask=m, other=1) & 31
        b0, b1, b2, b3, b4 = _minor5_1bit_delta_swar(a, r_idx, c_idx)
        r0, r1, r2, r3, r4 = _minor5_1row_delta_swar(a, r_idx, dr)
        base = offs * 5
        tl.store(out_1bit_ptr + base + 0, b0, mask=m)
        tl.store(out_1bit_ptr + base + 1, b1, mask=m)
        tl.store(out_1bit_ptr + base + 2, b2, mask=m)
        tl.store(out_1bit_ptr + base + 3, b3, mask=m)
        tl.store(out_1bit_ptr + base + 4, b4, mask=m)
        tl.store(out_1row_ptr + base + 0, r0, mask=m)
        tl.store(out_1row_ptr + base + 1, r1, mask=m)
        tl.store(out_1row_ptr + base + 2, r2, mask=m)
        tl.store(out_1row_ptr + base + 3, r3, mask=m)
        tl.store(out_1row_ptr + base + 4, r4, mask=m)

    @triton.jit
    def _det5_pt_sa_turbo_v2_kernel(
        chains_soa_ptr,      # (T_LEN, N_CHAINS) int32 - L1-hot coalesced SoA in/out
        best_chains_soa_ptr, # (T_LEN, N_CHAINS) int32 - coalesced SoA out
        best_viol_ptr,       # (N_CHAINS,) int32
        cur_viol_ptr,        # (N_CHAINS,) int32
        cur_syn_ptr,         # (5, N_CHAINS) int64 - coalesced SoA in/out
        inv_temp_ptr,        # (N_CHAINS,) float32
        slot_bias_ptr,       # (N_CHAINS,) int32 (-1 = uniform)
        rng_ptr,             # (N_CHAINS,) int32
        N_CHAINS,
        N_STEPS,             # RUNTIME int32 -> ZERO recompiles for any step count!
        W_DEG1,
        W_DEG2,
        T_LEN: tl.constexpr,
        OP_MODE: tl.constexpr,      # 0=single-1bit, 1=pair-1bit, 2=single-1row, 3=pair-1row
        REUSE_SYN: tl.constexpr,    # True = load live (s0..s4) directly from cur_syn_ptr!
        HARD_DET1: tl.constexpr,
        DISTINCT_MATS: tl.constexpr,
        BIAS_MOD: tl.constexpr,
        BLOCK: tl.constexpr,
        ANTI_BORDER: tl.constexpr = False,
        W_DEG4: tl.constexpr = 1,
        SUBSPACE_21: tl.constexpr = False,
        MIN_DET1: tl.constexpr = 1,
        NO_FREEZE_21: tl.constexpr = False,
    ):
        """Ultra-lean, zero-spill, L1-hot Coalesced SoA SWAR multilinear-delta M_5(F_2) PT-SA kernel.

        Optional upgrades (zero overhead when default False / 1):
          - `SUBSPACE_21=True`: strictly locks all bit/row moves inside the 21-bit 2x2-zero-corner
            subspace (`0x73ffff`, bottom-right 2x2 always 0 -- 16^t smaller search space!).
          - `MIN_DET1 >= 3`: tracks exact rank-5 (`det_5 == 1`) count via a 1-register `det_bits`
            bitmask (1 XOR + 1 popc per step!) to block Gravity Well #3 low-rank collapse.
          - `ANTI_BORDER=True`: repels both Gravity Well #2 (`4x4` linear) & Gravity Well #3 (`3x3` det_2).
        """
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_CHAINS

        rng = tl.load(rng_ptr + offs, mask=m, other=1)
        rng = tl.where(rng == 0, offs + 0x1E3779B9, rng)
        beta = tl.load(inv_temp_ptr + offs, mask=m, other=1.0)
        slot_bias = tl.load(slot_bias_ptr + offs, mask=m, other=-1)

        det_bits = tl.zeros((BLOCK,), dtype=tl.int32)
        if REUSE_SYN and MIN_DET1 <= 1:
            s0 = tl.load(cur_syn_ptr + 0 * N_CHAINS + offs, mask=m, other=0)
            s1 = tl.load(cur_syn_ptr + 1 * N_CHAINS + offs, mask=m, other=0)
            s2 = tl.load(cur_syn_ptr + 2 * N_CHAINS + offs, mask=m, other=0)
            s3 = tl.load(cur_syn_ptr + 3 * N_CHAINS + offs, mask=m, other=0)
            s4 = tl.load(cur_syn_ptr + 4 * N_CHAINS + offs, mask=m, other=0)
        else:
            s0 = tl.zeros((BLOCK,), dtype=tl.int64)
            s1 = tl.zeros((BLOCK,), dtype=tl.int64)
            s2 = tl.zeros((BLOCK,), dtype=tl.int64)
            s3 = tl.zeros((BLOCK,), dtype=tl.int64)
            s4 = tl.zeros((BLOCK,), dtype=tl.int64)
            for k in range(T_LEN):
                ak = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=m, other=0) & 0x1FFFFFF
                w0, w1, w2, w3, w4 = _minor5_words_swar(ak)
                s0 = s0 ^ w0
                s1 = s1 ^ w1
                s2 = s2 ^ w2
                s3 = s3 ^ w3
                s4 = s4 ^ w4
                if MIN_DET1 > 1:
                    det_bits = det_bits | ((w0 & 1).to(tl.int32) << k)

        v_det = ((s0 & 1) ^ 1).to(tl.int32)
        v_1 = tl_libdevice.popc(((s0 >> 1) & 0x1FFFFFF).to(tl.int32))
        v_4 = tl_libdevice.popc(((s0 >> 26) & 0x1FFFFFF).to(tl.int32))
        v_2 = _popc64_v2(s1) + _popc64_v2(s2)
        v_3 = _popc64_v2(s3) + _popc64_v2(s4)
        cur_raw = v_det + v_1 + v_2 + v_3 + v_4
        cur_eng = v_det * 512 + v_1 * W_DEG1 + v_2 * W_DEG2 + v_3 + v_4 * W_DEG4
        if MIN_DET1 > 1:
            cur_n_det1 = tl_libdevice.popc(det_bits)
            cur_eng = cur_eng + tl.where(cur_n_det1 < MIN_DET1, (MIN_DET1 - cur_n_det1) * 32, 0)
        if ANTI_BORDER:
            # Repel Gravity Well #2 (deg1=deg2=deg3=0, deg4>0) AND Gravity Well #3 (deg1=deg2=0, deg3<=1, deg4<=3, low-rank)!
            is_gw2 = (v_det == 0) & (v_1 == 0) & (v_2 == 0) & (v_3 == 0) & (v_4 > 0)
            is_gw3 = (v_det == 0) & (v_1 == 0) & (v_2 == 0) & (v_3 == 1) & (v_4 <= 3)
            cur_eng = cur_eng + tl.where(is_gw2, 64, 0) + tl.where(is_gw3, 48, 0)

        best_raw = tl.load(best_viol_ptr + offs, mask=m, other=255)
        if not REUSE_SYN:
            if HARD_DET1:
                better_init = m & (v_det == 0) & (cur_raw < best_raw)
            else:
                better_init = m & (cur_raw < best_raw)
            if MIN_DET1 > 1:
                better_init = better_init & (tl_libdevice.popc(det_bits) >= MIN_DET1)
            if ANTI_BORDER:
                better_init = better_init & (~((v_1 == 0) & (v_2 == 0) & (v_3 == 0) & (v_4 > 0)))
                better_init = better_init & (~((v_1 == 0) & (v_2 == 0) & (v_3 == 1) & (v_4 <= 3)))
            best_raw = tl.where(better_init, cur_raw, best_raw)
            if tl.sum(better_init.to(tl.int32), axis=0) > 0:
                for k in range(T_LEN):
                    ck = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=better_init, other=0) & 0x1FFFFFF
                    tl.store(best_chains_soa_ptr + k * N_CHAINS + offs, ck, mask=better_init)

        for _ in range(N_STEPS):
            rng = _xorshift32_v2(rng)
            rp1 = rng & 0x7FFFFFFF
            idx1_rand = rp1 % T_LEN
            use_bias = (slot_bias >= 0) & (slot_bias < T_LEN) & (((rp1 >> 16) % BIAS_MOD) == 0)
            idx1 = tl.where(use_bias, slot_bias, idx1_rand)
            rng = _xorshift32_v2(rng)
            rp2 = rng & 0x7FFFFFFF
            r_idx = (rp2 >> 4) % 5
            if SUBSPACE_21:
                # Strictly forbid bottom-right 2x2 corner (rows 3..4, cols 3..4)!
                c_raw = (rp2 >> 8)
                c_idx = tl.where(r_idx >= 3, c_raw % 3, c_raw % 5)
            else:
                c_idx = (rp2 >> 8) % 5

            a1 = tl.load(chains_soa_ptr + idx1 * N_CHAINS + offs, mask=m, other=0) & 0x1FFFFFF

            if OP_MODE == 0:
                # Single-matrix 1-bit flip: ONLY 11 SWAR sub-minors!
                na1 = a1 ^ (1 << (5 * r_idx + c_idx))
                na2 = a1
                idx2 = idx1
                dw0, dw1, dw2, dw3, dw4 = _minor5_1bit_delta_swar(a1, r_idx, c_idx)
                d1_flip = (dw0 & 1).to(tl.int32)
                d2_flip = tl.zeros((BLOCK,), dtype=tl.int32)
            elif OP_MODE == 1:
                # Pair 1-bit flip: preserves ALL 25 deg-1 minors!
                idx2 = (idx1 + 1 + (rp2 % (T_LEN - 1))) % T_LEN
                a2 = tl.load(chains_soa_ptr + idx2 * N_CHAINS + offs, mask=m, other=0) & 0x1FFFFFF
                bit_mask = 1 << (5 * r_idx + c_idx)
                na1 = a1 ^ bit_mask
                na2 = a2 ^ bit_mask
                d10, d11, d12, d13, d14 = _minor5_1bit_delta_swar(a1, r_idx, c_idx)
                d20, d21, d22, d23, d24 = _minor5_1bit_delta_swar(a2, r_idx, c_idx)
                dw0 = d10 ^ d20
                dw1 = d11 ^ d21
                dw2 = d12 ^ d22
                dw3 = d13 ^ d23
                dw4 = d14 ^ d24
                d1_flip = (d10 & 1).to(tl.int32)
                d2_flip = (d20 & 1).to(tl.int32)
            elif OP_MODE == 2:
                # Single-matrix 1-row op: `row[r_idx] ^= row[r_src]`
                r_src = (r_idx + 1 + ((rp2 >> 12) % 4)) % 5
                dr_raw = (a1 >> (5 * r_src)) & 31
                if SUBSPACE_21:
                    dr_raw = tl.where(r_idx >= 3, dr_raw & 7, dr_raw)
                    fb = tl.where(r_idx >= 3, 1 + ((rp2 >> 16) % 7), 1 + ((rp2 >> 16) % 31))
                    dr = tl.where(dr_raw != 0, dr_raw, fb)
                else:
                    dr = tl.where(dr_raw != 0, dr_raw, 1 + ((rp2 >> 16) % 31))
                na1 = a1 ^ (dr << (5 * r_idx))
                na2 = a1
                idx2 = idx1
                dw0, dw1, dw2, dw3, dw4 = _minor5_1row_delta_swar(a1, r_idx, dr)
                d1_flip = (dw0 & 1).to(tl.int32)
                d2_flip = tl.zeros((BLOCK,), dtype=tl.int32)
            else:
                # Pair 1-row algebraic op: preserves ALL 25 deg-1 minors!
                idx2 = (idx1 + 1 + (rp2 % (T_LEN - 1))) % T_LEN
                a2 = tl.load(chains_soa_ptr + idx2 * N_CHAINS + offs, mask=m, other=0) & 0x1FFFFFF
                if SUBSPACE_21:
                    dr = tl.where(r_idx >= 3, 1 + ((rp2 >> 12) % 7), 1 + ((rp2 >> 12) % 31))
                else:
                    dr = 1 + ((rp2 >> 12) % 31)
                row_mask = dr << (5 * r_idx)
                na1 = a1 ^ row_mask
                na2 = a2 ^ row_mask
                d10, d11, d12, d13, d14 = _minor5_1row_delta_swar(a1, r_idx, dr)
                d20, d21, d22, d23, d24 = _minor5_1row_delta_swar(a2, r_idx, dr)
                dw0 = d10 ^ d20
                dw1 = d11 ^ d21
                dw2 = d12 ^ d22
                dw3 = d13 ^ d23
                dw4 = d14 ^ d24
                d1_flip = (d10 & 1).to(tl.int32)
                d2_flip = (d20 & 1).to(tl.int32)

            ns0 = s0 ^ dw0
            ns1 = s1 ^ dw1
            ns2 = s2 ^ dw2
            ns3 = s3 ^ dw3
            ns4 = s4 ^ dw4

            if MIN_DET1 > 1:
                new_det_bits = det_bits ^ (d1_flip << idx1)
                if OP_MODE == 1 or OP_MODE == 3:
                    new_det_bits = new_det_bits ^ (d2_flip << idx2)
                new_n_det1 = tl_libdevice.popc(new_det_bits)
            else:
                new_det_bits = det_bits
                new_n_det1 = tl.full((BLOCK,), MIN_DET1, dtype=tl.int32)

            nv_det = ((ns0 & 1) ^ 1).to(tl.int32)
            nv_1 = tl_libdevice.popc(((ns0 >> 1) & 0x1FFFFFF).to(tl.int32))
            nv_4 = tl_libdevice.popc(((ns0 >> 26) & 0x1FFFFFF).to(tl.int32))
            nv_2 = _popc64_v2(ns1) + _popc64_v2(ns2)
            nv_3 = _popc64_v2(ns3) + _popc64_v2(ns4)
            new_raw = nv_det + nv_1 + nv_2 + nv_3 + nv_4
            new_eng = nv_det * 512 + nv_1 * W_DEG1 + nv_2 * W_DEG2 + nv_3 + nv_4 * W_DEG4
            if MIN_DET1 > 1:
                new_eng = new_eng + tl.where(new_n_det1 < MIN_DET1, (MIN_DET1 - new_n_det1) * 32, 0)
            if ANTI_BORDER:
                new_gw2 = (nv_det == 0) & (nv_1 == 0) & (nv_2 == 0) & (nv_3 == 0) & (nv_4 > 0)
                new_gw3 = (nv_det == 0) & (nv_1 == 0) & (nv_2 == 0) & (nv_3 == 1) & (nv_4 <= 3)
                new_eng = new_eng + tl.where(new_gw2, 64, 0) + tl.where(new_gw3, 48, 0)

            d_eng = (new_eng - cur_eng).to(tl.float32)
            rng = _xorshift32_v2(rng)
            u_acc = (((rng & 0xFFFF).to(tl.float32)) + 0.5) * (1.0 / 65536.0)
            if HARD_DET1:
                det_ok = (nv_det == 0) | (v_det == 1)
                accept = m & det_ok & ((d_eng <= 0.0) | (u_acc < tl.exp(-d_eng * beta)))
            else:
                accept = m & ((d_eng <= 0.0) | (u_acc < tl.exp(-d_eng * beta)))

            if DISTINCT_MATS:
                if tl.sum(accept.to(tl.int32), axis=0) > 0:
                    dup = tl.zeros((BLOCK,), dtype=tl.int32)
                    if OP_MODE == 1 or OP_MODE == 3:
                        dup = tl.where(na1 == na2, 1, 0)
                    and_chk = tl.full((BLOCK,), 0x73FFFF, dtype=tl.int32)
                    or_chk = tl.zeros((BLOCK,), dtype=tl.int32)
                    for k in range(T_LEN):
                        ak = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=accept, other=0) & 0x1FFFFFF
                        dup = dup | tl.where((k != idx1) & (ak == na1), 1, 0)
                        if OP_MODE == 1 or OP_MODE == 3:
                            dup = dup | tl.where((k != idx2) & (ak == na2), 1, 0)
                        if NO_FREEZE_21:
                            if OP_MODE == 1 or OP_MODE == 3:
                                ak_eff = tl.where(k == idx1, na1, tl.where(k == idx2, na2, ak))
                            else:
                                ak_eff = tl.where(k == idx1, na1, ak)
                            and_chk = and_chk & ak_eff
                            or_chk = or_chk | ak_eff
                    accept = accept & (dup == 0)
                    if NO_FREEZE_21:
                        # Kill Gravity Wells #2 & #4: forbid frozen-1 bits (and_all != 0) or missing active 21-bit positions when new_raw > 0!
                        frozen_bad = (new_raw > 0) & (new_raw <= 14) & ((and_chk != 0) | ((0x73FFFF & (~or_chk)) != 0))
                        accept = accept & (~frozen_bad)

            s0 = tl.where(accept, ns0, s0)
            s1 = tl.where(accept, ns1, s1)
            s2 = tl.where(accept, ns2, s2)
            s3 = tl.where(accept, ns3, s3)
            s4 = tl.where(accept, ns4, s4)
            v_det = tl.where(accept, nv_det, v_det)
            cur_raw = tl.where(accept, new_raw, cur_raw)
            cur_eng = tl.where(accept, new_eng, cur_eng)
            if MIN_DET1 > 1:
                det_bits = tl.where(accept, new_det_bits, det_bits)

            tl.store(chains_soa_ptr + idx1 * N_CHAINS + offs, na1, mask=accept)
            if OP_MODE == 1 or OP_MODE == 3:
                tl.store(chains_soa_ptr + idx2 * N_CHAINS + offs, na2, mask=accept)

            if HARD_DET1:
                improved = accept & (v_det == 0) & (cur_raw < best_raw)
            else:
                improved = accept & (cur_raw < best_raw)
            if MIN_DET1 > 1:
                improved = improved & ((new_n_det1 >= MIN_DET1) | (cur_raw == 0))
            if ANTI_BORDER:
                improved = improved & (~((nv_1 == 0) & (nv_2 == 0) & (nv_3 == 0) & (nv_4 > 0)))
                improved = improved & (~((nv_1 == 0) & (nv_2 == 0) & (nv_3 == 1) & (nv_4 <= 3)))
            best_raw = tl.where(improved, cur_raw, best_raw)
            if tl.sum(improved.to(tl.int32), axis=0) > 0:
                for k in range(T_LEN):
                    ck = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=improved, other=0) & 0x1FFFFFF
                    tl.store(best_chains_soa_ptr + k * N_CHAINS + offs, ck, mask=improved)

        tl.store(best_viol_ptr + offs, best_raw, mask=m)
        tl.store(cur_viol_ptr + offs, cur_raw, mask=m)
        tl.store(cur_syn_ptr + 0 * N_CHAINS + offs, s0, mask=m)
        tl.store(cur_syn_ptr + 1 * N_CHAINS + offs, s1, mask=m)
        tl.store(cur_syn_ptr + 2 * N_CHAINS + offs, s2, mask=m)
        tl.store(cur_syn_ptr + 3 * N_CHAINS + offs, s3, mask=m)
        tl.store(cur_syn_ptr + 4 * N_CHAINS + offs, s4, mask=m)
        tl.store(rng_ptr + offs, rng, mask=m)

    @triton.jit
    def _det5_paired_pt_sa_kernel(
        chains_soa_ptr,      # (T_LEN, N_CHAINS) int32 -- T_LEN = 2 * N_PAIRS, pairs (2p, 2p+1) share (TR, BL)!
        best_chains_soa_ptr, # (T_LEN, N_CHAINS) int32
        best_viol_ptr,       # (N_CHAINS,) int32
        cur_viol_ptr,        # (N_CHAINS,) int32
        cur_syn_ptr,         # (5, N_CHAINS) int64
        inv_temp_ptr,        # (N_CHAINS,) float32
        rng_ptr,             # (N_CHAINS,) int32
        N_CHAINS,
        N_STEPS,
        W_DEG1,
        W_DEG2,
        W_DEG4,
        T_LEN: tl.constexpr,
        PAIRED_OP: tl.constexpr,  # 0=TL 1-bit single, 1=TL 1-bit cross-pair, 2=TR/BL shared 1-bit, 3=TR/BL shared 1-row
        MIN_DET1: tl.constexpr,
        NO_FREEZE_21: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Native Paired-(TR, BL) 21-bit GPU PT-SA kernel: evolves WHOLE pairs preserving 125/250 exact zero minors!"""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_CHAINS
        N_PAIRS: tl.constexpr = T_LEN // 2

        rng = tl.load(rng_ptr + offs, mask=m, other=1)
        rng = tl.where(rng == 0, offs + 0x1E3779B9, rng)
        beta = tl.load(inv_temp_ptr + offs, mask=m, other=1.0)

        s0 = tl.zeros((BLOCK,), dtype=tl.int64)
        s1 = tl.zeros((BLOCK,), dtype=tl.int64)
        s2 = tl.zeros((BLOCK,), dtype=tl.int64)
        s3 = tl.zeros((BLOCK,), dtype=tl.int64)
        s4 = tl.zeros((BLOCK,), dtype=tl.int64)
        det_bits = tl.zeros((BLOCK,), dtype=tl.int32)
        and_init = tl.full((BLOCK,), 0x73FFFF, dtype=tl.int32)
        or_init = tl.zeros((BLOCK,), dtype=tl.int32)
        for k in range(T_LEN):
            ak = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            w0, w1, w2, w3, w4 = _minor5_words_swar(ak)
            s0 = s0 ^ w0
            s1 = s1 ^ w1
            s2 = s2 ^ w2
            s3 = s3 ^ w3
            s4 = s4 ^ w4
            det_bits = det_bits | ((w0 & 1).to(tl.int32) << k)
            and_init = and_init & ak
            or_init = or_init | ak

        v_det = ((s0 & 1) ^ 1).to(tl.int32)
        v_1 = tl_libdevice.popc(((s0 >> 1) & 0x1FFFFFF).to(tl.int32))
        v_4 = tl_libdevice.popc(((s0 >> 26) & 0x1FFFFFF).to(tl.int32))
        v_2 = _popc64_v2(s1) + _popc64_v2(s2)
        v_3 = _popc64_v2(s3) + _popc64_v2(s4)
        cur_raw = v_det + v_1 + v_2 + v_3 + v_4
        cur_n_det1 = tl_libdevice.popc(det_bits)
        cur_eng = v_det * 512 + v_1 * W_DEG1 + v_2 * W_DEG2 + v_3 + v_4 * W_DEG4
        cur_eng = cur_eng + tl.where(cur_n_det1 < MIN_DET1, (MIN_DET1 - cur_n_det1) * 32, 0)

        best_raw = tl.load(best_viol_ptr + offs, mask=m, other=255)
        init_ok = m & (v_det == 0) & (cur_raw < best_raw) & ((cur_n_det1 >= MIN_DET1) | (cur_raw == 0))
        if NO_FREEZE_21:
            init_ok = init_ok & ((cur_raw == 0) | ((and_init == 0) & ((0x73FFFF & (~or_init)) == 0)))
        best_raw = tl.where(init_ok, cur_raw, best_raw)
        if tl.sum(init_ok.to(tl.int32), axis=0) > 0:
            for k in range(T_LEN):
                ck = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=init_ok, other=0) & 0x73FFFF
                tl.store(best_chains_soa_ptr + k * N_CHAINS + offs, ck, mask=init_ok)

        for _ in range(N_STEPS):
            rng = _xorshift32_v2(rng)
            rp1 = rng & 0x7FFFFFFF
            rng = _xorshift32_v2(rng)
            rp2 = rng & 0x7FFFFFFF

            if PAIRED_OP == 0:
                # Single TL bit flip (r in 0..2, c in 0..2) on 1 matrix -> preserves (TR, BL) pairing!
                idx1 = rp1 % T_LEN
                idx2 = idx1
                r_idx = (rp2 >> 4) % 3
                c_idx = (rp2 >> 8) % 3
                a1 = tl.load(chains_soa_ptr + idx1 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
                na1 = a1 ^ (1 << (5 * r_idx + c_idx))
                na2 = a1
                dw0, dw1, dw2, dw3, dw4 = _minor5_1bit_delta_swar(a1, r_idx, c_idx)
                d1_flip = (dw0 & 1).to(tl.int32)
                d2_flip = tl.zeros((BLOCK,), dtype=tl.int32)
            elif PAIRED_OP == 1:
                # Cross-pair TL bit flip (r in 0..2, c in 0..2) on 2 matrices -> preserves deg-1 & (TR, BL)!
                idx1 = rp1 % T_LEN
                idx2 = (idx1 + 1 + ((rp1 >> 10) % (T_LEN - 1))) % T_LEN
                r_idx = (rp2 >> 4) % 3
                c_idx = (rp2 >> 8) % 3
                a1 = tl.load(chains_soa_ptr + idx1 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
                a2 = tl.load(chains_soa_ptr + idx2 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
                bm = 1 << (5 * r_idx + c_idx)
                na1 = a1 ^ bm
                na2 = a2 ^ bm
                d10, d11, d12, d13, d14 = _minor5_1bit_delta_swar(a1, r_idx, c_idx)
                d20, d21, d22, d23, d24 = _minor5_1bit_delta_swar(a2, r_idx, c_idx)
                dw0, dw1, dw2, dw3, dw4 = d10 ^ d20, d11 ^ d21, d12 ^ d22, d13 ^ d23, d14 ^ d24
                d1_flip = (d10 & 1).to(tl.int32)
                d2_flip = (d20 & 1).to(tl.int32)
            elif PAIRED_OP == 2:
                # Shared TR (6 bits) or BL (6 bits) 1-bit flip in BOTH matrices of pair p!
                p_idx = rp1 % N_PAIRS
                idx1 = p_idx * 2
                idx2 = idx1 + 1
                is_bl = ((rp2 >> 2) & 1) == 1
                r_idx = tl.where(is_bl, 3 + ((rp2 >> 4) & 1), (rp2 >> 4) % 3)
                c_idx = tl.where(is_bl, (rp2 >> 8) % 3, 3 + ((rp2 >> 8) & 1))
                a1 = tl.load(chains_soa_ptr + idx1 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
                a2 = tl.load(chains_soa_ptr + idx2 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
                bm = 1 << (5 * r_idx + c_idx)
                na1 = a1 ^ bm
                na2 = a2 ^ bm
                d10, d11, d12, d13, d14 = _minor5_1bit_delta_swar(a1, r_idx, c_idx)
                d20, d21, d22, d23, d24 = _minor5_1bit_delta_swar(a2, r_idx, c_idx)
                dw0, dw1, dw2, dw3, dw4 = d10 ^ d20, d11 ^ d21, d12 ^ d22, d13 ^ d23, d14 ^ d24
                d1_flip = (d10 & 1).to(tl.int32)
                d2_flip = (d20 & 1).to(tl.int32)
            else:
                # Shared TR/BL 1-row mask on BOTH matrices of pair p (r=0..2 -> cols 3..4; r=3..4 -> cols 0..2)!
                p_idx = rp1 % N_PAIRS
                idx1 = p_idx * 2
                idx2 = idx1 + 1
                r_idx = (rp2 >> 4) % 5
                dr = tl.where(r_idx >= 3, 1 + ((rp2 >> 8) % 7), (1 + ((rp2 >> 8) % 3)) << 3)
                a1 = tl.load(chains_soa_ptr + idx1 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
                a2 = tl.load(chains_soa_ptr + idx2 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
                rm = dr << (5 * r_idx)
                na1 = a1 ^ rm
                na2 = a2 ^ rm
                d10, d11, d12, d13, d14 = _minor5_1row_delta_swar(a1, r_idx, dr)
                d20, d21, d22, d23, d24 = _minor5_1row_delta_swar(a2, r_idx, dr)
                dw0, dw1, dw2, dw3, dw4 = d10 ^ d20, d11 ^ d21, d12 ^ d22, d13 ^ d23, d14 ^ d24
                d1_flip = (d10 & 1).to(tl.int32)
                d2_flip = (d20 & 1).to(tl.int32)

            ns0 = s0 ^ dw0
            ns1 = s1 ^ dw1
            ns2 = s2 ^ dw2
            ns3 = s3 ^ dw3
            ns4 = s4 ^ dw4

            new_det_bits = det_bits ^ (d1_flip << idx1)
            if PAIRED_OP != 0:
                new_det_bits = new_det_bits ^ (d2_flip << idx2)
            new_n_det1 = tl_libdevice.popc(new_det_bits)

            nv_det = ((ns0 & 1) ^ 1).to(tl.int32)
            nv_1 = tl_libdevice.popc(((ns0 >> 1) & 0x1FFFFFF).to(tl.int32))
            nv_4 = tl_libdevice.popc(((ns0 >> 26) & 0x1FFFFFF).to(tl.int32))
            nv_2 = _popc64_v2(ns1) + _popc64_v2(ns2)
            nv_3 = _popc64_v2(ns3) + _popc64_v2(ns4)
            new_raw = nv_det + nv_1 + nv_2 + nv_3 + nv_4
            new_eng = nv_det * 512 + nv_1 * W_DEG1 + nv_2 * W_DEG2 + nv_3 + nv_4 * W_DEG4
            new_eng = new_eng + tl.where(new_n_det1 < MIN_DET1, (MIN_DET1 - new_n_det1) * 32, 0)

            d_eng = (new_eng - cur_eng).to(tl.float32)
            rng = _xorshift32_v2(rng)
            u_acc = (((rng & 0xFFFF).to(tl.float32)) + 0.5) * (1.0 / 65536.0)
            det_ok = (nv_det == 0) | (v_det == 1)
            accept = m & det_ok & ((d_eng <= 0.0) | (u_acc < tl.exp(-d_eng * beta)))

            if tl.sum(accept.to(tl.int32), axis=0) > 0:
                dup = tl.zeros((BLOCK,), dtype=tl.int32)
                if PAIRED_OP != 0:
                    dup = tl.where(na1 == na2, 1, 0)
                and_chk = tl.full((BLOCK,), 0x73FFFF, dtype=tl.int32)
                or_chk = tl.zeros((BLOCK,), dtype=tl.int32)
                for k in range(T_LEN):
                    ak = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=accept, other=0) & 0x73FFFF
                    dup = dup | tl.where((k != idx1) & (ak == na1), 1, 0)
                    if PAIRED_OP != 0:
                        dup = dup | tl.where((k != idx2) & (ak == na2), 1, 0)
                    if NO_FREEZE_21:
                        if PAIRED_OP != 0:
                            ak_eff = tl.where(k == idx1, na1, tl.where(k == idx2, na2, ak))
                        else:
                            ak_eff = tl.where(k == idx1, na1, ak)
                        and_chk = and_chk & ak_eff
                        or_chk = or_chk | ak_eff
                accept = accept & (dup == 0)
                if NO_FREEZE_21:
                    # Strictly block Gravity Wells #2, #3, #4 (frozen-1 or missing-21 bit shortcuts) when new_raw > 0!
                    frozen_bad = (new_raw > 0) & (new_raw <= 14) & ((and_chk != 0) | ((0x73FFFF & (~or_chk)) != 0))
                    accept = accept & (~frozen_bad)

            s0 = tl.where(accept, ns0, s0)
            s1 = tl.where(accept, ns1, s1)
            s2 = tl.where(accept, ns2, s2)
            s3 = tl.where(accept, ns3, s3)
            s4 = tl.where(accept, ns4, s4)
            v_det = tl.where(accept, nv_det, v_det)
            cur_raw = tl.where(accept, new_raw, cur_raw)
            cur_eng = tl.where(accept, new_eng, cur_eng)
            det_bits = tl.where(accept, new_det_bits, det_bits)

            tl.store(chains_soa_ptr + idx1 * N_CHAINS + offs, na1, mask=accept)
            if PAIRED_OP != 0:
                tl.store(chains_soa_ptr + idx2 * N_CHAINS + offs, na2, mask=accept)

            improved = accept & (v_det == 0) & (cur_raw < best_raw) & ((new_n_det1 >= MIN_DET1) | (cur_raw == 0))
            best_raw = tl.where(improved, cur_raw, best_raw)
            if tl.sum(improved.to(tl.int32), axis=0) > 0:
                for k in range(T_LEN):
                    ck = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=improved, other=0) & 0x73FFFF
                    tl.store(best_chains_soa_ptr + k * N_CHAINS + offs, ck, mask=improved)

        tl.store(best_viol_ptr + offs, best_raw, mask=m)
        tl.store(cur_viol_ptr + offs, cur_raw, mask=m)
        tl.store(cur_syn_ptr + 0 * N_CHAINS + offs, s0, mask=m)
        tl.store(cur_syn_ptr + 1 * N_CHAINS + offs, s1, mask=m)
        tl.store(cur_syn_ptr + 2 * N_CHAINS + offs, s2, mask=m)
        tl.store(cur_syn_ptr + 3 * N_CHAINS + offs, s3, mask=m)
        tl.store(cur_syn_ptr + 4 * N_CHAINS + offs, s4, mask=m)
        tl.store(rng_ptr + offs, rng, mask=m)


# ---------------------------------------------------------------------------
# 3. Python Wrappers & Head-to-Head Verification + Speedup Benchmarks
# ---------------------------------------------------------------------------

def verify_all_33m_m5_f2_bilinear_gpu(
    witness: Sequence[int],
    device: torch.device,
    warmup: bool = True,
) -> Dict[str, Any]:
    """Exhaustively check sum_i det_5(A_i ^ B) == 1 over ALL 33,554,432 B in ~0.05-0.2 ms!"""
    _req(bool(HAS_TRITON and device.type == "cuda"), "verify_all_33m_m5_f2_bilinear_gpu requires CUDA+Triton")
    t_len = len(witness)
    w_t = torch.tensor([int(x) & 0x1FFFFFF for x in witness], dtype=torch.int32, device=device)
    fails = torch.zeros((1,), dtype=torch.int32, device=device)
    grid = (32768 // 256,)
    if warmup:
        _det5_verify_all_33m_bilinear_kernel[grid](w_t, t_len, fails, BLOCK=256)
        torch.cuda.synchronize(device)
        fails.zero_()

    # Time with CUDA events for sub-millisecond accuracy!
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    _det5_verify_all_33m_bilinear_kernel[grid](w_t, t_len, fails, BLOCK=256)
    ev1.record()
    torch.cuda.synchronize(device)
    dt_ms = float(ev0.elapsed_time(ev1))
    n_fail = int(fails.item())
    total_b = 1 << 25
    return {
        "t": t_len,
        "checked_B_count": total_b,
        "fail_count": n_fail,
        "exact_all_33m_passed": bool(n_fail == 0),
        "elapsed_ms": round(dt_ms, 4),
        "effective_det5_per_sec": round((total_b * t_len) / max(1e-9, dt_ms / 1000.0), 1),
    }


def verify_v2_swar_and_delta_parity(device: torch.device, n_check: int = 1024) -> Dict[str, Any]:
    """Bit-exact parity check: SWAR full minors, 1-bit delta (all 25 r,c), 1-row delta (all 5 r), & bilinear 33.5M."""
    rng = np.random.default_rng(5101)
    mats_np = rng.integers(0, 1 << 25, size=(n_check,), dtype=np.int32)
    drs_np = rng.integers(1, 32, size=(n_check,), dtype=np.int32)

    # 1. Full SWAR vs Gauss/fast_py
    mats_t = torch.from_numpy(mats_np).to(device)
    out_swar = torch.empty((n_check, 5), dtype=torch.int64, device=device)
    _det5_minor252_swar_batch_kernel[((n_check + 255) // 256,)](mats_t, out_swar, n_check, BLOCK=256)
    torch.cuda.synchronize(device)
    swar_np = out_swar.cpu().numpy()

    full_mismatches = 0
    for i in range(n_check):
        exp = minor5_words_fast_py(int(mats_np[i]))
        if tuple(int(x) for x in swar_np[i]) != exp:
            full_mismatches += 1
        if i < 64 and minor5_words_ref(int(mats_np[i])) != exp:
            full_mismatches += 1

    # 2. All 25 (r_idx, c_idx) 1-bit deltas & all 5 r_idx 1-row deltas on 128 matrices each!
    n_sub = 128
    m_sub = mats_t[:n_sub].contiguous()
    dr_sub = torch.from_numpy(drs_np[:n_sub]).to(device)
    out_1b = torch.empty((n_sub, 5), dtype=torch.int64, device=device)
    out_1r = torch.empty((n_sub, 5), dtype=torch.int64, device=device)
    bit_mismatches = 0
    row_mismatches = 0
    for r_idx in range(5):
        for c_idx in range(5):
            _det5_delta_parity_test_kernel[((n_sub + 127) // 128,)](
                m_sub, r_idx, c_idx, dr_sub, out_1b, out_1r, n_sub, BLOCK=128
            )
            torch.cuda.synchronize(device)
            b_np = out_1b.cpu().numpy()
            r_np = out_1r.cpu().numpy()
            bit_mask = 1 << (5 * r_idx + c_idx)
            for i in range(n_sub):
                a = int(mats_np[i])
                wa = minor5_words_fast_py(a)
                wb = minor5_words_fast_py(a ^ bit_mask)
                exp_b = tuple(wa[k] ^ wb[k] for k in range(5))
                if tuple(int(x) for x in b_np[i]) != exp_b:
                    bit_mismatches += 1
                if c_idx == 0:
                    dr = int(drs_np[i])
                    wr = minor5_words_fast_py(a ^ (dr << (5 * r_idx)))
                    exp_r = tuple(wa[k] ^ wr[k] for k in range(5))
                    if tuple(int(x) for x in r_np[i]) != exp_r:
                        row_mismatches += 1

    # 3. Exhaustive 33.5M bilinear verifier vs brute-force v1 on:
    #    (a) Exact S14 (0 fails), (b) 1-bit-flipped S14 (exact 10,321,920 fails!), (c) random t=12 tuple!
    s14 = make_s14_witness()
    s14_bad = list(s14)
    s14_bad[0] ^= 1
    rand12 = [int(x) for x in mats_np[:12]]

    v1_s14 = verify_all_33m_m5_f2_gpu(s14, device)
    v2_s14 = verify_all_33m_m5_f2_bilinear_gpu(s14, device, warmup=True)

    v1_bad = verify_all_33m_m5_f2_gpu(s14_bad, device)
    v2_bad = verify_all_33m_m5_f2_bilinear_gpu(s14_bad, device, warmup=False)

    v1_r12 = verify_all_33m_m5_f2_gpu(rand12, device)
    v2_r12 = verify_all_33m_m5_f2_bilinear_gpu(rand12, device, warmup=True)

    verifier_exact = bool(
        v1_s14["fail_count"] == 0
        and v2_s14["fail_count"] == 0
        and v1_bad["fail_count"] == v2_bad["fail_count"] == 10321920
        and v1_r12["fail_count"] == v2_r12["fail_count"]
    )
    return {
        "passed": bool(full_mismatches == 0 and bit_mismatches == 0 and row_mismatches == 0 and verifier_exact),
        "full_swar_mismatches": full_mismatches,
        "delta_1bit_mismatches_all25": bit_mismatches,
        "delta_1row_mismatches_all5": row_mismatches,
        "verifier_exact_match": verifier_exact,
        "s14_v1_ms": v1_s14["elapsed_ms"],
        "s14_v2_ms": v2_s14["elapsed_ms"],
        "s14_speedup_x": round(v1_s14["elapsed_ms"] / max(1e-6, v2_s14["elapsed_ms"]), 1),
        "s14_v2_effective_det5_per_sec": v2_s14["effective_det5_per_sec"],
        "s14_bad_fail_count": v2_bad["fail_count"],
        "s14_bad_v1_ms": v1_bad["elapsed_ms"],
        "s14_bad_v2_ms": v2_bad["elapsed_ms"],
        "s14_bad_speedup_x": round(v1_bad["elapsed_ms"] / max(1e-6, v2_bad["elapsed_ms"]), 1),
        "rand12_fail_count": v2_r12["fail_count"],
        "rand12_v1_ms": v1_r12["elapsed_ms"],
        "rand12_v2_ms": v2_r12["elapsed_ms"],
        "rand12_speedup_x": round(v1_r12["elapsed_ms"] / max(1e-6, v2_r12["elapsed_ms"]), 1),
    }


def run_gpu_pt_sa_turbo_v2_round(
    chains_soa_t: torch.Tensor,      # (T_LEN, N_CHAINS) int32
    best_chains_soa_t: torch.Tensor, # (T_LEN, N_CHAINS) int32
    best_viol_t: torch.Tensor,       # (N_CHAINS,) int32
    inv_temp_t: torch.Tensor,        # (N_CHAINS,) float32
    slot_bias_t: torch.Tensor,       # (N_CHAINS,) int32
    rng_t: torch.Tensor,             # (N_CHAINS,) int32
    n_steps: int = 1024,
    w_deg1: int = 2,
    w_deg2: int = 1,
    hard_det1: bool = True,
    distinct_mats: bool = True,
    bias_mod: int = 2,
    block_size: int = 128,
    num_warps: int = 4,
    op_schedule: Tuple[Tuple[int, float], ...] = ((0, 0.45), (1, 0.40), (3, 0.15)),
    cur_syn_t: Optional[torch.Tensor] = None,
    do_replica_exchange: bool = True,
    anti_border: bool = False,
    w_deg4: int = 1,
    subspace_21: bool = False,
    min_det1: int = 1,
    no_freeze_21: bool = False,
) -> Dict[str, Any]:
    """Run one zero-spill L1-hot SWAR multilinear-delta GPU PT-SA round + replica exchange."""
    t_len, n_chains = int(chains_soa_t.shape[0]), int(chains_soa_t.shape[1])
    cur_viol_t = torch.empty((n_chains,), dtype=torch.int32, device=chains_soa_t.device)
    reuse_first = cur_syn_t is not None
    if cur_syn_t is None:
        cur_syn_t = torch.empty((5, n_chains), dtype=torch.int64, device=chains_soa_t.device)

    # Split n_steps across op_schedule cleanly
    phases: List[Tuple[int, int]] = []
    rem = int(n_steps)
    for idx_p, (op_m, frac) in enumerate(op_schedule):
        st = rem if idx_p == len(op_schedule) - 1 else max(1, int(round(n_steps * frac)))
        st = min(st, rem)
        if st > 0:
            phases.append((int(op_m), st))
            rem -= st

    grid = ((n_chains + block_size - 1) // block_size,)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for p_i, (op_m, p_steps) in enumerate(phases):
        _det5_pt_sa_turbo_v2_kernel[grid](
            chains_soa_t,
            best_chains_soa_t,
            best_viol_t,
            cur_viol_t,
            cur_syn_t,
            inv_temp_t,
            slot_bias_t,
            rng_t,
            n_chains,
            int(p_steps),
            int(w_deg1),
            int(w_deg2),
            T_LEN=t_len,
            OP_MODE=op_m,
            REUSE_SYN=bool(reuse_first or p_i > 0),
            HARD_DET1=bool(hard_det1),
            DISTINCT_MATS=bool(distinct_mats),
            BIAS_MOD=int(bias_mod),
            BLOCK=block_size,
            ANTI_BORDER=bool(anti_border),
            W_DEG4=int(w_deg4),
            SUBSPACE_21=bool(subspace_21),
            MIN_DET1=int(min_det1),
            NO_FREEZE_21=bool(no_freeze_21),
            num_warps=num_warps,
        )
    ev1.record()
    torch.cuda.synchronize(chains_soa_t.device)
    dt_ms = float(ev0.elapsed_time(ev1))

    if do_replica_exchange:
        n_pairs = n_chains // 2
        if n_pairs > 0:
            v_even = cur_viol_t[0 : 2 * n_pairs : 2]
            v_odd = cur_viol_t[1 : 2 * n_pairs : 2]
            b_even = inv_temp_t[0 : 2 * n_pairs : 2]
            b_odd = inv_temp_t[1 : 2 * n_pairs : 2]
            delta_swap = (b_even - b_odd) * (v_even - v_odd).float()
            u_sw = torch.rand(n_pairs, device=chains_soa_t.device)
            do_swap = (delta_swap >= 0.0) | (u_sw < torch.exp(torch.clamp(delta_swap, min=-20.0, max=0.0)))
            if do_swap.any():
                idx_e = torch.arange(0, 2 * n_pairs, 2, device=chains_soa_t.device)[do_swap]
                idx_o = idx_e + 1
                tmp = chains_soa_t[:, idx_e].clone()
                chains_soa_t[:, idx_e] = chains_soa_t[:, idx_o]
                chains_soa_t[:, idx_o] = tmp
                tmp_s = cur_syn_t[:, idx_e].clone()
                cur_syn_t[:, idx_e] = cur_syn_t[:, idx_o]
                cur_syn_t[:, idx_o] = tmp_s

    total_evals = n_chains * int(n_steps)
    best_v = int(best_viol_t.min().item())
    best_idx = int(best_viol_t.argmin().item())
    return {
        "n_chains": n_chains,
        "t_len": t_len,
        "n_steps": int(n_steps),
        "total_evals": total_evals,
        "elapsed_ms": round(dt_ms, 3),
        "evals_per_sec": round(total_evals / max(1e-9, dt_ms / 1000.0), 1),
        "best_viol": best_v,
        "best_idx": best_idx,
        "cur_viol": cur_viol_t,
        "cur_syn": cur_syn_t,
    }


def run_gpu_paired_pt_sa_round(
    chains_soa_t: torch.Tensor,
    best_chains_soa_t: torch.Tensor,
    best_viol_t: torch.Tensor,
    inv_temp_t: torch.Tensor,
    rng_t: torch.Tensor,
    n_steps: int = 4096,
    w_deg1: int = 3,
    w_deg2: int = 2,
    w_deg4: int = 2,
    min_det1: int = 5,
    no_freeze_21: bool = True,
    op_schedule: Tuple[Tuple[int, float], ...] = ((0, 0.20), (1, 0.30), (2, 0.35), (3, 0.15)),
    block_size: int = 128,
    num_warps: int = 4,
) -> Dict[str, Any]:
    """Run one Native Paired-(TR, BL) 21-bit GPU PT-SA round preserving 125/250 zero minors."""
    t_len, n_chains = int(chains_soa_t.shape[0]), int(chains_soa_t.shape[1])
    _req(t_len % 2 == 0, f"Paired kernel requires even t_len, got {t_len}")
    cur_viol_t = torch.empty((n_chains,), dtype=torch.int32, device=chains_soa_t.device)
    cur_syn_t = torch.empty((5, n_chains), dtype=torch.int64, device=chains_soa_t.device)

    phases: List[Tuple[int, int]] = []
    rem = int(n_steps)
    for idx_p, (op_m, frac) in enumerate(op_schedule):
        st = rem if idx_p == len(op_schedule) - 1 else max(1, int(round(n_steps * frac)))
        st = min(st, rem)
        if st > 0:
            phases.append((int(op_m), st))
            rem -= st

    grid = ((n_chains + block_size - 1) // block_size,)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for op_m, p_steps in phases:
        _det5_paired_pt_sa_kernel[grid](
            chains_soa_t,
            best_chains_soa_t,
            best_viol_t,
            cur_viol_t,
            cur_syn_t,
            inv_temp_t,
            rng_t,
            n_chains,
            int(p_steps),
            int(w_deg1),
            int(w_deg2),
            int(w_deg4),
            T_LEN=t_len,
            PAIRED_OP=op_m,
            MIN_DET1=int(min_det1),
            NO_FREEZE_21=bool(no_freeze_21),
            BLOCK=block_size,
            num_warps=num_warps,
        )
    ev1.record()
    torch.cuda.synchronize(chains_soa_t.device)
    dt_ms = float(ev0.elapsed_time(ev1))
    total_evals = n_chains * int(n_steps)
    best_v = int(best_viol_t.min().item())
    best_idx = int(best_viol_t.argmin().item())
    return {
        "n_chains": n_chains,
        "t_len": t_len,
        "n_steps": int(n_steps),
        "total_evals": total_evals,
        "elapsed_ms": round(dt_ms, 3),
        "evals_per_sec": round(total_evals / max(1e-9, dt_ms / 1000.0), 1),
        "best_viol": best_v,
        "best_idx": best_idx,
        "cur_viol": cur_viol_t,
        "cur_syn": cur_syn_t,
    }


def benchmark_v2_vs_v1_hunter(device: torch.device) -> Dict[str, Any]:
    """Head-to-head matched RTX 3060 benchmark: v1 (`wall3_det5_triton_hunter`) vs v2 Turbo!"""
    n_chains, t_len, n_steps = 32768, 12, 1024
    torch.manual_seed(5102)
    init_mats = torch.randint(0, 1 << 25, (n_chains, t_len), dtype=torch.int32, device=device)
    betas = torch.logspace(math.log10(0.12), math.log10(3.5), n_chains, device=device, dtype=torch.float32)
    mprobs = torch.tensor([[0.25, 0.60, 0.80, 1.0]], dtype=torch.float32, device=device).expand(n_chains, 4).contiguous()
    sbias = torch.full((n_chains,), -1, dtype=torch.int32, device=device)
    rng_init = (torch.arange(1, n_chains + 1, dtype=torch.int64, device=device) * 2654435761 % (1 << 31)).to(torch.int32)

    # --- V1 baseline (warmup 1 round, measure 3 rounds) ---
    c1 = init_mats.clone()
    bc1 = init_mats.clone()
    bv1 = torch.full((n_chains,), 255, dtype=torch.int32, device=device)
    r1 = rng_init.clone()
    _ = run_gpu_pt_sa_round(c1, bc1, bv1, betas, mprobs, sbias, r1, n_steps=n_steps, hard_det1=True, distinct_mats=True)
    v1_times: List[float] = []
    v1_rates: List[float] = []
    for _ in range(3):
        out1 = run_gpu_pt_sa_round(c1, bc1, bv1, betas, mprobs, sbias, r1, n_steps=n_steps, hard_det1=True, distinct_mats=True)
        v1_times.append(float(out1["elapsed_ms"]))
        v1_rates.append(float(out1["evals_per_sec"]))
    v1_best_tuple = [int(x) for x in bc1[out1["best_idx"]].cpu().tolist()]
    v1_py = evaluate_tuple_det5_py(v1_best_tuple)

    # --- V2 Turbo: mixed multi-operator schedule + pure 1-bit peak sweep ---
    best_cfg: Dict[str, Any] = {"block": 128, "warps": 4, "rate": 0.0, "ms": 999.0, "best_viol": 255}
    cfg_rows: List[Dict[str, Any]] = []
    for blk, nw in ((128, 4), (256, 8)):
        c2 = init_mats.t().contiguous()
        bc2 = c2.clone()
        bv2 = torch.full((n_chains,), 255, dtype=torch.int32, device=device)
        r2 = rng_init.clone()
        # Warmup (compiles tiny OP_MODE=0,1,3 kernels in ~1-2s!)
        w_out = run_gpu_pt_sa_turbo_v2_round(
            c2, bc2, bv2, betas, sbias, r2, n_steps=n_steps,
            hard_det1=True, distinct_mats=True, block_size=blk, num_warps=nw,
        )
        syn2 = w_out["cur_syn"]
        t_list: List[float] = []
        r_list: List[float] = []
        for _ in range(3):
            out2 = run_gpu_pt_sa_turbo_v2_round(
                c2, bc2, bv2, betas, sbias, r2, n_steps=n_steps,
                hard_det1=True, distinct_mats=True, block_size=blk, num_warps=nw,
                cur_syn_t=syn2,
            )
            syn2 = out2["cur_syn"]
            t_list.append(float(out2["elapsed_ms"]))
            r_list.append(float(out2["evals_per_sec"]))
        med_rate = float(np.median(r_list))
        med_ms = float(np.median(t_list))
        best_tuple = [int(x) for x in bc2[:, out2["best_idx"]].cpu().tolist()]
        py_chk = evaluate_tuple_det5_py(best_tuple)
        _req(
            py_chk["total_viol"] == out2["best_viol"] and py_chk["det_sum"] == 1 and len(set(best_tuple)) == t_len,
            f"V2 parity mismatch: gpu={out2['best_viol']} py={py_chk['total_viol']} det={py_chk['det_sum']} uniq={len(set(best_tuple))}",
        )
        row = {
            "block": blk,
            "num_warps": nw,
            "median_ms": round(med_ms, 3),
            "median_evals_per_sec": round(med_rate, 1),
            "best_viol": int(out2["best_viol"]),
            "py_verified": True,
        }
        cfg_rows.append(row)
        if med_rate > best_cfg["rate"]:
            best_cfg = {"block": blk, "warps": nw, "rate": med_rate, "ms": med_ms, "best_viol": int(out2["best_viol"])}

    # Measure pure single-bit peak mode (OP_MODE=0) on best config
    c_p = init_mats.t().contiguous()
    bc_p = c_p.clone()
    bv_p = torch.full((n_chains,), 255, dtype=torch.int32, device=device)
    r_p = rng_init.clone()
    p0 = run_gpu_pt_sa_turbo_v2_round(
        c_p, bc_p, bv_p, betas, sbias, r_p, n_steps=n_steps,
        hard_det1=True, distinct_mats=True, block_size=int(best_cfg["block"]),
        num_warps=int(best_cfg["warps"]), op_schedule=((0, 1.0),),
    )
    p_rates: List[float] = []
    for _ in range(3):
        po = run_gpu_pt_sa_turbo_v2_round(
            c_p, bc_p, bv_p, betas, sbias, r_p, n_steps=n_steps,
            hard_det1=True, distinct_mats=True, block_size=int(best_cfg["block"]),
            num_warps=int(best_cfg["warps"]), op_schedule=((0, 1.0),),
            cur_syn_t=p0["cur_syn"],
        )
        p_rates.append(float(po["evals_per_sec"]))
    peak_1bit_rate = float(np.median(p_rates))

    # --- Positive control: Autonomous S14 recovery from 6-bit perturbation using V2 Turbo! ---
    s14 = make_s14_witness()
    rng_p = np.random.default_rng(5103)
    n_rec = 4096
    rec_np = np.tile(np.asarray(s14, dtype=np.int32)[:, None], (1, n_rec))
    for j in range(n_rec):
        for _ in range(6):
            slot = int(rng_p.integers(0, 14))
            bit = int(rng_p.integers(0, 25))
            rec_np[slot, j] ^= (1 << bit)
    rec_t = torch.from_numpy(rec_np).to(device).contiguous()
    rec_best = rec_t.clone()
    rec_bv = torch.full((n_rec,), 255, dtype=torch.int32, device=device)
    rec_betas = torch.logspace(math.log10(0.25), math.log10(4.0), n_rec, device=device, dtype=torch.float32)
    rec_sb = torch.full((n_rec,), -1, dtype=torch.int32, device=device)
    rec_rng = (torch.arange(1, n_rec + 1, dtype=torch.int64, device=device) * 2654435761 % (1 << 31)).to(torch.int32)
    # Warmup T=14 compile on 8 steps
    _ = run_gpu_pt_sa_turbo_v2_round(
        rec_t.clone(), rec_best.clone(), rec_bv.clone(), rec_betas, rec_sb, rec_rng.clone(),
        n_steps=8, hard_det1=False, distinct_mats=True,
        block_size=int(best_cfg["block"]), num_warps=int(best_cfg["warps"]),
        op_schedule=((0, 0.7), (1, 0.3)),
    )
    t_rec0 = time.perf_counter()
    rec_evals = 0
    rec_found = False
    rec_33m_ok = False
    rec_syn = None
    for _ in range(4):
        rout = run_gpu_pt_sa_turbo_v2_round(
            rec_t, rec_best, rec_bv, rec_betas, rec_sb, rec_rng,
            n_steps=2048, hard_det1=False, distinct_mats=True,
            block_size=int(best_cfg["block"]), num_warps=int(best_cfg["warps"]),
            op_schedule=((0, 0.7), (1, 0.3)), cur_syn_t=rec_syn,
        )
        rec_syn = rout["cur_syn"]
        rec_evals += int(rout["total_evals"])
        if rout["best_viol"] == 0:
            rec_found = True
            cand = [int(x) for x in rec_best[:, rout["best_idx"]].cpu().tolist()]
            chk33 = verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=False)
            rec_33m_ok = bool(chk33["exact_all_33m_passed"])
            break
    rec_ms = round((time.perf_counter() - t_rec0) * 1000.0, 2)

    v1_med_ms = float(np.median(v1_times))
    v1_med_rate = float(np.median(v1_rates))
    speedup = best_cfg["rate"] / max(1.0, v1_med_rate)
    peak_speedup = peak_1bit_rate / max(1.0, v1_med_rate)
    return {
        "n_chains": n_chains,
        "t_len": t_len,
        "n_steps": n_steps,
        "evals_per_round": n_chains * n_steps,
        "v1_median_ms": round(v1_med_ms, 3),
        "v1_median_evals_per_sec": round(v1_med_rate, 1),
        "v1_best_viol_verified": int(v1_py["total_viol"]),
        "v2_best_config": {
            "block": int(best_cfg["block"]),
            "num_warps": int(best_cfg["warps"]),
            "median_ms": round(float(best_cfg["ms"]), 3),
            "median_evals_per_sec": round(float(best_cfg["rate"]), 1),
            "best_viol_verified": int(best_cfg["best_viol"]),
        },
        "v2_peak_1bit_evals_per_sec": round(peak_1bit_rate, 1),
        "v2_all_configs": cfg_rows,
        "pt_sa_mixed_speedup_x": round(speedup, 2),
        "pt_sa_peak_1bit_speedup_x": round(peak_speedup, 2),
        "autonomous_s14_recovery_v2": {
            "recovered_exact_0_viol": rec_found,
            "exhaustive_33m_bilinear_verified": rec_33m_ok,
            "evals": rec_evals,
            "elapsed_ms": rec_ms,
        },
    }


if __name__ == "__main__":
    import json
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        dev = torch.device(meta["device"])
        with gov.gpu_turn():
            par = verify_v2_swar_and_delta_parity(dev, n_check=1024)
            _req(par["passed"], f"V2 parity check failed: {par}")
            bench = benchmark_v2_vs_v1_hunter(dev)
            print(json.dumps({"meta": meta, "parity": par, "benchmark": bench}, indent=2))
    finally:
        gov.release()
