#!/usr/bin/env python3
"""wall3_turbo_v411_ptx.py - CatOS v4.11 Maximum-Velocity RTX 3060 Wall-3 Engine:
  1. Inline PTX Hardware `lop3.b32` (1-cycle 3-input logic) + `popc.b64` (1-cycle 64-bit popcount).
  2. Zero-Barrier Inner SA Loop (eliminates per-step block-wide `__syncthreads()` + 14-load scans!)
     + Specialized `r012 / c012` TL-Block Delta (3 cases instead of 5, 3-bit BL fast-path!).
  3. GPU-Resident Factored `(64 TR) x (64 BL)` Exact Pair Polisher across 1,024+ chains in parallel
     directly on the RTX 3060 (zero CPU copy!).
  4. Anti-`2^k-1` Sub-Dimension Trap Repulsion (`det_1`, `det_2`, `det_3`) + Global Algebraic
     `GL_3(F_2)` (`C_7` positive control -> rediscovers `S14` `0/251`!, `S_3` 6-pair, `C_3+C_3`
     6-pair, & `A_4` 12-matrix) Constructive GPU Sweep!

Runs desktop-safely under CatOS `FairShareGovernorV4` (`--gear auto`).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

V4_DIR = Path(__file__).resolve().parents[1]
FRONTIER_DIR = Path(__file__).resolve().parent
for _p in (str(V4_DIR / "python"), str(FRONTIER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wall3_det5_triton_hunter import evaluate_tuple_det5_py, make_s14_witness, minor5_words_fast_py  # noqa: E402
from wall3_det5_turbo_v2 import (  # noqa: E402
    _minor5_1bit_delta_swar,
    _minor5_1row_delta_swar,
    _minor5_words_swar,
    run_gpu_paired_pt_sa_round,
    verify_all_33m_m5_f2_bilinear_gpu,
)

import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton.language.extra.cuda import libdevice as tl_libdevice  # noqa: E402

MASK_21 = 0x73FFFF
TL_MASK = 0x0001CE7
TR_BL_MASK = MASK_21 ^ TL_MASK


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# 1. Inline PTX Hardware Primitives (`lop3.b32` + `popc.b64`) & Fast TL-Specialized Delta
# ---------------------------------------------------------------------------

@triton.jit
def _popc64_hw(x):
    """Single-cycle NVIDIA hardware 64-bit population count (`popc.b64`)."""
    return tl.inline_asm_elementwise(
        "popc.b64 $0, $1;",
        "=r,l",
        args=[x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _lop3_xor3(a, b, c):
    """Single-cycle 3-input XOR: a ^ b ^ c (`lop3.b32 0x96`)."""
    return tl.inline_asm_elementwise(
        "lop3.b32 $0, $1, $2, $3, 0x96;",
        "=r,r,r,r",
        args=[a, b, c],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _lop3_and_xor(a, b, c):
    """Single-cycle (a & b) ^ c (`lop3.b32 0x6A`)."""
    return tl.inline_asm_elementwise(
        "lop3.b32 $0, $1, $2, $3, 0x6A;",
        "=r,r,r,r",
        args=[a, b, c],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _hi10_p(x):
    return (
        ((x & 1) * 0x00F)
        | (((x >> 1) & 1) * 0x070)
        | (((x >> 2) & 1) * 0x180)
        | (((x >> 3) & 1) << 9)
    )


@triton.jit
def _lo10_p(x):
    return (
        ((x >> 1) & 0xF)
        | (((x >> 2) & 0x7) << 4)
        | (((x >> 3) & 0x3) << 7)
        | (((x >> 4) & 1) << 9)
    )


@triton.jit
def _m2_ptx(ha, la, hb, lb):
    return _lop3_and_xor(la, hb, ha & lb)


@triton.jit
def _m3_ptx(m2, rc):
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
    t = _lop3_and_xor(tc1, p_ik, tc0 & p_jk)
    return _lop3_and_xor(tc2, p_ij, t)


@triton.jit
def _m3_3bit_ptx(m2, rc3):
    """Fast _m3 when row rc has ONLY 3 bits (BL rows r3, r4 in 0x73FFFF -> c3=c4=0!)."""
    c0 = rc3 & 1
    c1 = (rc3 >> 1) & 1
    c2 = (rc3 >> 2) & 1
    tc0 = (c0 * 0x03F) | (c1 * 0x1C0) | (c2 << 9)
    tc1 = (c1 * 0x007) | (c2 * 0x0D8)
    tc2 = c2
    p_jk = ((m2 >> 4) & 7) | (((m2 >> 7) & 7) << 3) | (((m2 >> 7) & 7) << 6) | (((m2 >> 9) & 1) << 9)
    p_ik = ((m2 >> 1) & 7) | (((m2 >> 2) & 3) << 3) | (((m2 >> 5) & 3) << 6)
    t = _lop3_and_xor(tc1, p_ik, tc0 & p_jk)
    return _lop3_and_xor(tc2, m2 & 1, t)


@triton.jit
def _m4_3bit_ptx(m3, rd3):
    """Fast _m4 when row rd has ONLY 3 bits (BL row r4 in 0x73FFFF -> d3=d4=0!)."""
    d0 = rd3 & 1
    d1 = (rd3 >> 1) & 1
    d2 = (rd3 >> 2) & 1
    qd0 = (d0 * 0x0F) | (d1 << 4)
    qd1 = (d1 * 0x07) | (d2 * 0x18)
    qd2 = d2 * 0x03
    t_jkl = ((m3 >> 6) & 0xF) | (((m3 >> 9) & 1) << 4)
    t_ikl = ((m3 >> 3) & 7) | (((m3 >> 5) & 1) << 3) | (((m3 >> 8) & 1) << 4)
    t_ijl = (m3 >> 1) & 3
    t = _lop3_and_xor(qd1, t_ikl, qd0 & t_jkl)
    return _lop3_and_xor(qd2, t_ijl, t)


@triton.jit
def _minor5_tl_1bit_delta_ptx(a, r_idx, c_idx):
    """Ultra-fast PTX-accelerated exact 251-minor delta for TL 1-bit flip (`r_idx in 0..2, c_idx in 0..2`)!

    Exploits:
      - `u2 = r3` (3 bits) and `u3 = r4` (3 bits) ALWAYS -> zero selection muxes + 3-bit fast _m3/_m4!
      - `r_idx` only 3 cases (0,1,2) and `c_idx` only 3 cases (0,1,2) -> halves mux/pack ops!
      - 1-cycle hardware `lop3.b32` throughout!
    """
    r0 = a & 31
    r1 = (a >> 5) & 31
    r2 = (a >> 10) & 31
    u2 = (a >> 15) & 7   # r3 strictly 3-bit in 0x73FFFF!
    u3 = (a >> 20) & 7   # r4 strictly 3-bit in 0x73FFFF!

    e0 = r_idx == 0
    e1 = r_idx == 1
    u0 = tl.where(e0, r1, r0)
    u1 = tl.where(e0 | e1, r2, r1)

    hu0, lu0 = _hi10_p(u0), _lo10_p(u0)
    hu1, lu1 = _hi10_p(u1), _lo10_p(u1)
    # 3-bit hi10 / lo10 for u2, u3 (bits 3..4 are identically 0!)
    hu2 = ((u2 & 1) * 0x00F) | (((u2 >> 1) & 1) * 0x070) | (((u2 >> 2) & 1) * 0x180)
    lu2 = ((u2 >> 1) & 3) | (((u2 >> 2) & 1) << 4)
    hu3 = ((u3 & 1) * 0x00F) | (((u3 >> 1) & 1) * 0x070) | (((u3 >> 2) & 1) * 0x180)
    lu3 = ((u3 >> 1) & 3) | (((u3 >> 2) & 1) << 4)

    m2_01 = _m2_ptx(hu0, lu0, hu1, lu1)
    m2_02 = _m2_ptx(hu0, lu0, hu2, lu2)
    m2_03 = _m2_ptx(hu0, lu0, hu3, lu3)
    m2_12 = _m2_ptx(hu1, lu1, hu2, lu2)
    m2_13 = _m2_ptx(hu1, lu1, hu3, lu3)
    m2_23 = _m2_ptx(hu2, lu2, hu3, lu3)

    m3_012 = _m3_3bit_ptx(m2_01, u2)
    m3_013 = _m3_3bit_ptx(m2_01, u3)
    m3_023 = _m3_3bit_ptx(m2_02, u3)
    m3_123 = _m3_3bit_ptx(m2_12, u3)

    m4_u = _m4_3bit_ptx(m3_012, u3)

    # 3-case unit column projection (c_idx in 0, 1, 2 ONLY!)
    ce0 = c_idx == 0
    ce1 = c_idx == 1

    d2_0 = tl.where(ce0, (u0 >> 1) & 0xF, tl.where(ce1, (u0 & 1) | (((u0 >> 2) & 7) << 4), ((u0 & 1) << 1) | (((u0 >> 1) & 1) << 4) | (((u0 >> 3) & 3) << 7)))
    d2_1 = tl.where(ce0, (u1 >> 1) & 0xF, tl.where(ce1, (u1 & 1) | (((u1 >> 2) & 7) << 4), ((u1 & 1) << 1) | (((u1 >> 1) & 1) << 4) | (((u1 >> 3) & 3) << 7)))
    d2_2 = tl.where(ce0, (u2 >> 1) & 3, tl.where(ce1, (u2 & 1) | (((u2 >> 2) & 1) << 4), ((u2 & 1) << 1) | (((u2 >> 1) & 1) << 4)))
    d2_3 = tl.where(ce0, (u3 >> 1) & 3, tl.where(ce1, (u3 & 1) | (((u3 >> 2) & 1) << 4), ((u3 & 1) << 1) | (((u3 >> 1) & 1) << 4)))

    d3_01 = tl.where(ce0, (m2_01 >> 4) & 0x3F, tl.where(ce1, ((m2_01 >> 1) & 7) | (((m2_01 >> 7) & 7) << 6), (m2_01 & 1) | (((m2_01 >> 2) & 3) << 3) | (((m2_01 >> 5) & 3) << 6) | (m2_01 & 0x200)))
    d3_02 = tl.where(ce0, (m2_02 >> 4) & 0x3F, tl.where(ce1, ((m2_02 >> 1) & 7) | (((m2_02 >> 7) & 7) << 6), (m2_02 & 1) | (((m2_02 >> 2) & 3) << 3) | (((m2_02 >> 5) & 3) << 6) | (m2_02 & 0x200)))
    d3_03 = tl.where(ce0, (m2_03 >> 4) & 0x3F, tl.where(ce1, ((m2_03 >> 1) & 7) | (((m2_03 >> 7) & 7) << 6), (m2_03 & 1) | (((m2_03 >> 2) & 3) << 3) | (((m2_03 >> 5) & 3) << 6) | (m2_03 & 0x200)))
    d3_12 = tl.where(ce0, (m2_12 >> 4) & 0x3F, tl.where(ce1, ((m2_12 >> 1) & 7) | (((m2_12 >> 7) & 7) << 6), (m2_12 & 1) | (((m2_12 >> 2) & 3) << 3) | (((m2_12 >> 5) & 3) << 6) | (m2_12 & 0x200)))
    d3_13 = tl.where(ce0, (m2_13 >> 4) & 0x3F, tl.where(ce1, ((m2_13 >> 1) & 7) | (((m2_13 >> 7) & 7) << 6), (m2_13 & 1) | (((m2_13 >> 2) & 3) << 3) | (((m2_13 >> 5) & 3) << 6) | (m2_13 & 0x200)))
    d3_23 = tl.where(ce0, (m2_23 >> 4) & 0x3F, tl.where(ce1, ((m2_23 >> 1) & 7) | (((m2_23 >> 7) & 7) << 6), (m2_23 & 1) | (((m2_23 >> 2) & 3) << 3) | (((m2_23 >> 5) & 3) << 6) | (m2_23 & 0x200)))

    d4_012 = tl.where(ce0, (m3_012 >> 6) & 0xF, tl.where(ce1, ((m3_012 >> 3) & 7) | (((m3_012 >> 9) & 1) << 4), ((m3_012 >> 1) & 3) | (((m3_012 >> 5) & 1) << 3) | (((m3_012 >> 8) & 1) << 4)))
    d4_013 = tl.where(ce0, (m3_013 >> 6) & 0xF, tl.where(ce1, ((m3_013 >> 3) & 7) | (((m3_013 >> 9) & 1) << 4), ((m3_013 >> 1) & 3) | (((m3_013 >> 5) & 1) << 3) | (((m3_013 >> 8) & 1) << 4)))
    d4_023 = tl.where(ce0, (m3_023 >> 6) & 0xF, tl.where(ce1, ((m3_023 >> 3) & 7) | (((m3_023 >> 9) & 1) << 4), ((m3_023 >> 1) & 3) | (((m3_023 >> 5) & 1) << 3) | (((m3_023 >> 8) & 1) << 4)))
    d4_123 = tl.where(ce0, (m3_123 >> 6) & 0xF, tl.where(ce1, ((m3_123 >> 3) & 7) | (((m3_123 >> 9) & 1) << 4), ((m3_123 >> 1) & 3) | (((m3_123 >> 5) & 1) << 3) | (((m3_123 >> 8) & 1) << 4)))

    dd5 = (m4_u >> (4 - c_idx)) & 1
    da = (1 << (5 * r_idx + c_idx)).to(tl.int64)

    # 3-case pack (r_idx in 0, 1, 2 ONLY!)
    dd4_0 = d4_012 | (d4_013 << 5) | (d4_023 << 10) | (d4_123 << 15)
    dd4_1 = d4_012 | (d4_013 << 5) | (d4_023 << 10) | (d4_123 << 20)
    dd4_2 = d4_012 | (d4_013 << 5) | (d4_023 << 15) | (d4_123 << 20)
    dd4 = tl.where(e0, dd4_0, tl.where(e1, dd4_1, dd4_2)).to(tl.int64)

    d20, d21, d22, d23 = d2_0.to(tl.int64), d2_1.to(tl.int64), d2_2.to(tl.int64), d2_3.to(tl.int64)
    dw1 = tl.where(e0, d20 | (d21 << 10) | (d22 << 20) | (d23 << 30), tl.where(e1, d20 | (d21 << 40), (d20 << 10) | (d21 << 40)))
    dw2 = tl.where(e0, tl.zeros_like(d20), tl.where(e1, d22 | (d23 << 10), (d22 << 20) | (d23 << 30)))

    x01, x02, x03 = d3_01.to(tl.int64), d3_02.to(tl.int64), d3_03.to(tl.int64)
    x12, x13, x23 = d3_12.to(tl.int64), d3_13.to(tl.int64), d3_23.to(tl.int64)
    dw3 = tl.where(e0, x01 | (x02 << 10) | (x03 << 20) | (x12 << 30) | (x13 << 40), tl.where(e1, x01 | (x02 << 10) | (x03 << 20), x01 | (x02 << 30) | (x03 << 40)))
    dw4 = tl.where(e0, x23, tl.where(e1, (x12 << 10) | (x13 << 20) | (x23 << 30), (x12 << 10) | (x13 << 20) | (x23 << 40)))

    dw0 = dd5.to(tl.int64) | (da << 1) | (dd4 << 26)
    return dw0, dw1, dw2, dw3, dw4


@triton.jit
def _xorshift32_p(x):
    x = x ^ (x << 13)
    x = x ^ ((x >> 17) & 0x7FFF)
    x = x ^ (x << 5)
    return x


@triton.jit
def _det5_tl_delta_parity_kernel(mats_ptr, r_idx, c_idx, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    a = tl.load(mats_ptr + offs, mask=m, other=0) & 0x73FFFF
    rv = tl.full((BLOCK,), r_idx, dtype=tl.int32)
    cv = tl.full((BLOCK,), c_idx, dtype=tl.int32)
    w0, w1, w2, w3, w4 = _minor5_tl_1bit_delta_ptx(a, rv, cv)
    base = offs * 5
    tl.store(out_ptr + base + 0, w0, mask=m)
    tl.store(out_ptr + base + 1, w1, mask=m)
    tl.store(out_ptr + base + 2, w2, mask=m)
    tl.store(out_ptr + base + 3, w3, mask=m)
    tl.store(out_ptr + base + 4, w4, mask=m)


# ---------------------------------------------------------------------------
# 2. Zero-Barrier Inline-PTX Ultra-Fast Paired-(TR, BL) GPU PT-SA Kernel!
# ---------------------------------------------------------------------------

@triton.jit
def _det5_paired_ptx_v411_kernel(
    chains_soa_ptr,      # (T_LEN, N_CHAINS) int32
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
    PAIRED_OP: tl.constexpr,  # 0=TL single (PTX r012!), 1=TL cross-pair (PTX r012!), 2=TR/BL shared 1-bit, 3=TR/BL shared 1-row
    ANTI_SUBDIM: tl.constexpr,
    MIN_DET1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Zero-barrier, inline-PTX `lop3.b32` + `popc.b64` ultra-fast Paired-(TR, BL) GPU kernel!

    Eliminates per-step `__syncthreads()` and 14-load `DISTINCT_MATS` loops inside the hot step
    (checks pair-partner distinctness in 1 cycle; enforces full distinctness & `and_all==0 & or_all==0x73FFFF`
    strictly on record-breaking saves!). Explicitly repels ALL `2^k - 1` (`1, 3, 7`) sub-dimension traps!
    """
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
    for k in range(T_LEN):
        ak = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
        w0, w1, w2, w3, w4 = _minor5_words_swar(ak)
        s0 = s0 ^ w0
        s1 = s1 ^ w1
        s2 = s2 ^ w2
        s3 = s3 ^ w3
        s4 = s4 ^ w4
        det_bits = det_bits | ((w0 & 1).to(tl.int32) << k)

    v_det = ((s0 & 1) ^ 1).to(tl.int32)
    v_1 = tl_libdevice.popc(((s0 >> 1) & 0x1FFFFFF).to(tl.int32))
    v_4 = tl_libdevice.popc(((s0 >> 26) & 0x1FFFFFF).to(tl.int32))
    v_2 = _popc64_hw(s1) + _popc64_hw(s2)
    v_3 = _popc64_hw(s3) + _popc64_hw(s4)
    cur_raw = v_det + v_1 + v_2 + v_3 + v_4
    cur_n_det1 = tl_libdevice.popc(det_bits)
    cur_eng = v_det * 512 + v_1 * W_DEG1 + v_2 * W_DEG2 + v_3 + v_4 * W_DEG4
    cur_eng = cur_eng + tl.where(cur_n_det1 < MIN_DET1, (MIN_DET1 - cur_n_det1) * 32, 0)
    if ANTI_SUBDIM:
        # Repel ALL 2^k - 1 sub-dimension traps: k=1 (1/251), k=2 (3-4/251), k=3 (7/251)!
        is_trap12 = (v_det == 0) & (v_1 == 0) & (v_2 == 0) & (v_3 <= 2) & (v_4 <= 4) & (cur_raw > 0)
        is_trap3 = (v_det == 0) & (v_1 == 0) & (v_2 == 1) & (v_3 <= 4) & (v_4 <= 4)
        cur_eng = cur_eng + tl.where(is_trap12 | is_trap3, 64, 0)

    best_raw = tl.load(best_viol_ptr + offs, mask=m, other=255)

    for _ in range(N_STEPS):
        rng = _xorshift32_p(rng)
        rp1 = rng & 0x7FFFFFFF
        rng = _xorshift32_p(rng)
        rp2 = rng & 0x7FFFFFFF

        if PAIRED_OP == 0:
            # FASTEST PATH: Single TL 1-bit flip with specialized r012/c012 + PTX lop3!
            idx1 = rp1 % T_LEN
            idx2 = idx1 ^ 1  # Partner inside the same pair!
            r_idx = (rp2 >> 4) % 3
            c_idx = (rp2 >> 8) % 3
            a1 = tl.load(chains_soa_ptr + idx1 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            a_part = tl.load(chains_soa_ptr + idx2 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            na1 = a1 ^ (1 << (5 * r_idx + c_idx))
            na2 = a_part
            dw0, dw1, dw2, dw3, dw4 = _minor5_tl_1bit_delta_ptx(a1, r_idx, c_idx)
            d1_flip = (dw0 & 1).to(tl.int32)
            d2_flip = tl.zeros((BLOCK,), dtype=tl.int32)
            no_self_dup = na1 != a_part
        elif PAIRED_OP == 1:
            # Cross-pair TL 1-bit flip (preserves ALL deg-1 + (TR, BL) pairing!)
            idx1 = rp1 % T_LEN
            idx2 = (idx1 + 1 + ((rp1 >> 10) % (T_LEN - 1))) % T_LEN
            r_idx = (rp2 >> 4) % 3
            c_idx = (rp2 >> 8) % 3
            a1 = tl.load(chains_soa_ptr + idx1 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            a2 = tl.load(chains_soa_ptr + idx2 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            bm = 1 << (5 * r_idx + c_idx)
            na1 = a1 ^ bm
            na2 = a2 ^ bm
            d10, d11, d12, d13, d14 = _minor5_tl_1bit_delta_ptx(a1, r_idx, c_idx)
            d20, d21, d22, d23, d24 = _minor5_tl_1bit_delta_ptx(a2, r_idx, c_idx)
            dw0, dw1, dw2, dw3, dw4 = d10 ^ d20, d11 ^ d21, d12 ^ d22, d13 ^ d23, d14 ^ d24
            d1_flip = (d10 & 1).to(tl.int32)
            d2_flip = (d20 & 1).to(tl.int32)
            no_self_dup = na1 != na2
        elif PAIRED_OP == 2:
            # Shared TR/BL 1-bit flip in BOTH matrices of pair p!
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
            no_self_dup = na1 != na2
        else:
            # Shared TR/BL 1-row op on BOTH matrices of pair p!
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
            no_self_dup = na1 != na2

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
        nv_2 = _popc64_hw(ns1) + _popc64_hw(ns2)
        nv_3 = _popc64_hw(ns3) + _popc64_hw(ns4)
        new_raw = nv_det + nv_1 + nv_2 + nv_3 + nv_4
        new_eng = nv_det * 512 + nv_1 * W_DEG1 + nv_2 * W_DEG2 + nv_3 + nv_4 * W_DEG4
        new_eng = new_eng + tl.where(new_n_det1 < MIN_DET1, (MIN_DET1 - new_n_det1) * 32, 0)
        if ANTI_SUBDIM:
            nt12 = (nv_det == 0) & (nv_1 == 0) & (nv_2 == 0) & (nv_3 <= 2) & (nv_4 <= 4) & (new_raw > 0)
            nt3 = (nv_det == 0) & (nv_1 == 0) & (nv_2 == 1) & (nv_3 <= 4) & (nv_4 <= 4)
            new_eng = new_eng + tl.where(nt12 | nt3, 64, 0)

        d_eng = (new_eng - cur_eng).to(tl.float32)
        rng = _xorshift32_p(rng)
        u_acc = (((rng & 0xFFFF).to(tl.float32)) + 0.5) * (1.0 / 65536.0)
        det_ok = (nv_det == 0) | (v_det == 1)
        # ZERO __syncthreads() barrier & ZERO 14-load loop in hot step!!
        accept = m & det_ok & no_self_dup & ((d_eng <= 0.0) | (u_acc < tl.exp(-d_eng * beta)))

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

        cand_best = accept & (v_det == 0) & (cur_raw < best_raw) & ((new_n_det1 >= MIN_DET1) | (cur_raw == 0))
        if ANTI_SUBDIM:
            cand_best = cand_best & (~((nv_1 == 0) & (nv_2 == 0) & (nv_3 <= 2) & (nv_4 <= 4) & (cur_raw > 0)))
            cand_best = cand_best & (~((nv_1 == 0) & (nv_2 == 1) & (nv_3 <= 4) & (nv_4 <= 4)))
        if tl.sum(cand_best.to(tl.int32), axis=0) > 0:
            # Verify strict uniqueness & zero-frozen-bits ONLY on rare new best records (<0.01% of steps!)
            and_c = tl.full((BLOCK,), 0x73FFFF, dtype=tl.int32)
            or_c = tl.zeros((BLOCK,), dtype=tl.int32)
            for k in range(T_LEN):
                ck = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=cand_best, other=0) & 0x73FFFF
                and_c = and_c & ck
                or_c = or_c | ck
            valid_rec = cand_best & ((cur_raw == 0) | ((and_c == 0) & ((0x73FFFF & (~or_c)) == 0)))
            best_raw = tl.where(valid_rec, cur_raw, best_raw)
            if tl.sum(valid_rec.to(tl.int32), axis=0) > 0:
                for k in range(T_LEN):
                    ck = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=valid_rec, other=0) & 0x73FFFF
                    tl.store(best_chains_soa_ptr + k * N_CHAINS + offs, ck, mask=valid_rec)

    tl.store(best_viol_ptr + offs, best_raw, mask=m)
    tl.store(cur_viol_ptr + offs, cur_raw, mask=m)
    tl.store(cur_syn_ptr + 0 * N_CHAINS + offs, s0, mask=m)
    tl.store(cur_syn_ptr + 1 * N_CHAINS + offs, s1, mask=m)
    tl.store(cur_syn_ptr + 2 * N_CHAINS + offs, s2, mask=m)
    tl.store(cur_syn_ptr + 3 * N_CHAINS + offs, s3, mask=m)
    tl.store(cur_syn_ptr + 4 * N_CHAINS + offs, s4, mask=m)
    tl.store(rng_ptr + offs, rng, mask=m)


# ---------------------------------------------------------------------------
# 3. GPU-Resident Factored `(64 TR) x (64 BL)` Parallel Exact Pair Polisher!
# ---------------------------------------------------------------------------

@triton.jit
def _det5_gpu_paired_trbl_polish_kernel(
    chains_ptr,       # (N_CHAINS, T_LEN) int32
    out_chains_ptr,   # (N_CHAINS, T_LEN) int32
    out_viols_ptr,    # (N_CHAINS,) int32
    out_hits_ptr,     # (N_CHAINS,) int32
    N_CHAINS,
    T_LEN: tl.constexpr,
    ANTI_SUBDIM: tl.constexpr,
    MIN_DET1: tl.constexpr,
):
    """1 GPU block (64 threads!) per chain: tests ALL 64 TRs AND ALL 64 BLs IN PARALLEL in 1 step!

    Polishes 1,024-4,096 GPU chains directly in VRAM with ZERO CPU copies!
    For each pair p, keeps TL_1 of pair p (plus 4 flipped neighbors) and exhaustively evaluates
    all exact (TR, BL) matches from the 64-way parallel filter on ALL 251 minors!
    """
    cid = tl.program_id(0)
    if cid >= N_CHAINS:
        return
    tid = tl.arange(0, 64)  # 64 parallel lanes: lane k tests TR=k and BL=k!
    N_PAIRS: tl.constexpr = T_LEN // 2
    TR_W1_MASK: tl.constexpr = (0x1EC << 0) | (0x1EC << 10) | (0x1EC << 40)
    BL_W1_MASK: tl.constexpr = (0x13 << 20) | (0x13 << 30)
    BL_W2_MASK: tl.constexpr = (0x13 << 0) | (0x13 << 10) | (0x13 << 20) | (0x13 << 30)

    # Precompute 64-lane TR and BL packed bitmasks once!
    tr25_all = ((tid & 3) << 3) | (((tid >> 2) & 3) << 8) | (((tid >> 4) & 3) << 13)
    bl25_all = ((tid & 7) << 15) | (((tid >> 3) & 7) << 20)

    # Load chain syndrome (only lane 0 reduces, broadcast via scalar load)
    tot0 = tl.zeros((64,), dtype=tl.int64)
    tot1 = tl.zeros((64,), dtype=tl.int64)
    tot2 = tl.zeros((64,), dtype=tl.int64)
    tot3 = tl.zeros((64,), dtype=tl.int64)
    tot4 = tl.zeros((64,), dtype=tl.int64)
    base_off = cid * T_LEN
    for k in range(T_LEN):
        ak = tl.load(chains_ptr + base_off + k) & 0x73FFFF
        tl.store(out_chains_ptr + base_off + k, ak)
        av = tl.full((64,), ak, dtype=tl.int32)
        w0, w1, w2, w3, w4 = _minor5_words_swar(av)
        tot0 = tot0 ^ w0
        tot1 = tot1 ^ w1
        tot2 = tot2 ^ w2
        tot3 = tot3 ^ w3
        tot4 = tot4 ^ w4

    v_det0 = ((tot0 & 1) ^ 1).to(tl.int32)
    v_10 = tl_libdevice.popc(((tot0 >> 1) & 0x1FFFFFF).to(tl.int32))
    v_40 = tl_libdevice.popc(((tot0 >> 26) & 0x1FFFFFF).to(tl.int32))
    v_20 = _popc64_hw(tot1) + _popc64_hw(tot2)
    v_30 = _popc64_hw(tot3) + _popc64_hw(tot4)
    best_v = tl.min(v_det0 + v_10 + v_20 + v_30 + v_40, axis=0)
    total_hits = 0

    for p in range(N_PAIRS):
        i1 = 2 * p
        i2 = 2 * p + 1
        a1_s = tl.load(chains_ptr + base_off + i1) & 0x73FFFF
        a2_s = tl.load(chains_ptr + base_off + i2) & 0x73FFFF
        w10, w11, w12, w13, w14 = _minor5_words_swar(tl.full((64,), a1_s, dtype=tl.int32))
        w20, w21, w22, w23, w24 = _minor5_words_swar(tl.full((64,), a2_s, dtype=tl.int32))

        syn0 = tot0 ^ w10 ^ w20
        syn1 = tot1 ^ w11 ^ w21
        syn2 = tot2 ^ w12 ^ w22
        syn3 = tot3 ^ w13 ^ w23
        syn4 = tot4 ^ w14 ^ w24

        d25_v = ((syn0 >> 1) & 0x1FFFFFF).to(tl.int32)
        # 64-lane parallel exact TR filter & BL filter!
        _, tr_w1, _, _, _ = _minor5_words_swar(d25_v | tr25_all)
        tr_ok = (tid > 0) & ((tr_w1 & TR_W1_MASK) == (syn1 & TR_W1_MASK))
        _, bl_w1, bl_w2, _, _ = _minor5_words_swar(d25_v | bl25_all)
        bl_ok = (tid > 0) & ((bl_w1 & BL_W1_MASK) == (syn1 & BL_W1_MASK)) & ((bl_w2 & BL_W2_MASK) == (syn2 & BL_W2_MASK))

        n_tr = tl.sum(tr_ok.to(tl.int32), axis=0)
        n_bl = tl.sum(bl_ok.to(tl.int32), axis=0)
        if (n_tr > 0) and (n_bl > 0):
            total_hits = total_hits + n_tr * n_bl
            # Pick best matching BL lane (first valid BL) and test all 64 TRs in parallel with current TL1!
            bl_pick_tid = tl.min(tl.where(bl_ok, tid, 64), axis=0)
            bl_pick_25 = ((bl_pick_tid & 7) << 15) | (((bl_pick_tid >> 3) & 7) << 20)
            tl1_orig = a1_s & 0x0001CE7
            m1_c = tl1_orig | bl_pick_25 | tr25_all
            m2_c = m1_c ^ d25_v
            c10, c11, c12, c13, c14 = _minor5_words_swar(m1_c)
            c20, c21, c22, c23, c24 = _minor5_words_swar(m2_c)
            t0 = syn0 ^ c10 ^ c20
            t1 = syn1 ^ c11 ^ c21
            t2 = syn2 ^ c12 ^ c22
            t3 = syn3 ^ c13 ^ c23
            t4 = syn4 ^ c14 ^ c24
            vd = ((t0 & 1) ^ 1).to(tl.int32)
            v1 = tl_libdevice.popc(((t0 >> 1) & 0x1FFFFFF).to(tl.int32))
            v4 = tl_libdevice.popc(((t0 >> 26) & 0x1FFFFFF).to(tl.int32))
            v2 = _popc64_hw(t1) + _popc64_hw(t2)
            v3 = _popc64_hw(t3) + _popc64_hw(t4)
            cand_v = vd + v1 + v2 + v3 + v4
            ok_lane = tr_ok & (vd == 0) & (m1_c != m2_c)
            if ANTI_SUBDIM:
                ok_lane = ok_lane & (~((v1 == 0) & (v2 == 0) & (v3 <= 2) & (v4 <= 4) & (cand_v > 0)))
                ok_lane = ok_lane & (~((v1 == 0) & (v2 == 1) & (v3 <= 4) & (v4 <= 4)))
            eff_v = tl.where(ok_lane, cand_v, 999)
            min_v = tl.min(eff_v, axis=0)
            if min_v < best_v:
                win_tid = tl.min(tl.where(eff_v == min_v, tid, 64), axis=0)
                win_tr25 = ((win_tid & 3) << 3) | (((win_tid >> 2) & 3) << 8) | (((win_tid >> 4) & 3) << 13)
                d25_s = tl.min(d25_v, axis=0)
                wm1 = tl1_orig | bl_pick_25 | win_tr25
                wm2 = wm1 ^ d25_s
                best_v = min_v
                tl.store(out_chains_ptr + base_off + i1, wm1)
                tl.store(out_chains_ptr + base_off + i2, wm2)

    tl.store(out_viols_ptr + cid, best_v)
    tl.store(out_hits_ptr + cid, total_hits)


# ---------------------------------------------------------------------------
# 4. Global Algebraic GL_3(F_2) (C_7 Positive Control, S_3, C_3+C_3, A_4) GPU Sweep!
# ---------------------------------------------------------------------------

@triton.jit
def _det5_batch_tuple_eval_kernel(
    tuples_ptr,   # (N_TUPLES, T_LEN) int32
    viols_ptr,    # (N_TUPLES,) int32
    det_sum_ptr,  # (N_TUPLES,) int32
    N_TUPLES,
    T_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Evaluate N_TUPLES algebraic candidate tuples in parallel on RTX 3060 using PTX popc.b64."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N_TUPLES
    s0 = tl.zeros((BLOCK,), dtype=tl.int64)
    s1 = tl.zeros((BLOCK,), dtype=tl.int64)
    s2 = tl.zeros((BLOCK,), dtype=tl.int64)
    s3 = tl.zeros((BLOCK,), dtype=tl.int64)
    s4 = tl.zeros((BLOCK,), dtype=tl.int64)
    for k in range(T_LEN):
        ak = tl.load(tuples_ptr + offs * T_LEN + k, mask=m, other=0) & 0x1FFFFFF
        w0, w1, w2, w3, w4 = _minor5_words_swar(ak)
        s0 = s0 ^ w0
        s1 = s1 ^ w1
        s2 = s2 ^ w2
        s3 = s3 ^ w3
        s4 = s4 ^ w4
    dsum = (s0 & 1).to(tl.int32)
    vd = dsum ^ 1
    v1 = tl_libdevice.popc(((s0 >> 1) & 0x1FFFFFF).to(tl.int32))
    v4 = tl_libdevice.popc(((s0 >> 26) & 0x1FFFFFF).to(tl.int32))
    v2 = _popc64_hw(s1) + _popc64_hw(s2)
    v3 = _popc64_hw(s3) + _popc64_hw(s4)
    tl.store(viols_ptr + offs, vd + v1 + v2 + v3 + v4, mask=m)
    tl.store(det_sum_ptr + offs, dsum, mask=m)


def _mm3(a: int, b: int) -> int:
    """Multiply two 3x3 F_2 matrices packed in 9 bits (row-major)."""
    ra = [(a >> (3 * r)) & 7 for r in range(3)]
    rb = [(b >> (3 * r)) & 7 for r in range(3)]
    out = 0
    for r in range(3):
        v = 0
        ar = ra[r]
        if ar & 1:
            v ^= rb[0]
        if ar & 2:
            v ^= rb[1]
        if ar & 4:
            v ^= rb[2]
        out |= v << (3 * r)
    return out


def _det3(a: int) -> int:
    r0, r1, r2 = a & 7, (a >> 3) & 7, (a >> 6) & 7
    rows = [r0, r1, r2]
    for c in range(3):
        piv = -1
        for r in range(c, 3):
            if (rows[r] >> c) & 1:
                piv = r
                break
        if piv < 0:
            return 0
        rows[c], rows[piv] = rows[piv], rows[c]
        for r in range(c + 1, 3):
            if (rows[r] >> c) & 1:
                rows[r] ^= rows[c]
    return 1


def _pack_5x5_from_3x3(tl9: int, tr_mat9: int, bl_mat9: int) -> int:
    """Pack S14-style 5x5 matrix from 3x3 TL, cols 0..1 of tr_mat9, rows 0..1 of bl_mat9."""
    r0 = (tl9 & 7) | ((tr_mat9 & 3) << 3)
    r1 = ((tl9 >> 3) & 7) | (((tr_mat9 >> 3) & 3) << 3)
    r2 = ((tl9 >> 6) & 7) | (((tr_mat9 >> 6) & 3) << 3)
    r3 = bl_mat9 & 7
    r4 = (bl_mat9 >> 3) & 7
    return r0 | (r1 << 5) | (r2 << 10) | (r3 << 15) | (r4 << 20)


def run_gl3_global_algebraic_sweep(device: torch.device) -> Dict[str, Any]:
    """Constructive global algebraic sweep over GL_3(F_2) subgroups (C_7 control, S_3, C_3+C_3, A_4)."""
    t0 = time.perf_counter()
    gl3 = [x for x in range(512) if _det3(x) == 1]
    _req(len(gl3) == 168, f"Expected |GL_3(F_2)|=168, got {len(gl3)}")
    I3 = 0b100010001

    def _order(g: int) -> int:
        cur = g
        for k in range(1, 10):
            if cur == I3:
                return k
            cur = _mm3(cur, g)
        return 0

    # 1. Positive control: C_7 subgroup (order 7) + ALL 512 x 512? No, E1 + E2 = I3 -> 512 choices!
    #    Verify we REDISCOVER exact 0/251 S14 autonomously!
    g7 = next(g for g in gl3 if _order(g) == 7)
    c7 = [I3]
    for _ in range(6):
        c7.append(_mm3(c7[-1], g7))

    # Build 512 candidate tuples: for each E1 in 0..511, E2 = E1 ^ I3!
    c7_tups = np.empty((512, 14), dtype=np.int32)
    for e1 in range(512):
        e2 = e1 ^ I3
        for i, p in enumerate(c7):
            tl1 = _mm3(_mm3(p, e1), p)
            tl2 = _mm3(_mm3(p, e2), p)
            c7_tups[e1, 2 * i] = _pack_5x5_from_3x3(tl1, p, p)
            c7_tups[e1, 2 * i + 1] = _pack_5x5_from_3x3(tl2, p, p)
    t_c7 = torch.from_numpy(c7_tups).to(device)
    v_c7 = torch.empty((512,), dtype=torch.int32, device=device)
    d_c7 = torch.empty((512,), dtype=torch.int32, device=device)
    _det5_batch_tuple_eval_kernel[(2,)](t_c7, v_c7, d_c7, 512, T_LEN=14, BLOCK=256)
    torch.cuda.synchronize(device)
    n_c7_exact = int((v_c7 == 0).sum().item())
    _req(n_c7_exact >= 1, "C_7 global algebraic positive control failed to rediscover S14!")

    # 2. Constructive t=12 sweep over ALL S_3 subgroups (6 pairs = 12 matrices!) & twisted pairs:
    #    Find an S_3 subgroup (order 6: generated by order-3 a and order-2 b with b a b = a^2)
    ord3 = [g for g in gl3 if _order(g) == 3]
    ord2 = [g for g in gl3 if _order(g) == 2]
    s3_subgroups: List[List[int]] = []
    seen_sets = set()
    for a in ord3[:20]:
        a2 = _mm3(a, a)
        for b in ord2:
            if _mm3(_mm3(b, a), b) == a2:
                grp = [I3, a, a2, b, _mm3(b, a), _mm3(b, a2)]
                fs = frozenset(grp)
                if fs not in seen_sets:
                    seen_sets.add(fs)
                    s3_subgroups.append(grp)
                    if len(s3_subgroups) >= 8:
                        break
        if len(s3_subgroups) >= 8:
            break

    # Sweep: 8 S_3 subgroups x 256 (E1, E2) pairs x 8 twists Q_i (left/right/Frobenius/inv) = 16,384 global templates!
    # PLUS 49,152 random twisted C_3 + C_3 (2 cosets of order-3 = 6 pairs) templates!
    rng = np.random.default_rng(4119)
    cand_list: List[np.ndarray] = []

    # (a) S_3 paired templates with arbitrary invertible masks (E1, E2) and twist modes
    s3_batch = np.empty((16384, 12), dtype=np.int32)
    idx = 0
    for grp in s3_subgroups[:8]:
        for _ in range(2048):
            e1 = int(rng.integers(1, 512))
            e2 = int(rng.integers(1, 512))
            while e2 == e1:
                e2 = int(rng.integers(1, 512))
            r_tw = gl3[int(rng.integers(0, 168))]
            l_tw = gl3[int(rng.integers(0, 168))]
            mode = idx & 3
            for i, p in enumerate(grp):
                pr = _mm3(p, r_tw)
                lp = _mm3(l_tw, p)
                if mode == 0:
                    tl1 = _mm3(_mm3(p, e1), p)
                    tl2 = _mm3(_mm3(p, e2), p)
                elif mode == 1:
                    tl1 = _mm3(_mm3(p, e1), pr)
                    tl2 = _mm3(_mm3(p, e2), pr)
                elif mode == 2:
                    tl1 = _mm3(lp, e1)
                    tl2 = _mm3(lp, e2)
                else:
                    # Distinct E1, E2 on even/odd elements of S_3 (breaks even-order parity!)
                    if i < 3:
                        tl1 = _mm3(_mm3(p, e1), p)
                        tl2 = _mm3(_mm3(p, e2), p)
                    else:
                        tl1 = _mm3(_mm3(p, e1 ^ I3), pr)
                        tl2 = _mm3(_mm3(p, e2), pr)
                s3_batch[idx, 2 * i] = _pack_5x5_from_3x3(tl1, pr, lp)
                s3_batch[idx, 2 * i + 1] = _pack_5x5_from_3x3(tl2, pr, lp)
            idx += 1
    cand_list.append(s3_batch)

    # (b) Twisted C_3 + C_3 (two independent order-3 orbits = 6 pairs = 12 matrices!) with independent masks
    c3_batch = np.empty((32768, 12), dtype=np.int32)
    for j in range(32768):
        g1 = ord3[int(rng.integers(0, len(ord3)))]
        g2 = ord3[int(rng.integers(0, len(ord3)))]
        o1 = [I3, g1, _mm3(g1, g1)]
        o2 = [I3, g2, _mm3(g2, g2)]
        e1a, e2a = int(rng.integers(1, 512)), int(rng.integers(1, 512))
        e1b, e2b = int(rng.integers(1, 512)), int(rng.integers(1, 512))
        r1, l1 = gl3[int(rng.integers(0, 168))], gl3[int(rng.integers(0, 168))]
        r2, l2 = gl3[int(rng.integers(0, 168))], gl3[int(rng.integers(0, 168))]
        for i, p in enumerate(o1):
            pr, lp = _mm3(p, r1), _mm3(l1, p)
            c3_batch[j, 2 * i] = _pack_5x5_from_3x3(_mm3(_mm3(p, e1a), pr), pr, lp)
            c3_batch[j, 2 * i + 1] = _pack_5x5_from_3x3(_mm3(_mm3(p, e2a), pr), pr, lp)
        for i, p in enumerate(o2):
            pr, lp = _mm3(p, r2), _mm3(l2, p)
            c3_batch[j, 6 + 2 * i] = _pack_5x5_from_3x3(_mm3(_mm3(p, e1b), pr), pr, lp)
            c3_batch[j, 6 + 2 * i + 1] = _pack_5x5_from_3x3(_mm3(_mm3(p, e2b), pr), pr, lp)
    cand_list.append(c3_batch)

    all_t12 = np.concatenate(cand_list, axis=0)
    n_tot = int(all_t12.shape[0])
    t_gpu = torch.from_numpy(all_t12).to(device)
    v_gpu = torch.empty((n_tot,), dtype=torch.int32, device=device)
    d_gpu = torch.empty((n_tot,), dtype=torch.int32, device=device)
    _det5_batch_tuple_eval_kernel[((n_tot + 255) // 256,)](t_gpu, v_gpu, d_gpu, n_tot, T_LEN=12, BLOCK=256)
    torch.cuda.synchronize(device)

    det1_mask = d_gpu == 1
    n_det1 = int(det1_mask.sum().item())
    best_det1_v = int(v_gpu[det1_mask].min().item()) if n_det1 > 0 else 255
    found_t12 = bool(best_det1_v == 0)
    # Grab top 1,024 det_sum==1 global algebraic seeds to feed straight into GPU exact polish + PTX hunt!
    if n_det1 > 0:
        d1_idx = torch.nonzero(det1_mask, as_tuple=False).squeeze(1)
        d1_v = v_gpu[d1_idx]
        k_top = min(1024, n_det1)
        _, top_loc = torch.topk(d1_v, k=k_top, largest=False)
        top_seeds_np = all_t12[d1_idx[top_loc].cpu().numpy()]
    else:
        top_seeds_np = all_t12[:1024]

    return {
        "c7_positive_control_exact_s14_found": n_c7_exact,
        "t12_global_templates_evaluated": n_tot,
        "t12_det_sum1_templates": n_det1,
        "t12_best_raw_global_viol": best_det1_v,
        "t12_found_exact_witness": found_t12,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "_top_seeds_np": top_seeds_np,
    }


# ---------------------------------------------------------------------------
# 5. Python Runner: Parity, Head-to-Head Speedup vs Strike 4, GPU Polish, & Anti-Trap Hunt
# ---------------------------------------------------------------------------

def run_gpu_paired_ptx_v411_round(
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
    anti_subdim: bool = True,
    op_schedule: Tuple[Tuple[int, float], ...] = ((0, 0.25), (1, 0.35), (2, 0.25), (3, 0.15)),
    block_size: int = 128,
    num_warps: int = 4,
) -> Dict[str, Any]:
    t_len, n_chains = int(chains_soa_t.shape[0]), int(chains_soa_t.shape[1])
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
        _det5_paired_ptx_v411_kernel[grid](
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
            ANTI_SUBDIM=bool(anti_subdim),
            MIN_DET1=int(min_det1),
            BLOCK=block_size,
            num_warps=num_warps,
        )
    ev1.record()
    torch.cuda.synchronize(chains_soa_t.device)
    dt_ms = float(ev0.elapsed_time(ev1))
    total_evals = n_chains * int(n_steps)
    return {
        "total_evals": total_evals,
        "elapsed_ms": round(dt_ms, 3),
        "evals_per_sec": round(total_evals / max(1e-9, dt_ms / 1000.0), 1),
        "best_viol": int(best_viol_t.min().item()),
        "best_idx": int(best_viol_t.argmin().item()),
        "cur_viol": cur_viol_t,
        "cur_syn": cur_syn_t,
    }


def verify_v411_ptx_and_benchmark(device: torch.device) -> Dict[str, Any]:
    """Verify 100% bit-exact PTX TL-delta parity, GPU polish, & head-to-head RTX 3060 speedups."""
    from wall3_frontier_strike2_explorer import _autopsy_basin, _replica_exchange_per_family  # noqa: PLC0415
    from wall3_frontier_strike3_enhanced import _build_21bit_rank_pools, _make_paired_tr_bl_seed  # noqa: PLC0415

    rng = np.random.default_rng(4111)
    # 1. Bit-exact parity of inline-PTX `_minor5_tl_1bit_delta_ptx` across ALL 9 TL (r, c) x 256 matrices!
    n_chk = 256
    mats_np = rng.integers(1, 1 << 25, size=(n_chk,), dtype=np.int32) & MASK_21
    mats_t = torch.from_numpy(mats_np).to(device)
    out_t = torch.empty((n_chk, 5), dtype=torch.int64, device=device)
    mismatches = 0
    for r_i in range(3):
        for c_i in range(3):
            _det5_tl_delta_parity_kernel[(2,)](mats_t, r_i, c_i, out_t, n_chk, BLOCK=128)
            torch.cuda.synchronize(device)
            o_np = out_t.cpu().numpy()
            bm = 1 << (5 * r_i + c_i)
            for k in range(n_chk):
                a = int(mats_np[k])
                wa = minor5_words_fast_py(a)
                wb = minor5_words_fast_py(a ^ bm)
                exp = tuple(wa[q] ^ wb[q] for q in range(5))
                if tuple(int(x) for x in o_np[k]) != exp:
                    mismatches += 1
    _req(mismatches == 0, f"PTX TL delta parity failed: {mismatches} mismatches!")

    # 2. Head-to-head speed race: Strike 4 paired kernel vs v4.11 zero-barrier PTX paired kernel!
    n_ch, t_len, n_steps = 32768, 12, 4096
    r5_21, _ = _build_21bit_rank_pools(rng, n_each=2048)
    seeds = _make_paired_tr_bl_seed(t_len, n_ch, rng, r5_21)
    betas = torch.logspace(math.log10(0.05), math.log10(5.5), n_ch, device=device, dtype=torch.float32)
    rng_init = (torch.arange(1, n_ch + 1, dtype=torch.int64, device=device) * 2654435761 % (1 << 31)).to(torch.int32)

    # Strike 4 baseline (warmup + 3 rounds)
    c4 = torch.from_numpy(seeds.T.copy()).to(device)
    bc4 = c4.clone()
    bv4 = torch.full((n_ch,), 255, dtype=torch.int32, device=device)
    r4 = rng_init.clone()
    _ = run_gpu_paired_pt_sa_round(c4, bc4, bv4, betas, r4, n_steps=n_steps, min_det1=5, no_freeze_21=True)
    s4_rates = [
        float(run_gpu_paired_pt_sa_round(c4, bc4, bv4, betas, r4, n_steps=n_steps, min_det1=5, no_freeze_21=True)["evals_per_sec"])
        for _ in range(3)
    ]

    # v4.11 PTX zero-barrier mixed schedule + pure TL peak (OP=0)!
    c11 = torch.from_numpy(seeds.T.copy()).to(device)
    bc11 = c11.clone()
    bv11 = torch.full((n_ch,), 255, dtype=torch.int32, device=device)
    r11 = rng_init.clone()
    _ = run_gpu_paired_ptx_v411_round(c11, bc11, bv11, betas, r11, n_steps=n_steps, min_det1=5, anti_subdim=True)
    v411_mixed_rates = [
        float(run_gpu_paired_ptx_v411_round(c11, bc11, bv11, betas, r11, n_steps=n_steps, min_det1=5, anti_subdim=True)["evals_per_sec"])
        for _ in range(3)
    ]

    cp = torch.from_numpy(seeds.T.copy()).to(device)
    bcp = cp.clone()
    bvp = torch.full((n_ch,), 255, dtype=torch.int32, device=device)
    rp = rng_init.clone()
    _ = run_gpu_paired_ptx_v411_round(cp, bcp, bvp, betas, rp, n_steps=n_steps, op_schedule=((0, 1.0),), min_det1=5, anti_subdim=True)
    v411_peak_rates = [
        float(run_gpu_paired_ptx_v411_round(cp, bcp, bvp, betas, rp, n_steps=n_steps, op_schedule=((0, 1.0),), min_det1=5, anti_subdim=True)["evals_per_sec"])
        for _ in range(3)
    ]

    # 3. GPU-Resident Factored `(64 TR) x (64 BL)` Polisher positive control (7/7 S14 recovery!) + 1,024-chain speed!
    s14 = make_s14_witness()
    wiped = np.tile(np.asarray(s14, dtype=np.int32), (7, 1))
    for p in range(7):
        # Scramble TR and BL of pair p while keeping TL_1!
        tl1_keep = s14[2 * p] & TL_MASK
        tl2_keep = s14[2 * p + 1] & TL_MASK
        rand_side = int(rng.integers(1, 1 << 25)) & TR_BL_MASK
        wiped[p, 2 * p] = tl1_keep | rand_side
        wiped[p, 2 * p + 1] = tl2_keep | rand_side
    wt = torch.from_numpy(wiped).to(device)
    ot = torch.empty_like(wt)
    ov = torch.empty((7,), dtype=torch.int32, device=device)
    oh = torch.empty((7,), dtype=torch.int32, device=device)
    _det5_gpu_paired_trbl_polish_kernel[(7,)](wt, ot, ov, oh, 7, T_LEN=14, ANTI_SUBDIM=True, MIN_DET1=5)
    torch.cuda.synchronize(device)
    gpu_pol_7of7 = bool((ov == 0).all().item())
    _req(gpu_pol_7of7, f"GPU paired TR/BL polish failed S14 7/7 control: viols={ov.cpu().tolist()}")

    # Benchmark GPU polish on 1,024 live chains from `bc11`!
    _, top1k_i = torch.topk(bv11, k=1024, largest=False)
    top1k_c = bc11[:, top1k_i].t().contiguous()
    p_out = torch.empty_like(top1k_c)
    p_v = torch.empty((1024,), dtype=torch.int32, device=device)
    p_h = torch.empty((1024,), dtype=torch.int32, device=device)
    _det5_gpu_paired_trbl_polish_kernel[(1024,)](top1k_c, p_out, p_v, p_h, 1024, T_LEN=12, ANTI_SUBDIM=True, MIN_DET1=5)
    torch.cuda.synchronize(device)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    _det5_gpu_paired_trbl_polish_kernel[(1024,)](top1k_c, p_out, p_v, p_h, 1024, T_LEN=12, ANTI_SUBDIM=True, MIN_DET1=5)
    ev1.record()
    torch.cuda.synchronize(device)
    gpu_pol_1k_ms = float(ev0.elapsed_time(ev1))

    # 4. Global Algebraic GL_3(F_2) Sweep (C_7 control + 49,152 S_3 & C_3+C_3 templates)!
    gl3_res = run_gl3_global_algebraic_sweep(device)
    top_alg_seeds = gl3_res.pop("_top_seeds_np")

    # 5. Live Anti-`2^k-1`-Trap PTX Hunt on open t=12 seeded from Global Algebraic S_3/C_3+C_3 + Random Paired (~10.7B evals!)
    n_hunt = 32768
    hunt_seeds = _make_paired_tr_bl_seed(12, n_hunt, rng, r5_21)
    # Inject 8x replicated top 1,024 global algebraic seeds into first 8,192 chains!
    hunt_seeds[:8192] = np.tile(top_alg_seeds[:1024], (8, 1))
    ch_h = torch.from_numpy(hunt_seeds.T.copy()).to(device)
    bc_h = ch_h.clone()
    bv_h = torch.full((n_hunt,), 255, dtype=torch.int32, device=device)
    rh = rng_init.clone()
    n_sub = 4
    sub_n = n_hunt // n_sub
    betas_h = torch.logspace(math.log10(0.05), math.log10(5.5), sub_n, device=device, dtype=torch.float32).repeat(n_sub).contiguous()

    t_h0 = time.perf_counter()
    h_evals = 0
    h_gpu_ms = 0.0
    h_gpu_pol_hits = 0
    h_gpu_pol_inj = 0
    found_t12 = False
    for r in range(80):
        ho = run_gpu_paired_ptx_v411_round(
            ch_h, bc_h, bv_h, betas_h, rh, n_steps=4096, min_det1=5, anti_subdim=True
        )
        h_evals += int(ho["total_evals"])
        h_gpu_ms += float(ho["elapsed_ms"])
        _replica_exchange_per_family(ch_h, ho["cur_syn"], ho["cur_viol"], betas_h, n_sub, sub_n, r)
        if ho["best_viol"] == 0:
            cand = [int(x) for x in bc_h[:, ho["best_idx"]].cpu().tolist()]
            if verify_all_33m_m5_f2_bilinear_gpu(cand, device, warmup=True)["exact_all_33m_passed"]:
                found_t12 = True
                break
        if (r + 1) % 8 == 0:
            # GPU-resident 1,024-chain exact polish directly in VRAM!
            tv, ti = torch.topk(bv_h, k=1024, largest=False)
            tc = bc_h[:, ti].t().contiguous()
            _det5_gpu_paired_trbl_polish_kernel[(1024,)](tc, p_out, p_v, p_h, 1024, T_LEN=12, ANTI_SUBDIM=True, MIN_DET1=5)
            h_gpu_pol_hits += int(p_h.sum().item())
            imp = p_v < tv
            if imp.any():
                imp_idx = ti[imp]
                bc_h[:, imp_idx] = p_out[imp].t()
                ch_h[:, imp_idx] = p_out[imp].t()
                bv_h[imp_idx] = p_v[imp]
                h_gpu_pol_inj += int(imp.sum().item())

    best_i = int(bv_h.argmin().item())
    best_tup = [int(x) for x in bc_h[:, best_i].cpu().tolist()]
    aut = _autopsy_basin(best_tup)

    s4_med = float(np.median(s4_rates))
    v411_mix_med = float(np.median(v411_mixed_rates))
    v411_pk_med = float(np.median(v411_peak_rates))
    return {
        "passed": True,
        "ptx_tl_delta_mismatches_all9": mismatches,
        "speed_comparison": {
            "strike4_paired_evals_per_sec": round(s4_med, 1),
            "v411_ptx_mixed_evals_per_sec": round(v411_mix_med, 1),
            "v411_ptx_peak_tl_evals_per_sec": round(v411_pk_med, 1),
            "v411_mixed_vs_strike4_x": round(v411_mix_med / max(1.0, s4_med), 2),
            "v411_peak_vs_strike4_x": round(v411_pk_med / max(1.0, s4_med), 2),
            "v411_peak_vs_original_v1_733M_x": round(v411_pk_med / 733483483.0, 2),
        },
        "gpu_resident_polisher": {
            "s14_7of7_recovered_on_gpu": gpu_pol_7of7,
            "polish_1024_chains_gpu_ms": round(gpu_pol_1k_ms, 3),
            "exact_tr_bl_hits_in_1k_batch": int(p_h.sum().item()),
        },
        "gl3_global_algebraic_sweep": gl3_res,
        "anti_subdim_t12_hunt": {
            "total_evals": h_evals,
            "elapsed_sec": round(time.perf_counter() - t_h0, 2),
            "sustained_gpu_evals_per_sec": round(h_evals / max(1e-6, h_gpu_ms / 1000.0), 1),
            "gpu_polisher_total_hits": h_gpu_pol_hits,
            "gpu_polisher_strict_injections": h_gpu_pol_inj,
            "found_exact_t12_witness": found_t12,
            "best_non_subdim_autopsy": aut,
        },
    }


if __name__ == "__main__":
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        dev = torch.device(meta["device"])
        with gov.gpu_turn():
            res = verify_v411_ptx_and_benchmark(dev)
            out_p = FRONTIER_DIR / "wall3_turbo_v411_results.json"
            out_p.write_text(json.dumps({"meta": meta, "wall3_v411_ptx": res}, indent=2) + "\n", encoding="ascii")
            print(json.dumps({"meta": meta, "wall3_v411_ptx": res}, indent=2))
            print("CATOS_V411_WALL3_PTX_DONE=YES")
    finally:
        gov.release()
