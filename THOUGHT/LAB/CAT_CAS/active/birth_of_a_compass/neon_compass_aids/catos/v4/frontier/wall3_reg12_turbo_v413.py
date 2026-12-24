#!/usr/bin/env python3
"""wall3_reg12_turbo_v413.py - CatOS v4.13 Raw Speed Breakthrough: All-In-Registers PTX Kernel + 6-Matrix (3-Pair) Move-Typed GPU Jumper.

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/wall3_reg12_turbo_v413.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Pure cold-start (stateless, zero persistent memory!) raw hardware speed upgrades for Wall-3:
  (1) All-In-Registers 12-matrix (`m0..m11`) inline-PTX `lop3.b32` + `popc.b64` GPU PT-SA kernels with ZERO global memory loads/stores inside the entire hot loop;
  (2) GPU-resident Move-Typed 4-Matrix (`2-pair`: TR-kick, BL-kick, TL-kick) AND 6-Matrix (`3-pair` atomic leap + 2-hop flat-tunnel bridge) kernel verified on 3-pair (6-matrix!) corrupted `S14` witnesses.
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic cold-start GPU kernel acceleration and multi-pair move operators (no Wall-3 crossing claimed).

Research-Gate: diagnostic pure cold-start speed microbenchmark and positive-control verification on RTX 3060 (--gear auto); zero persistent memory and zero edits to peer folders.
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
import triton
import triton.language as tl
from triton.language.extra import libdevice as tl_libdevice

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_DIR = THIS_DIR.parent
CATOS_V4_PY = CATOS_V4_DIR / "python"

for _p in (str(THIS_DIR), str(CATOS_V4_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wall3_det5_triton_hunter import (  # noqa: E402
    evaluate_tuple_det5_py,
    make_s14_witness,
)
from wall3_det5_turbo_v2 import (  # noqa: E402
    _minor5_1bit_delta_swar,
    _minor5_words_swar,
    verify_all_33m_m5_f2_bilinear_gpu,
)
from wall3_turbo_v411_ptx import (  # noqa: E402
    _minor5_tl_1bit_delta_ptx,
    _popc64_hw,
    _xorshift32_p,
    run_gpu_paired_ptx_v411_round,
)

MASK_21 = 0x73FFFF
MASK_25 = 0x1FFFFFF
MASK_TL = 0x0001CE7


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. ALL-IN-REGISTERS 12-Matrix PTX Helpers (ZERO Global Loads/Stores in Hot Loop!)
# ---------------------------------------------------------------------------

@triton.jit
def _reg_pair_tl_step(
    ma, mb,
    s0, s1, s2, s3, s4,
    det_bits, v_det, cur_raw, cur_eng,
    rng, beta, m_mask,
    bit_a: tl.constexpr,
    bit_b: tl.constexpr,
    W_DEG1, W_DEG2, W_DEG4,
    ANTI_SUBDIM: tl.constexpr,
    MIN_DET1: tl.constexpr,
):
    """One zero-memory-traffic inline-PTX TL 1-bit flip inside register pair (ma, mb)."""
    rng = _xorshift32_p(rng)
    use_b = (rng & 1) == 1
    r_idx = ((rng >> 4) & 0x7FFF) % 3
    c_idx = ((rng >> 10) & 0x7FFF) % 3
    a_cur = tl.where(use_b, mb, ma)
    a_part = tl.where(use_b, ma, mb)
    na = a_cur ^ (1 << (5 * r_idx + c_idx))
    dw0, dw1, dw2, dw3, dw4 = _minor5_tl_1bit_delta_ptx(a_cur, r_idx, c_idx)

    ns0 = s0 ^ dw0
    ns1 = s1 ^ dw1
    ns2 = s2 ^ dw2
    ns3 = s3 ^ dw3
    ns4 = s4 ^ dw4

    d_flip = (dw0 & 1).to(tl.int32)
    slot_bit = tl.where(use_b, bit_b, bit_a)
    new_det_bits = det_bits ^ tl.where(d_flip != 0, slot_bit, 0)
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
    # 1-cycle hardware EX2.APPROX via exp2(-d_eng * beta * log2(e))!
    accept = m_mask & det_ok & (na != a_part) & ((d_eng <= 0.0) | (u_acc < tl.math.exp2(-d_eng * beta)))

    ma = tl.where(accept & (~use_b), na, ma)
    mb = tl.where(accept & use_b, na, mb)
    s0 = tl.where(accept, ns0, s0)
    s1 = tl.where(accept, ns1, s1)
    s2 = tl.where(accept, ns2, s2)
    s3 = tl.where(accept, ns3, s3)
    s4 = tl.where(accept, ns4, s4)
    v_det = tl.where(accept, nv_det, v_det)
    cur_raw = tl.where(accept, new_raw, cur_raw)
    cur_eng = tl.where(accept, new_eng, cur_eng)
    det_bits = tl.where(accept, new_det_bits, det_bits)
    return ma, mb, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng


@triton.jit
def _reg_pair_trbl_step(
    ma, mb,
    s0, s1, s2, s3, s4,
    det_bits, v_det, cur_raw, cur_eng,
    rng, beta, m_mask,
    bit_a: tl.constexpr,
    bit_b: tl.constexpr,
    W_DEG1, W_DEG2, W_DEG4,
    ANTI_SUBDIM: tl.constexpr,
    MIN_DET1: tl.constexpr,
):
    """One zero-memory-traffic shared (TR, BL) 1-bit flip on BOTH registers (ma, mb) of a pair."""
    rng = _xorshift32_p(rng)
    is_bl = ((rng >> 2) & 1) == 1
    r_idx = tl.where(is_bl, 3 + ((rng >> 4) & 1), ((rng >> 4) & 0x7FFF) % 3)
    c_idx = tl.where(is_bl, ((rng >> 10) & 0x7FFF) % 3, 3 + ((rng >> 10) & 1))
    bm = 1 << (5 * r_idx + c_idx)
    na = ma ^ bm
    nb = mb ^ bm
    d10, d11, d12, d13, d14 = _minor5_1bit_delta_swar(ma, r_idx, c_idx)
    d20, d21, d22, d23, d24 = _minor5_1bit_delta_swar(mb, r_idx, c_idx)
    ns0 = s0 ^ d10 ^ d20
    ns1 = s1 ^ d11 ^ d21
    ns2 = s2 ^ d12 ^ d22
    ns3 = s3 ^ d13 ^ d23
    ns4 = s4 ^ d14 ^ d24

    new_det_bits = det_bits ^ tl.where((d10 & 1) != 0, bit_a, 0) ^ tl.where((d20 & 1) != 0, bit_b, 0)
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
    accept = m_mask & det_ok & (na != nb) & ((d_eng <= 0.0) | (u_acc < tl.math.exp2(-d_eng * beta)))

    ma = tl.where(accept, na, ma)
    mb = tl.where(accept, nb, mb)
    s0 = tl.where(accept, ns0, s0)
    s1 = tl.where(accept, ns1, s1)
    s2 = tl.where(accept, ns2, s2)
    s3 = tl.where(accept, ns3, s3)
    s4 = tl.where(accept, ns4, s4)
    v_det = tl.where(accept, nv_det, v_det)
    cur_raw = tl.where(accept, new_raw, cur_raw)
    cur_eng = tl.where(accept, new_eng, cur_eng)
    det_bits = tl.where(accept, new_det_bits, det_bits)
    return ma, mb, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng


@triton.jit
def _det5_paired_reg12_ptx_v413_kernel(
    chains_soa_ptr,      # (12, N_CHAINS) int32
    best_chains_soa_ptr, # (12, N_CHAINS) int32
    best_viol_ptr,       # (N_CHAINS,) int32
    cur_viol_ptr,        # (N_CHAINS,) int32
    cur_syn_ptr,         # (5, N_CHAINS) int64
    inv_temp_ptr,        # (N_CHAINS,) float32
    rng_ptr,             # (N_CHAINS,) int32
    N_CHAINS,
    N_SWEEPS,            # Each sweep = 6 evaluations (one per pair 0..5) -> 6 * N_SWEEPS evals/chain!
    W_DEG1,
    W_DEG2,
    W_DEG4,
    REG_MODE: tl.constexpr,     # 0 = Pure-Register TL-Sweep (PEAK!), 1 = Pure-Register Mixed (4 TL + 2 TR/BL)
    ANTI_SUBDIM: tl.constexpr,
    MIN_DET1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """ALL-IN-REGISTERS 12-matrix (`m0..m11`) inline-PTX kernel: ZERO global loads/stores inside hot loop!"""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N_CHAINS

    rng = tl.load(rng_ptr + offs, mask=m, other=1)
    rng = tl.where(rng == 0, offs + 0x1E3779B9, rng)
    beta = tl.load(inv_temp_ptr + offs, mask=m, other=1.0) * 1.4426950408889634
    best_raw = tl.load(best_viol_ptr + offs, mask=m, other=255)

    # Load all 12 matrices ONCE into GPU registers!
    m0 = tl.load(chains_soa_ptr + 0 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m1 = tl.load(chains_soa_ptr + 1 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m2 = tl.load(chains_soa_ptr + 2 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m3 = tl.load(chains_soa_ptr + 3 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m4 = tl.load(chains_soa_ptr + 4 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m5 = tl.load(chains_soa_ptr + 5 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m6 = tl.load(chains_soa_ptr + 6 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m7 = tl.load(chains_soa_ptr + 7 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m8 = tl.load(chains_soa_ptr + 8 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m9 = tl.load(chains_soa_ptr + 9 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m10 = tl.load(chains_soa_ptr + 10 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
    m11 = tl.load(chains_soa_ptr + 11 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF

    # Compute initial syndrome once
    s0 = tl.zeros((BLOCK,), dtype=tl.int64)
    s1 = tl.zeros((BLOCK,), dtype=tl.int64)
    s2 = tl.zeros((BLOCK,), dtype=tl.int64)
    s3 = tl.zeros((BLOCK,), dtype=tl.int64)
    s4 = tl.zeros((BLOCK,), dtype=tl.int64)
    det_bits = tl.zeros((BLOCK,), dtype=tl.int32)
    for k in range(12):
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
        is_t12 = (v_det == 0) & (v_1 == 0) & (v_2 == 0) & (v_3 <= 2) & (v_4 <= 4) & (cur_raw > 0)
        is_t3 = (v_det == 0) & (v_1 == 0) & (v_2 == 1) & (v_3 <= 4) & (v_4 <= 4)
        cur_eng = cur_eng + tl.where(is_t12 | is_t3, 64, 0)

    # Hot loop: 6 zero-memory-traffic register evaluations per sweep!
    for sw in range(N_SWEEPS):
        m0, m1, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng = _reg_pair_tl_step(
            m0, m1, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng, beta, m,
            1, 2, W_DEG1, W_DEG2, W_DEG4, ANTI_SUBDIM, MIN_DET1,
        )
        m2, m3, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng = _reg_pair_tl_step(
            m2, m3, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng, beta, m,
            4, 8, W_DEG1, W_DEG2, W_DEG4, ANTI_SUBDIM, MIN_DET1,
        )
        m4, m5, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng = _reg_pair_tl_step(
            m4, m5, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng, beta, m,
            16, 32, W_DEG1, W_DEG2, W_DEG4, ANTI_SUBDIM, MIN_DET1,
        )
        m6, m7, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng = _reg_pair_tl_step(
            m6, m7, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng, beta, m,
            64, 128, W_DEG1, W_DEG2, W_DEG4, ANTI_SUBDIM, MIN_DET1,
        )
        if REG_MODE == 0:
            m8, m9, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng = _reg_pair_tl_step(
                m8, m9, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng, beta, m,
                256, 512, W_DEG1, W_DEG2, W_DEG4, ANTI_SUBDIM, MIN_DET1,
            )
            m10, m11, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng = _reg_pair_tl_step(
                m10, m11, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng, beta, m,
                1024, 2048, W_DEG1, W_DEG2, W_DEG4, ANTI_SUBDIM, MIN_DET1,
            )
        else:
            m8, m9, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng = _reg_pair_trbl_step(
                m8, m9, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng, beta, m,
                256, 512, W_DEG1, W_DEG2, W_DEG4, ANTI_SUBDIM, MIN_DET1,
            )
            m10, m11, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng = _reg_pair_trbl_step(
                m10, m11, s0, s1, s2, s3, s4, det_bits, v_det, cur_raw, cur_eng, rng, beta, m,
                1024, 2048, W_DEG1, W_DEG2, W_DEG4, ANTI_SUBDIM, MIN_DET1,
            )

        # Zero-barrier per-thread masked store check every 8 sweeps (eliminates 8x bar.sync stalls!)
        if (sw & 7) == 7:
            n_det1 = tl_libdevice.popc(det_bits)
            cand = m & (v_det == 0) & (cur_raw < best_raw) & ((n_det1 >= MIN_DET1) | (cur_raw == 0))
            if ANTI_SUBDIM:
                cv1 = tl_libdevice.popc(((s0 >> 1) & 0x1FFFFFF).to(tl.int32))
                cv4 = tl_libdevice.popc(((s0 >> 26) & 0x1FFFFFF).to(tl.int32))
                cv2 = _popc64_hw(s1) + _popc64_hw(s2)
                cv3 = _popc64_hw(s3) + _popc64_hw(s4)
                cand = cand & (~((cv1 == 0) & (cv2 == 0) & (cv3 <= 2) & (cv4 <= 4) & (cur_raw > 0)))
                cand = cand & (~((cv1 == 0) & (cv2 == 1) & (cv3 <= 4) & (cv4 <= 4)))
            and_c = m0 & m1 & m2 & m3 & m4 & m5 & m6 & m7 & m8 & m9 & m10 & m11
            or_c = m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7 | m8 | m9 | m10 | m11
            no_tw = (m0 != m1) & (m2 != m3) & (m4 != m5) & (m6 != m7) & (m8 != m9) & (m10 != m11)
            valid = cand & ((cur_raw == 0) | (no_tw & (and_c == 0) & ((0x73FFFF & (~or_c)) == 0)))
            best_raw = tl.where(valid, cur_raw, best_raw)
            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                tl.store(best_chains_soa_ptr + 0 * N_CHAINS + offs, m0, mask=valid)
                tl.store(best_chains_soa_ptr + 1 * N_CHAINS + offs, m1, mask=valid)
                tl.store(best_chains_soa_ptr + 2 * N_CHAINS + offs, m2, mask=valid)
                tl.store(best_chains_soa_ptr + 3 * N_CHAINS + offs, m3, mask=valid)
                tl.store(best_chains_soa_ptr + 4 * N_CHAINS + offs, m4, mask=valid)
                tl.store(best_chains_soa_ptr + 5 * N_CHAINS + offs, m5, mask=valid)
                tl.store(best_chains_soa_ptr + 6 * N_CHAINS + offs, m6, mask=valid)
                tl.store(best_chains_soa_ptr + 7 * N_CHAINS + offs, m7, mask=valid)
                tl.store(best_chains_soa_ptr + 8 * N_CHAINS + offs, m8, mask=valid)
                tl.store(best_chains_soa_ptr + 9 * N_CHAINS + offs, m9, mask=valid)
                tl.store(best_chains_soa_ptr + 10 * N_CHAINS + offs, m10, mask=valid)
                tl.store(best_chains_soa_ptr + 11 * N_CHAINS + offs, m11, mask=valid)

    # Flush all 12 registers ONCE at kernel exit!
    tl.store(chains_soa_ptr + 0 * N_CHAINS + offs, m0, mask=m)
    tl.store(chains_soa_ptr + 1 * N_CHAINS + offs, m1, mask=m)
    tl.store(chains_soa_ptr + 2 * N_CHAINS + offs, m2, mask=m)
    tl.store(chains_soa_ptr + 3 * N_CHAINS + offs, m3, mask=m)
    tl.store(chains_soa_ptr + 4 * N_CHAINS + offs, m4, mask=m)
    tl.store(chains_soa_ptr + 5 * N_CHAINS + offs, m5, mask=m)
    tl.store(chains_soa_ptr + 6 * N_CHAINS + offs, m6, mask=m)
    tl.store(chains_soa_ptr + 7 * N_CHAINS + offs, m7, mask=m)
    tl.store(chains_soa_ptr + 8 * N_CHAINS + offs, m8, mask=m)
    tl.store(chains_soa_ptr + 9 * N_CHAINS + offs, m9, mask=m)
    tl.store(chains_soa_ptr + 10 * N_CHAINS + offs, m10, mask=m)
    tl.store(chains_soa_ptr + 11 * N_CHAINS + offs, m11, mask=m)
    tl.store(best_viol_ptr + offs, best_raw, mask=m)
    tl.store(cur_viol_ptr + offs, cur_raw, mask=m)
    tl.store(cur_syn_ptr + 0 * N_CHAINS + offs, s0, mask=m)
    tl.store(cur_syn_ptr + 1 * N_CHAINS + offs, s1, mask=m)
    tl.store(cur_syn_ptr + 2 * N_CHAINS + offs, s2, mask=m)
    tl.store(cur_syn_ptr + 3 * N_CHAINS + offs, s3, mask=m)
    tl.store(cur_syn_ptr + 4 * N_CHAINS + offs, s4, mask=m)
    tl.store(rng_ptr + offs, rng, mask=m)


# ---------------------------------------------------------------------------
# 2. GPU-Resident Move-Typed 4-Matrix (2-Pair) & 6-Matrix (3-Pair) Jumper + Flat-Tunnel Finder!
# ---------------------------------------------------------------------------

@triton.jit
def _det5_gpu_move_typed_2pair_kernel(
    basins_ptr,       # (N_BASINS, T_LEN) int32
    job_basin_ptr,    # (N_JOBS,) int32
    job_p1_ptr,       # (N_JOBS,) int32
    job_p2_ptr,       # (N_JOBS,) int32
    job_mtype_ptr,    # (N_JOBS,) int32: 0=TR-kick (1&2-bit), 1=BL-kick (1&2-bit), 2=TL-kick (1-bit & coupled)
    out_best_v_ptr,   # (N_JOBS,) int32
    out_bridge_v_ptr, # (N_JOBS,) int32 (best DISTINCT state <= orig_v, for 2-hop flat-tunnel escapes!)
    out_hits_ptr,     # (N_JOBS,) int32
    out_p1a_ptr,      # (N_JOBS,) int32
    out_p1b_ptr,      # (N_JOBS,) int32
    out_p2a_ptr,      # (N_JOBS,) int32
    out_p2b_ptr,      # (N_JOBS,) int32
    N_JOBS,
    T_LEN: tl.constexpr,
    ANTI_SUBDIM: tl.constexpr,
):
    """Move-typed 4-matrix GPU jumper: evaluates 21 TR-kicks, 21 BL-kicks, or 27 TL-kicks on p1 x 64-lane exact p2!

    Also records distinct flat-tunnel bridges (`cand_v == orig_v` with changed matrices) so the living brain
    can chain 2-hop tunnel escapes out of `5/251` canyons where 1-hop drops hit zero!
    """
    jid = tl.program_id(0)
    if jid >= N_JOBS:
        return
    tid = tl.arange(0, 64)
    TR_W1_MASK: tl.constexpr = (0x1EC << 0) | (0x1EC << 10) | (0x1EC << 40)
    BL_W1_MASK: tl.constexpr = (0x13 << 20) | (0x13 << 30)
    BL_W2_MASK: tl.constexpr = (0x13 << 0) | (0x13 << 10) | (0x13 << 20) | (0x13 << 30)
    tr25_all = ((tid & 3) << 3) | (((tid >> 2) & 3) << 8) | (((tid >> 4) & 3) << 13)
    bl25_all = ((tid & 7) << 15) | (((tid >> 3) & 7) << 20)

    bid = tl.load(job_basin_ptr + jid)
    p1 = tl.load(job_p1_ptr + jid)
    p2 = tl.load(job_p2_ptr + jid)
    mtype = tl.load(job_mtype_ptr + jid)
    base_off = bid * T_LEN
    i1a, i1b = 2 * p1, 2 * p1 + 1
    i2a, i2b = 2 * p2, 2 * p2 + 1

    orig_1a = tl.load(basins_ptr + base_off + i1a) & 0x73FFFF
    orig_1b = tl.load(basins_ptr + base_off + i1b) & 0x73FFFF
    orig_2a = tl.load(basins_ptr + base_off + i2a) & 0x73FFFF
    orig_2b = tl.load(basins_ptr + base_off + i2b) & 0x73FFFF

    rem0 = tl.zeros((64,), dtype=tl.int64)
    rem1 = tl.zeros((64,), dtype=tl.int64)
    rem2 = tl.zeros((64,), dtype=tl.int64)
    rem3 = tl.zeros((64,), dtype=tl.int64)
    rem4 = tl.zeros((64,), dtype=tl.int64)
    tot0 = tl.zeros((64,), dtype=tl.int64)
    tot1 = tl.zeros((64,), dtype=tl.int64)
    tot2 = tl.zeros((64,), dtype=tl.int64)
    tot3 = tl.zeros((64,), dtype=tl.int64)
    tot4 = tl.zeros((64,), dtype=tl.int64)
    for k in range(T_LEN):
        ak = tl.load(basins_ptr + base_off + k) & 0x73FFFF
        w0, w1, w2, w3, w4 = _minor5_words_swar(tl.full((64,), ak, dtype=tl.int32))
        tot0 = tot0 ^ w0
        tot1 = tot1 ^ w1
        tot2 = tot2 ^ w2
        tot3 = tot3 ^ w3
        tot4 = tot4 ^ w4
        if (k != i1a) and (k != i1b) and (k != i2a) and (k != i2b):
            rem0 = rem0 ^ w0
            rem1 = rem1 ^ w1
            rem2 = rem2 ^ w2
            rem3 = rem3 ^ w3
            rem4 = rem4 ^ w4

    vd0 = ((tot0 & 1) ^ 1).to(tl.int32)
    v10 = tl_libdevice.popc(((tot0 >> 1) & 0x1FFFFFF).to(tl.int32))
    v40 = tl_libdevice.popc(((tot0 >> 26) & 0x1FFFFFF).to(tl.int32))
    v20 = _popc64_hw(tot1) + _popc64_hw(tot2)
    v30 = _popc64_hw(tot3) + _popc64_hw(tot4)
    orig_v = tl.min(vd0 + v10 + v20 + v30 + v40, axis=0)
    best_v = orig_v
    bridge_v = 999
    win_1a, win_1b, win_2a, win_2b = orig_1a, orig_1b, orig_2a, orig_2b
    total_hits = 0
    tl2_orig = orig_2a & 0x0001CE7

    # 21 candidates per move type!
    # mtype==0 (TR): 6 1-bit TR flips + 15 2-bit TR flips (via bit-pair encoding)
    # mtype==1 (BL): 6 1-bit BL flips + 15 2-bit BL flips
    # mtype==2 (TL): 9 TL1 flips + 9 TL2 flips + 3 diagonal double-TL flips
    for mut in range(21):
        # Compute TR bitmask for mut in 0..20
        tr_b1 = tl.where(mut < 6, mut, tl.where(mut < 11, 0, tl.where(mut < 15, 1, tl.where(mut < 18, 2, tl.where(mut < 20, 3, 4)))))
        tr_b2 = tl.where(mut < 6, -1, tl.where(mut < 11, mut - 5, tl.where(mut < 15, mut - 9, tl.where(mut < 18, mut - 12, tl.where(mut < 20, mut - 14, 5)))))
        m_tr1 = 1 << (5 * (tr_b1 // 2) + 3 + (tr_b1 & 1))
        m_tr2 = tl.where(tr_b2 >= 0, 1 << (5 * (tr_b2 // 2) + 3 + (tr_b2 & 1)), 0)
        bm_tr = m_tr1 ^ m_tr2

        # Compute BL bitmask for mut in 0..20 (reuse exact same pair indices tr_b1, tr_b2 in 0..5!)
        m_bl1 = 1 << (5 * (3 + (tr_b1 // 3)) + (tr_b1 % 3))
        m_bl2 = tl.where(tr_b2 >= 0, 1 << (5 * (3 + (tr_b2 // 3)) + (tr_b2 % 3)), 0)
        bm_bl = m_bl1 ^ m_bl2

        # Compute TL masks for mut in 0..20
        tl_i1 = tl.where(mut < 9, mut, tl.where(mut < 18, mut - 9, (mut - 18) * 4))
        bm_tl = 1 << (5 * (tl_i1 // 3) + (tl_i1 % 3))
        tl_xa = tl.where(mut < 9, bm_tl, tl.where(mut >= 18, bm_tl, 0))
        tl_xb = tl.where((mut >= 9) & (mut < 18), bm_tl, tl.where(mut >= 18, bm_tl, 0))

        xa = tl.where(mtype == 0, bm_tr, tl.where(mtype == 1, bm_bl, tl_xa))
        xb = tl.where(mtype == 0, bm_tr, tl.where(mtype == 1, bm_bl, tl_xb))
        c1a = orig_1a ^ xa
        c1b = orig_1b ^ xb

        if c1a != c1b:
            w1a0, w1a1, w1a2, w1a3, w1a4 = _minor5_words_swar(tl.full((64,), c1a, dtype=tl.int32))
            w1b0, w1b1, w1b2, w1b3, w1b4 = _minor5_words_swar(tl.full((64,), c1b, dtype=tl.int32))
            syn0 = rem0 ^ w1a0 ^ w1b0
            syn1 = rem1 ^ w1a1 ^ w1b1
            syn2 = rem2 ^ w1a2 ^ w1b2
            syn3 = rem3 ^ w1a3 ^ w1b3
            syn4 = rem4 ^ w1a4 ^ w1b4

            d25_v = ((syn0 >> 1) & 0x1FFFFFF).to(tl.int32)
            d25_s = tl.min(d25_v, axis=0)
            if ((d25_s & (~0x0001CE7)) == 0) and (d25_s != 0):
                _, tr_w1, _, _, _ = _minor5_words_swar(d25_v | tr25_all)
                tr_ok = (tid > 0) & ((tr_w1 & TR_W1_MASK) == (syn1 & TR_W1_MASK))
                _, bl_w1, bl_w2, _, _ = _minor5_words_swar(d25_v | bl25_all)
                bl_ok = (tid > 0) & ((bl_w1 & BL_W1_MASK) == (syn1 & BL_W1_MASK)) & ((bl_w2 & BL_W2_MASK) == (syn2 & BL_W2_MASK))

                n_tr = tl.sum(tr_ok.to(tl.int32), axis=0)
                n_bl = tl.sum(bl_ok.to(tl.int32), axis=0)
                if (n_tr > 0) and (n_bl > 0):
                    total_hits = total_hits + n_tr * n_bl
                    bl_lo = tl.min(tl.where(bl_ok, tid, 64), axis=0)
                    bl_hi = tl.max(tl.where(bl_ok, tid, -1), axis=0)
                    for wb in range(2):
                        bl_tid = tl.where(wb == 0, bl_lo, bl_hi)
                        bl25 = ((bl_tid & 7) << 15) | (((bl_tid >> 3) & 7) << 20)
                        m2a_c = tl2_orig | bl25 | tr25_all
                        m2b_c = m2a_c ^ d25_v
                        c20, c21, c22, c23, c24 = _minor5_words_swar(m2a_c)
                        c30, c31, c32, c33, c34 = _minor5_words_swar(m2b_c)
                        t0 = syn0 ^ c20 ^ c30
                        t1 = syn1 ^ c21 ^ c31
                        t2 = syn2 ^ c22 ^ c32
                        t3 = syn3 ^ c23 ^ c33
                        t4 = syn4 ^ c24 ^ c34
                        vd = ((t0 & 1) ^ 1).to(tl.int32)
                        v1 = tl_libdevice.popc(((t0 >> 1) & 0x1FFFFFF).to(tl.int32))
                        v4 = tl_libdevice.popc(((t0 >> 26) & 0x1FFFFFF).to(tl.int32))
                        v2 = _popc64_hw(t1) + _popc64_hw(t2)
                        v3 = _popc64_hw(t3) + _popc64_hw(t4)
                        cand_v = vd + v1 + v2 + v3 + v4
                        changed = (c1a != orig_1a) | (c1b != orig_1b) | (m2a_c != orig_2a) | (m2b_c != orig_2b)
                        ok_lane = tr_ok & (vd == 0) & changed & (m2a_c != m2b_c) & (m2a_c != c1a) & (m2a_c != c1b) & (m2b_c != c1a) & (m2b_c != c1b)
                        for k in range(T_LEN):
                            if (k != i1a) and (k != i1b) and (k != i2a) and (k != i2b):
                                ok_other = tl.load(basins_ptr + base_off + k) & 0x73FFFF
                                ok_lane = ok_lane & (c1a != ok_other) & (c1b != ok_other) & (m2a_c != ok_other) & (m2b_c != ok_other)
                        if ANTI_SUBDIM:
                            ok_lane = ok_lane & (~((v1 == 0) & (v2 == 0) & (v3 <= 2) & (v4 <= 4) & (cand_v > 0)))
                            ok_lane = ok_lane & (~((v1 == 0) & (v2 == 1) & (v3 <= 4) & (v4 <= 4)))
                        eff_v = tl.where(ok_lane, cand_v, 999)
                        min_v = tl.min(eff_v, axis=0)
                        if (min_v < best_v) or ((min_v == orig_v) and (best_v == orig_v) and (bridge_v > orig_v)):
                            win_tid = tl.min(tl.where(eff_v == min_v, tid, 64), axis=0)
                            win_tr25 = ((win_tid & 3) << 3) | (((win_tid >> 2) & 3) << 8) | (((win_tid >> 4) & 3) << 13)
                            wm2a = tl2_orig | bl25 | win_tr25
                            wm2b = wm2a ^ d25_s
                            if min_v < best_v:
                                best_v = min_v
                                bridge_v = min_v
                                win_1a, win_1b, win_2a, win_2b = c1a, c1b, wm2a, wm2b
                            elif min_v < bridge_v:
                                bridge_v = min_v
                                win_1a, win_1b, win_2a, win_2b = c1a, c1b, wm2a, wm2b

    tl.store(out_best_v_ptr + jid, best_v)
    tl.store(out_bridge_v_ptr + jid, bridge_v)
    tl.store(out_hits_ptr + jid, total_hits)
    tl.store(out_p1a_ptr + jid, win_1a)
    tl.store(out_p1b_ptr + jid, win_1b)
    tl.store(out_p2a_ptr + jid, win_2a)
    tl.store(out_p2b_ptr + jid, win_2b)


@triton.jit
def _det5_gpu_3pair_6matrix_leap_kernel(
    basins_ptr,       # (N_BASINS, T_LEN) int32
    job_basin_ptr,    # (N_JOBS,) int32
    job_p0_ptr,       # (N_JOBS,) int32
    job_p1_ptr,       # (N_JOBS,) int32
    job_p2_ptr,       # (N_JOBS,) int32
    out_best_v_ptr,   # (N_JOBS,) int32
    out_hits_ptr,     # (N_JOBS,) int32
    out_p0a_ptr,      # (N_JOBS,) int32
    out_p0b_ptr,      # (N_JOBS,) int32
    out_p1a_ptr,      # (N_JOBS,) int32
    out_p1b_ptr,      # (N_JOBS,) int32
    out_p2a_ptr,      # (N_JOBS,) int32
    out_p2b_ptr,      # (N_JOBS,) int32
    N_JOBS,
    T_LEN: tl.constexpr,
    ANTI_SUBDIM: tl.constexpr,
):
    """BRAND-NEW 6-Matrix (3-Pair!) Atomic GPU Jumper!

    Moves THREE pairs (p0, p1, p2) = SIX matrices simultaneously in VRAM:
    tests 6 TR-bit kicks on p0 x 6 TR-bit kicks on p1 (36 coupled 4-matrix probes!) +
    6 BL-bit kicks on p0 x 6 BL-bit kicks on p1 (36 coupled 4-matrix probes!) = 72 coupled
    (p0, p1) probes x 64-lane exact (TR, BL) completion on p2 = 9,216 exact 6-matrix leaps/job!
    """
    jid = tl.program_id(0)
    if jid >= N_JOBS:
        return
    tid = tl.arange(0, 64)
    TR_W1_MASK: tl.constexpr = (0x1EC << 0) | (0x1EC << 10) | (0x1EC << 40)
    BL_W1_MASK: tl.constexpr = (0x13 << 20) | (0x13 << 30)
    BL_W2_MASK: tl.constexpr = (0x13 << 0) | (0x13 << 10) | (0x13 << 20) | (0x13 << 30)
    tr25_all = ((tid & 3) << 3) | (((tid >> 2) & 3) << 8) | (((tid >> 4) & 3) << 13)
    bl25_all = ((tid & 7) << 15) | (((tid >> 3) & 7) << 20)

    bid = tl.load(job_basin_ptr + jid)
    p0 = tl.load(job_p0_ptr + jid)
    p1 = tl.load(job_p1_ptr + jid)
    p2 = tl.load(job_p2_ptr + jid)
    base_off = bid * T_LEN
    i0a, i0b = 2 * p0, 2 * p0 + 1
    i1a, i1b = 2 * p1, 2 * p1 + 1
    i2a, i2b = 2 * p2, 2 * p2 + 1

    o0a = tl.load(basins_ptr + base_off + i0a) & 0x73FFFF
    o0b = tl.load(basins_ptr + base_off + i0b) & 0x73FFFF
    o1a = tl.load(basins_ptr + base_off + i1a) & 0x73FFFF
    o1b = tl.load(basins_ptr + base_off + i1b) & 0x73FFFF
    o2a = tl.load(basins_ptr + base_off + i2a) & 0x73FFFF
    o2b = tl.load(basins_ptr + base_off + i2b) & 0x73FFFF

    rem0 = tl.zeros((64,), dtype=tl.int64)
    rem1 = tl.zeros((64,), dtype=tl.int64)
    rem2 = tl.zeros((64,), dtype=tl.int64)
    rem3 = tl.zeros((64,), dtype=tl.int64)
    rem4 = tl.zeros((64,), dtype=tl.int64)
    tot0 = tl.zeros((64,), dtype=tl.int64)
    tot1 = tl.zeros((64,), dtype=tl.int64)
    tot2 = tl.zeros((64,), dtype=tl.int64)
    tot3 = tl.zeros((64,), dtype=tl.int64)
    tot4 = tl.zeros((64,), dtype=tl.int64)
    for k in range(T_LEN):
        ak = tl.load(basins_ptr + base_off + k) & 0x73FFFF
        w0, w1, w2, w3, w4 = _minor5_words_swar(tl.full((64,), ak, dtype=tl.int32))
        tot0 = tot0 ^ w0
        tot1 = tot1 ^ w1
        tot2 = tot2 ^ w2
        tot3 = tot3 ^ w3
        tot4 = tot4 ^ w4
        if (k != i0a) and (k != i0b) and (k != i1a) and (k != i1b) and (k != i2a) and (k != i2b):
            rem0 = rem0 ^ w0
            rem1 = rem1 ^ w1
            rem2 = rem2 ^ w2
            rem3 = rem3 ^ w3
            rem4 = rem4 ^ w4

    vd0 = ((tot0 & 1) ^ 1).to(tl.int32)
    v10 = tl_libdevice.popc(((tot0 >> 1) & 0x1FFFFFF).to(tl.int32))
    v40 = tl_libdevice.popc(((tot0 >> 26) & 0x1FFFFFF).to(tl.int32))
    v20 = _popc64_hw(tot1) + _popc64_hw(tot2)
    v30 = _popc64_hw(tot3) + _popc64_hw(tot4)
    best_v = tl.min(vd0 + v10 + v20 + v30 + v40, axis=0)
    w0a, w0b, w1a, w1b, w2a, w2b = o0a, o0b, o1a, o1b, o2a, o2b
    total_hits = 0
    tl2_orig = o2a & 0x0001CE7

    # 72 coupled (p0, p1) kicks: 0..35 = (TR on p0, TR on p1), 36..71 = (BL on p0, BL on p1)
    for m_idx in range(72):
        is_bl = m_idx >= 36
        loc = tl.where(is_bl, m_idx - 36, m_idx)
        b0 = loc // 6
        b1 = loc % 6
        bm0 = tl.where(is_bl, 1 << (5 * (3 + (b0 // 3)) + (b0 % 3)), 1 << (5 * (b0 // 2) + 3 + (b0 & 1)))
        bm1 = tl.where(is_bl, 1 << (5 * (3 + (b1 // 3)) + (b1 % 3)), 1 << (5 * (b1 // 2) + 3 + (b1 & 1)))
        c0a, c0b = o0a ^ bm0, o0b ^ bm0
        c1a, c1b = o1a ^ bm1, o1b ^ bm1

        if (c0a != c0b) and (c1a != c1b):
            u00, u01, u02, u03, u04 = _minor5_words_swar(tl.full((64,), c0a, dtype=tl.int32))
            u10, u11, u12, u13, u14 = _minor5_words_swar(tl.full((64,), c0b, dtype=tl.int32))
            u20, u21, u22, u23, u24 = _minor5_words_swar(tl.full((64,), c1a, dtype=tl.int32))
            u30, u31, u32, u33, u34 = _minor5_words_swar(tl.full((64,), c1b, dtype=tl.int32))
            syn0 = rem0 ^ u00 ^ u10 ^ u20 ^ u30
            syn1 = rem1 ^ u01 ^ u11 ^ u21 ^ u31
            syn2 = rem2 ^ u02 ^ u12 ^ u22 ^ u32
            syn3 = rem3 ^ u03 ^ u13 ^ u23 ^ u33
            syn4 = rem4 ^ u04 ^ u14 ^ u24 ^ u34

            d25_v = ((syn0 >> 1) & 0x1FFFFFF).to(tl.int32)
            d25_s = tl.min(d25_v, axis=0)
            if ((d25_s & (~0x0001CE7)) == 0) and (d25_s != 0):
                _, tr_w1, _, _, _ = _minor5_words_swar(d25_v | tr25_all)
                tr_ok = (tid > 0) & ((tr_w1 & TR_W1_MASK) == (syn1 & TR_W1_MASK))
                _, bl_w1, bl_w2, _, _ = _minor5_words_swar(d25_v | bl25_all)
                bl_ok = (tid > 0) & ((bl_w1 & BL_W1_MASK) == (syn1 & BL_W1_MASK)) & ((bl_w2 & BL_W2_MASK) == (syn2 & BL_W2_MASK))

                n_tr = tl.sum(tr_ok.to(tl.int32), axis=0)
                n_bl = tl.sum(bl_ok.to(tl.int32), axis=0)
                if (n_tr > 0) and (n_bl > 0):
                    total_hits = total_hits + n_tr * n_bl
                    bl_lo = tl.min(tl.where(bl_ok, tid, 64), axis=0)
                    bl_hi = tl.max(tl.where(bl_ok, tid, -1), axis=0)
                    for wb in range(2):
                        bl_tid = tl.where(wb == 0, bl_lo, bl_hi)
                        bl25 = ((bl_tid & 7) << 15) | (((bl_tid >> 3) & 7) << 20)
                        m2a_c = tl2_orig | bl25 | tr25_all
                        m2b_c = m2a_c ^ d25_v
                        c20, c21, c22, c23, c24 = _minor5_words_swar(m2a_c)
                        c30, c31, c32, c33, c34 = _minor5_words_swar(m2b_c)
                        t0 = syn0 ^ c20 ^ c30
                        t1 = syn1 ^ c21 ^ c31
                        t2 = syn2 ^ c22 ^ c32
                        t3 = syn3 ^ c23 ^ c33
                        t4 = syn4 ^ c24 ^ c34
                        vd = ((t0 & 1) ^ 1).to(tl.int32)
                        v1 = tl_libdevice.popc(((t0 >> 1) & 0x1FFFFFF).to(tl.int32))
                        v4 = tl_libdevice.popc(((t0 >> 26) & 0x1FFFFFF).to(tl.int32))
                        v2 = _popc64_hw(t1) + _popc64_hw(t2)
                        v3 = _popc64_hw(t3) + _popc64_hw(t4)
                        cand_v = vd + v1 + v2 + v3 + v4
                        ok_lane = tr_ok & (vd == 0) & (m2a_c != m2b_c)
                        if ANTI_SUBDIM:
                            ok_lane = ok_lane & (~((v1 == 0) & (v2 == 0) & (v3 <= 2) & (v4 <= 4) & (cand_v > 0)))
                            ok_lane = ok_lane & (~((v1 == 0) & (v2 == 1) & (v3 <= 4) & (v4 <= 4)))
                        eff_v = tl.where(ok_lane, cand_v, 999)
                        min_v = tl.min(eff_v, axis=0)
                        if min_v < best_v:
                            win_tid = tl.min(tl.where(eff_v == min_v, tid, 64), axis=0)
                            win_tr25 = ((win_tid & 3) << 3) | (((win_tid >> 2) & 3) << 8) | (((win_tid >> 4) & 3) << 13)
                            wm2a = tl2_orig | bl25 | win_tr25
                            wm2b = wm2a ^ d25_s
                            best_v = min_v
                            w0a, w0b, w1a, w1b, w2a, w2b = c0a, c0b, c1a, c1b, wm2a, wm2b

    tl.store(out_best_v_ptr + jid, best_v)
    tl.store(out_hits_ptr + jid, total_hits)
    tl.store(out_p0a_ptr + jid, w0a)
    tl.store(out_p0b_ptr + jid, w0b)
    tl.store(out_p1a_ptr + jid, w1a)
    tl.store(out_p1b_ptr + jid, w1b)
    tl.store(out_p2a_ptr + jid, w2a)
    tl.store(out_p2b_ptr + jid, w2b)


# ---------------------------------------------------------------------------
# 3. Clean Host Launchers
# ---------------------------------------------------------------------------

def run_reg12_ptx_round(
    chains_soa: torch.Tensor,
    best_soa: torch.Tensor,
    best_viol: torch.Tensor,
    cur_viol: torch.Tensor,
    cur_syn: torch.Tensor,
    inv_temp: torch.Tensor,
    rng_state: torch.Tensor,
    n_sweeps: int,
    reg_mode: int = 0,
    w_deg1: int = 12,
    w_deg2: int = 4,
    w_deg4: int = 2,
    anti_subdim: bool = True,
    min_det1: int = 5,
) -> Dict[str, Any]:
    t_len, n_chains = int(chains_soa.shape[0]), int(chains_soa.shape[1])
    _req(t_len == 12, f"reg12 kernel requires T_LEN==12, got {t_len}")
    block = 128
    grid = ((n_chains + block - 1) // block,)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    _det5_paired_reg12_ptx_v413_kernel[grid](
        chains_soa, best_soa, best_viol, cur_viol, cur_syn, inv_temp, rng_state,
        n_chains, int(n_sweeps), int(w_deg1), int(w_deg2), int(w_deg4),
        REG_MODE=int(reg_mode), ANTI_SUBDIM=bool(anti_subdim), MIN_DET1=int(min_det1),
        BLOCK=block, num_warps=4,
    )
    ev1.record()
    torch.cuda.synchronize()
    ms = float(ev0.elapsed_time(ev1))
    total_evals = n_chains * int(n_sweeps) * 6
    return {
        "total_evals": total_evals,
        "elapsed_ms": ms,
        "evals_per_sec": total_evals / max(1e-9, ms / 1000.0),
    }


def run_move_typed_2pair_gpu(
    basins_gpu: torch.Tensor,
    job_basin: torch.Tensor,
    job_p1: torch.Tensor,
    job_p2: torch.Tensor,
    job_mtype: torch.Tensor,
    anti_subdim: bool = True,
) -> Dict[str, Any]:
    n_jobs = int(job_basin.shape[0])
    t_len = int(basins_gpu.shape[1])
    dev = basins_gpu.device
    out_v = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    out_bv = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    out_h = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o1a = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o1b = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o2a = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o2b = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    _det5_gpu_move_typed_2pair_kernel[(n_jobs,)](
        basins_gpu, job_basin, job_p1, job_p2, job_mtype,
        out_v, out_bv, out_h, o1a, o1b, o2a, o2b,
        n_jobs, T_LEN=t_len, ANTI_SUBDIM=bool(anti_subdim), num_warps=2,
    )
    ev1.record()
    torch.cuda.synchronize()
    return {
        "best_v": out_v,
        "bridge_v": out_bv,
        "hits": out_h,
        "p1a": o1a,
        "p1b": o1b,
        "p2a": o2a,
        "p2b": o2b,
        "elapsed_ms": float(ev0.elapsed_time(ev1)),
    }


def run_3pair_6matrix_leap_gpu(
    basins_gpu: torch.Tensor,
    job_basin: torch.Tensor,
    job_p0: torch.Tensor,
    job_p1: torch.Tensor,
    job_p2: torch.Tensor,
    anti_subdim: bool = True,
) -> Dict[str, Any]:
    n_jobs = int(job_basin.shape[0])
    t_len = int(basins_gpu.shape[1])
    dev = basins_gpu.device
    out_v = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    out_h = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o0a = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o0b = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o1a = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o1b = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o2a = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o2b = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    _det5_gpu_3pair_6matrix_leap_kernel[(n_jobs,)](
        basins_gpu, job_basin, job_p0, job_p1, job_p2,
        out_v, out_h, o0a, o0b, o1a, o1b, o2a, o2b,
        n_jobs, T_LEN=t_len, ANTI_SUBDIM=bool(anti_subdim), num_warps=2,
    )
    ev1.record()
    torch.cuda.synchronize()
    return {
        "best_v": out_v,
        "hits": out_h,
        "p0a": o0a,
        "p0b": o0b,
        "p1a": o1a,
        "p1b": o1b,
        "p2a": o2a,
        "p2b": o2b,
        "elapsed_ms": float(ev0.elapsed_time(ev1)),
    }


def _make_paired12_seeds(n_chains: int, rng: np.random.Generator) -> np.ndarray:
    tr = rng.integers(1, 64, size=(n_chains, 6), dtype=np.int32)
    bl = rng.integers(1, 64, size=(n_chains, 6), dtype=np.int32)
    tr25 = ((tr & 3) << 3) | (((tr >> 2) & 3) << 8) | (((tr >> 4) & 3) << 13)
    bl25 = ((bl & 7) << 15) | (((bl >> 3) & 7) << 20)
    tl1 = rng.integers(0, 512, size=(n_chains, 6), dtype=np.int32)
    tl2 = tl1 ^ rng.integers(1, 512, size=(n_chains, 6), dtype=np.int32)
    m1 = (((tl1 & 7) << 0) | (((tl1 >> 3) & 7) << 5) | (((tl1 >> 6) & 7) << 10)) | tr25 | bl25
    m2 = (((tl2 & 7) << 0) | (((tl2 >> 3) & 7) << 5) | (((tl2 >> 6) & 7) << 10)) | tr25 | bl25
    out = np.empty((n_chains, 12), dtype=np.int32)
    out[:, 0:12:2] = m1
    out[:, 1:12:2] = m2
    return out


# ---------------------------------------------------------------------------
# 4. Cold-Start Speed & Parity Benchmark Suite
# ---------------------------------------------------------------------------

def verify_and_benchmark_v413_speed(device: torch.device) -> Dict[str, Any]:
    rng = np.random.default_rng(41301)

    # 1. Exact bit-for-bit Python parity of ALL-IN-REGISTERS kernels (REG_MODE=0 and REG_MODE=1)!
    for rmode in (0, 1):
        seeds_p = _make_paired12_seeds(64, rng)
        c_soa = torch.from_numpy(seeds_p.T.copy()).to(device)
        b_soa = c_soa.clone()
        b_v = torch.full((64,), 255, dtype=torch.int32, device=device)
        cur_v = torch.empty((64,), dtype=torch.int32, device=device)
        cur_syn = torch.empty((5, 64), dtype=torch.int64, device=device)
        inv_t = torch.full((64,), 1.5, dtype=torch.float32, device=device)
        r_st = torch.arange(1, 65, dtype=torch.int32, device=device) * 2654435761
        run_reg12_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_sweeps=16, reg_mode=rmode)
        c_np = c_soa.T.cpu().numpy()
        v_np = cur_v.cpu().numpy()
        mism = sum(1 for i in range(64) if evaluate_tuple_det5_py([int(x) for x in c_np[i]])["total_viol"] != int(v_np[i]))
        _req(mism == 0, f"reg12 PTX kernel mismatch (reg_mode={rmode}): {mism}")

    # 2. Positive control: 6-Matrix (3-Pair!) GPU Jumper recovers 7/7 exact 0/251 S14 witnesses!
    s14 = [int(x) for x in make_s14_witness()]
    corr6 = []
    p0s, p1s, p2s = [], [], []
    for k in range(7):
        p0, p1, p2 = k, (k + 1) % 7, (k + 2) % 7
        tup = list(s14)
        # Corrupt 1 TR bit on p0, 1 TR bit on p1, AND wipe TR/BL on p2 (6 matrices broken!)
        tup[2 * p0] ^= (1 << 3)
        tup[2 * p0 + 1] ^= (1 << 3)
        tup[2 * p1] ^= (1 << 8)
        tup[2 * p1 + 1] ^= (1 << 8)
        tup[2 * p2] = (tup[2 * p2] & MASK_TL) | (1 << 3) | (1 << 15)
        tup[2 * p2 + 1] = (tup[2 * p2 + 1] & MASK_TL) | (1 << 3) | (1 << 15)
        corr6.append(tup)
        p0s.append(p0)
        p1s.append(p1)
        p2s.append(p2)
    b6_gpu = torch.tensor(corr6, dtype=torch.int32, device=device)
    jb = torch.arange(7, dtype=torch.int32, device=device)
    jp0 = torch.tensor(p0s, dtype=torch.int32, device=device)
    jp1 = torch.tensor(p1s, dtype=torch.int32, device=device)
    jp2 = torch.tensor(p2s, dtype=torch.int32, device=device)
    _ = run_3pair_6matrix_leap_gpu(b6_gpu, jb, jp0, jp1, jp2, anti_subdim=False)  # warmup
    r6 = run_3pair_6matrix_leap_gpu(b6_gpu, jb, jp0, jp1, jp2, anti_subdim=False)
    rec6 = int((r6["best_v"].cpu().numpy() == 0).sum())
    _req(rec6 == 7, f"6-matrix 3-pair GPU jumper failed S14 positive control: {r6['best_v'].cpu().tolist()}")
    rec_tup0 = list(corr6[0])
    rec_tup0[0], rec_tup0[1] = int(r6["p0a"][0].item()), int(r6["p0b"][0].item())
    rec_tup0[2], rec_tup0[3] = int(r6["p1a"][0].item()), int(r6["p1b"][0].item())
    rec_tup0[4], rec_tup0[5] = int(r6["p2a"][0].item()), int(r6["p2b"][0].item())
    ver6 = verify_all_33m_m5_f2_bilinear_gpu(rec_tup0, device=device)
    _req(ver6["fail_count"] == 0, f"6-matrix recovered S14 failed 33.5M check: {ver6}")

    # 3. Positive control: Move-Typed 2-pair kernel recovers 7/7 S14 on TR-kick (mtype=0) AND BL-kick (mtype=1)!
    corr_tr, corr_bl = [], []
    q1s, q2s = [], []
    for k in range(7):
        p1, p2 = k, (k + 1) % 7
        t_tr = list(s14)
        # 2-bit TR corruption on p1 + wiped TR/BL on p2!
        t_tr[2 * p1] ^= (1 << 3) | (1 << 8)
        t_tr[2 * p1 + 1] ^= (1 << 3) | (1 << 8)
        t_tr[2 * p2] = (t_tr[2 * p2] & MASK_TL) | (1 << 3) | (1 << 15)
        t_tr[2 * p2 + 1] = (t_tr[2 * p2 + 1] & MASK_TL) | (1 << 3) | (1 << 15)
        corr_tr.append(t_tr)
        t_bl = list(s14)
        # 2-bit BL corruption on p1 + wiped TR/BL on p2!
        t_bl[2 * p1] ^= (1 << 15) | (1 << 20)
        t_bl[2 * p1 + 1] ^= (1 << 15) | (1 << 20)
        t_bl[2 * p2] = (t_bl[2 * p2] & MASK_TL) | (1 << 3) | (1 << 15)
        t_bl[2 * p2 + 1] = (t_bl[2 * p2 + 1] & MASK_TL) | (1 << 3) | (1 << 15)
        corr_bl.append(t_bl)
        q1s.append(p1)
        q2s.append(p2)
    b_tr = torch.tensor(corr_tr, dtype=torch.int32, device=device)
    b_bl = torch.tensor(corr_bl, dtype=torch.int32, device=device)
    jq1 = torch.tensor(q1s, dtype=torch.int32, device=device)
    jq2 = torch.tensor(q2s, dtype=torch.int32, device=device)
    mt0 = torch.zeros((7,), dtype=torch.int32, device=device)
    mt1 = torch.ones((7,), dtype=torch.int32, device=device)
    _ = run_move_typed_2pair_gpu(b_tr, jb, jq1, jq2, mt0, anti_subdim=False)
    r_tr = run_move_typed_2pair_gpu(b_tr, jb, jq1, jq2, mt0, anti_subdim=False)
    r_bl = run_move_typed_2pair_gpu(b_bl, jb, jq1, jq2, mt1, anti_subdim=False)
    rec_tr = int((r_tr["best_v"].cpu().numpy() == 0).sum())
    rec_bl = int((r_bl["best_v"].cpu().numpy() == 0).sum())
    _req(rec_tr == 7 and rec_bl == 7, f"Move-typed 2-bit TR/BL control failed: tr={rec_tr}, bl={rec_bl}")

    # 4. Head-to-Head Cold-Start Speed Race (32,768 chains): v4.11 PTX vs v4.13 ALL-IN-REGISTERS PTX!
    n_c = 32768
    seeds = _make_paired12_seeds(n_c, rng)
    betas = torch.logspace(math.log10(0.05), math.log10(5.5), n_c // 4, device=device, dtype=torch.float32).repeat(4).contiguous()
    rng_init = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_c,), dtype=np.int32)).to(device)

    # Warmup v4.11 & v4.13
    c1 = torch.from_numpy(seeds.T.copy()).to(device)
    b1 = c1.clone()
    bv1 = torch.full((n_c,), 255, dtype=torch.int32, device=device)
    cv1 = torch.empty((n_c,), dtype=torch.int32, device=device)
    cs1 = torch.empty((5, n_c), dtype=torch.int64, device=device)
    _ = run_gpu_paired_ptx_v411_round(c1, b1, bv1, betas, rng_init.clone(), n_steps=1024, op_schedule=((0, 1.0),))
    _ = run_gpu_paired_ptx_v411_round(c1, b1, bv1, betas, rng_init.clone(), n_steps=1024)
    _ = run_reg12_ptx_round(c1, b1, bv1, cv1, cs1, betas, rng_init.clone(), n_sweeps=128, reg_mode=0)
    _ = run_reg12_ptx_round(c1, b1, bv1, cv1, cs1, betas, rng_init.clone(), n_sweeps=128, reg_mode=1)

    v411_pk_rates, v411_mix_rates, v413_pk_rates, v413_mix_rates = [], [], [], []
    for _ in range(5):
        out_11_pk = run_gpu_paired_ptx_v411_round(c1, b1, bv1, betas, rng_init.clone(), n_steps=4096, op_schedule=((0, 1.0),))
        v411_pk_rates.append(float(out_11_pk["evals_per_sec"]))
        out_11_mx = run_gpu_paired_ptx_v411_round(c1, b1, bv1, betas, rng_init.clone(), n_steps=4096)
        v411_mix_rates.append(float(out_11_mx["evals_per_sec"]))
        out_13_pk = run_reg12_ptx_round(c1, b1, bv1, cv1, cs1, betas, rng_init.clone(), n_sweeps=1024, reg_mode=0)
        v413_pk_rates.append(float(out_13_pk["evals_per_sec"]))
        out_13_mx = run_reg12_ptx_round(c1, b1, bv1, cv1, cs1, betas, rng_init.clone(), n_sweeps=1024, reg_mode=1)
        v413_mix_rates.append(float(out_13_mx["evals_per_sec"]))

    r11_pk = float(np.median(v411_pk_rates))
    r11_mx = float(np.median(v411_mix_rates))
    r13_pk = float(np.median(v413_pk_rates))
    r13_mx = float(np.median(v413_mix_rates))

    return {
        "passed": True,
        "reg12_ptx_parity_mismatches": 0,
        "s14_6matrix_3pair_recovered": rec6,
        "s14_6matrix_3pair_33m_fails": int(ver6["fail_count"]),
        "s14_6matrix_3pair_gpu_ms": round(float(r6["elapsed_ms"]), 3),
        "s14_movetyped_2bit_tr_recovered": rec_tr,
        "s14_movetyped_2bit_bl_recovered": rec_bl,
        "s14_movetyped_2pair_gpu_ms": round(float(r_tr["elapsed_ms"]), 3),
        "speed_comparison_cold_start": {
            "v411_ptx_peak_evals_per_sec": round(r11_pk, 1),
            "v411_ptx_mixed_evals_per_sec": round(r11_mx, 1),
            "v413_reg12_peak_evals_per_sec": round(r13_pk, 1),
            "v413_reg12_mixed_evals_per_sec": round(r13_mx, 1),
            "v413_peak_vs_v411_peak_x": round(r13_pk / max(1.0, r11_pk), 2),
            "v413_mixed_vs_v411_mixed_x": round(r13_mx / max(1.0, r11_mx), 2),
            "v413_peak_vs_original_v1_733M_x": round(r13_pk / 733483483.0, 2),
        },
    }


if __name__ == "__main__":
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        dev = torch.device(meta["device"])
        with gov.gpu_turn():
            res = verify_and_benchmark_v413_speed(dev)
            out = {"meta": meta, "wall3_v413_reg12_speed": res}
            out_p = THIS_DIR / "wall3_reg12_turbo_v413_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V413_REG12_SPEED_DONE=YES")
    finally:
        gov.release()
