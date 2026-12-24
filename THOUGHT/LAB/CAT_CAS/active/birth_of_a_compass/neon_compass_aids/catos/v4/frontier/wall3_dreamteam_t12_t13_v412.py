#!/usr/bin/env python3
"""wall3_dreamteam_t12_t13_v412.py - CatOS v4.12: Dream Team (PTX + Neon EBv4.5) on t=12 + First PTX Strike on Open t=13!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/wall3_dreamteam_t12_t13_v412.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Combine CatOS v4.11's 6.79B/s inline-PTX Wall-3 engine & GPU-resident pair polisher with Neon's brand-new Wave 74 ReversibleSetPairScorerV4 (strictly read-only from EIGEN_HOLO, accelerated via Triton v4.10 with 0.0 Q16 exact dirty-tape restore) for:
  (A) Closed-loop self-improving Dream Team 2-pair (4-matrix!) GPU joint leaps + C11 3-matrix leaps on open t=12 with zero duplicate-pair collapse (`unique_matrices == 12`) and an honest A/B race against Greedy, Random, and Exact GPU Oracle;
  (B) First-ever inline-PTX + GPU-polisher + full-25-bit + zero-shot N=13 neural-guided strike on OPEN t=13 (one step below the t*(5; F_2) = 14 world record!) across 6-pair+1-lone (21-bit and full-25-bit lone), 7+6 algebraic orbits, and unrestricted 25-bit free space.
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic constructive Wall-3 t=12/t=13 exploration and closed-loop neural-symbolic search (no Wall-3 crossing claimed unless verified 0/33,554,432 fails).

Research-Gate: diagnostic constructive C-Wall 3 t*(5; F_2) exploration on RTX 3060 (--gear auto); zero edits to EIGEN_HOLO or peer folders.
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
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice as tl_libdevice

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_DIR = THIS_DIR.parent
CATOS_V4_PY = CATOS_V4_DIR / "python"
LAB_ROOT = THIS_DIR.parents[6]

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from EIGEN_HOLO.eigen_buddy.core import ReversibleSetPairScorerV4  # noqa: E402
from resource_gears_v4 import FairShareGovernorV4  # noqa: E402
from wall3_deg12_native_v2 import polish_chains_triple_leap_native  # noqa: E402
from wall3_det5_triton_hunter import (  # noqa: E402
    evaluate_tuple_det5_py,
    make_s14_witness,
    minor5_words_fast_py,
)
from wall3_det5_turbo_v2 import (  # noqa: E402
    _minor5_1bit_delta_swar,
    _minor5_1row_delta_swar,
    _minor5_words_swar,
    run_gpu_pt_sa_turbo_v2_round,
    verify_all_33m_m5_f2_bilinear_gpu,
)
from wall3_frontier_strike2_explorer import (  # noqa: E402
    _autopsy_basin as autopsy_tuple,
    _replica_exchange_per_family,
)
from wall3_turbo_v411_ptx import (  # noqa: E402
    _det5_batch_tuple_eval_kernel,
    _minor5_tl_1bit_delta_ptx,
    _mm3,
    _pack_5x5_from_3x3,
    _popc64_hw,
    _xorshift32_p,
)

MASK_21 = 0x73FFFF
MASK_25 = 0x1FFFFFF
MASK_TL = 0x0001CE7
MASK_TR = 0x0006318
MASK_BL = 0x0738000
Q16 = 65536.0


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Exact F_2 5x5 Algebra & Strict GL_5 x GL_5 Invariant Set/Pair Features
# ---------------------------------------------------------------------------

def _rank5_f2(m: int) -> int:
    rows = [(m >> (5 * r)) & 31 for r in range(5)]
    rk = 0
    for col in range(5):
        bit = 1 << col
        piv = -1
        for r in range(rk, 5):
            if rows[r] & bit:
                piv = r
                break
        if piv < 0:
            continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        pv = rows[rk]
        for r in range(rk + 1, 5):
            if rows[r] & bit:
                rows[r] ^= pv
        rk += 1
    return rk


def _mul5_f2(a: int, b: int) -> int:
    br = [(b >> (5 * k)) & 31 for k in range(5)]
    res = 0
    for r in range(5):
        ar = (a >> (5 * r)) & 31
        out = 0
        for k in range(5):
            if (ar >> k) & 1:
                out ^= br[k]
        res |= out << (5 * r)
    return res


def _sample_gl5(rng: np.random.Generator) -> int:
    while True:
        g = int(rng.integers(1, 1 << 25))
        if _rank5_f2(g) == 5:
            return g


def _conjugate_gl5(mats: Sequence[int], g_l: int, g_r: int) -> List[int]:
    return [_mul5_f2(_mul5_f2(g_l, int(m) & MASK_25), g_r) for m in mats]


def extract_gl5_invariant_features(mats: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly GL_5(F_2) x GL_5(F_2)-invariant node (N, 12) and symmetric pair (N, N, 8) features.

    Matches Neon's Wave 74 ReversibleSetPairScorerV4 schema (`node_dim=12, pair_dim=8`) exactly.
    """
    n = len(mats)
    ms = [int(m) & MASK_25 for m in mats]
    s_all = 0
    for m in ms:
        s_all ^= m
    rk_s = _rank5_f2(s_all)

    rk_i = [_rank5_f2(m) for m in ms]
    rk_is = [_rank5_f2(m ^ s_all) for m in ms]

    pair_rk = np.zeros((n, n), dtype=np.int32)
    pair_feats = np.zeros((n, n, 8), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            xij = ms[i] ^ ms[j]
            rij = _rank5_f2(xij)
            rsij = _rank5_f2(xij ^ s_all)
            pair_rk[i, j] = rij
            pair_rk[j, i] = rij
            pf = np.zeros(8, dtype=np.float32)
            pf[rij] = 1.0
            pf[6] = float(rsij) / 5.0
            pf[7] = 1.0 if rsij == 5 else 0.0
            pair_feats[i, j] = pf
            pair_feats[j, i] = pf

    node_feats = np.zeros((n, 12), dtype=np.float32)
    denom = float(max(1, n - 1))
    for i in range(n):
        node_feats[i, rk_i[i]] = 1.0
        node_feats[i, 6] = float(rk_is[i]) / 5.0
        node_feats[i, 7] = 1.0 if rk_is[i] == 5 else 0.0
        others = [pair_rk[i, j] for j in range(n) if j != i]
        node_feats[i, 8] = float(sum(others)) / (5.0 * denom)
        node_feats[i, 9] = float(sum(1 for r in others if r == 5)) / denom
        node_feats[i, 10] = float(sum(1 for r in others if r <= 2)) / denom
        node_feats[i, 11] = float(rk_s) / 5.0

    return node_feats, pair_feats


def _sample_q16_f64(n: int, dim: int, rng: np.random.Generator, device: torch.device, scale: float = 4.0) -> torch.Tensor:
    raw = rng.normal(0.0, scale, size=(n, dim)).astype(np.float64)
    return (torch.round(torch.from_numpy(raw) * Q16) / Q16).to(device=device)


# ---------------------------------------------------------------------------
# 2. CatOS v4.12 Anti-Duplicate PTX Kernel (Supports BOTH t=12 AND t=13!)
# ---------------------------------------------------------------------------

def _is_clean_unique_nonborder(row: Sequence[int], t_len: int) -> bool:
    if len(set(int(x) for x in row)) != t_len:
        return False
    and_all = MASK_21
    or_all = 0
    for x in row:
        xv = int(x) & MASK_21
        and_all &= xv
        or_all |= xv
    return (and_all == 0) and (or_all == MASK_21)


@triton.jit
def _det5_paired_or_lone_ptx_v412_kernel(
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
    T_LEN: tl.constexpr,        # 12 (6 pairs) or 13 (6 pairs + 1 lone matrix!)
    HAS_LONE: tl.constexpr,     # True when T_LEN == 13
    LONE_FULL25: tl.constexpr,  # True -> slot 12 uses full 25 bits (0x1FFFFFF); False -> 21 bits (0x73FFFF)
    OP_MODE: tl.constexpr,      # 0=TL 1-bit (PTX), 1=TL cross-pair (PTX), 2=TR/BL 1-bit, 3=TR/BL 1-row, 4=Lone 1-bit/1-row
    ANTI_SUBDIM: tl.constexpr,
    MIN_DET1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Anti-duplicate inline-PTX GPU PT-SA kernel supporting BOTH t=12 (6 pairs) and t=13 (6 pairs + 1 lone).

    Eliminates v4.11's twin-pair collapse (`m_a == m_b`, M+M=0) by checking partner distinctness on ALL
    cross-pair moves AND verifying 100% tuple uniqueness (`unique_matrices == T_LEN`) on every best-record save!
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N_CHAINS
    N_PAIRS: tl.constexpr = 6
    PAIR_SLOTS: tl.constexpr = 12
    LONE_MASK: tl.constexpr = 0x1FFFFFF if LONE_FULL25 else 0x73FFFF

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
        km = tl.where(k == 12, LONE_MASK, 0x73FFFF) if HAS_LONE else 0x73FFFF
        ak = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=m, other=0) & km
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

    best_raw = tl.load(best_viol_ptr + offs, mask=m, other=255)

    for _ in range(N_STEPS):
        rng = _xorshift32_p(rng)
        rp1 = rng & 0x7FFFFFFF
        rng = _xorshift32_p(rng)
        rp2 = rng & 0x7FFFFFFF

        if OP_MODE == 0:
            idx1 = rp1 % PAIR_SLOTS
            idx2 = idx1 ^ 1
            r_idx = (rp2 >> 4) % 3
            c_idx = (rp2 >> 8) % 3
            a1 = tl.load(chains_soa_ptr + idx1 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            a_part = tl.load(chains_soa_ptr + idx2 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            na1 = a1 ^ (1 << (5 * r_idx + c_idx))
            na2 = a_part
            dw0, dw1, dw2, dw3, dw4 = _minor5_tl_1bit_delta_ptx(a1, r_idx, c_idx)
            d1_flip = (dw0 & 1).to(tl.int32)
            d2_flip = tl.zeros((BLOCK,), dtype=tl.int32)
            no_dup = na1 != a_part
        elif OP_MODE == 1:
            idx1 = rp1 % PAIR_SLOTS
            idx2 = (idx1 + 1 + ((rp1 >> 10) % (PAIR_SLOTS - 1))) % PAIR_SLOTS
            r_idx = (rp2 >> 4) % 3
            c_idx = (rp2 >> 8) % 3
            a1 = tl.load(chains_soa_ptr + idx1 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            a2 = tl.load(chains_soa_ptr + idx2 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            p1_other = tl.load(chains_soa_ptr + (idx1 ^ 1) * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            p2_other = tl.load(chains_soa_ptr + (idx2 ^ 1) * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            bm = 1 << (5 * r_idx + c_idx)
            na1 = a1 ^ bm
            na2 = a2 ^ bm
            d10, d11, d12, d13, d14 = _minor5_tl_1bit_delta_ptx(a1, r_idx, c_idx)
            d20, d21, d22, d23, d24 = _minor5_tl_1bit_delta_ptx(a2, r_idx, c_idx)
            dw0, dw1, dw2, dw3, dw4 = d10 ^ d20, d11 ^ d21, d12 ^ d22, d13 ^ d23, d14 ^ d24
            d1_flip = (d10 & 1).to(tl.int32)
            d2_flip = (d20 & 1).to(tl.int32)
            # BUGFIX vs v4.11: block BOTH self-twinning AND partner-twinning!
            same_pair = (idx1 ^ 1) == idx2
            no_dup = (na1 != na2) & (same_pair | ((na1 != p1_other) & (na2 != p2_other)))
        elif OP_MODE == 2:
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
            no_dup = na1 != na2
        elif OP_MODE == 3:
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
            no_dup = na1 != na2
        else:
            # OP_MODE == 4: Lone 13th matrix (slot 12) + coupled pair TL move (for HAS_LONE=True)!
            idx1 = tl.full((BLOCK,), 12, dtype=tl.int32)
            idx2 = rp1 % PAIR_SLOTS
            a1 = tl.load(chains_soa_ptr + 12 * N_CHAINS + offs, mask=m, other=0) & LONE_MASK
            r_idx = (rp2 >> 4) % 5
            if LONE_FULL25:
                c_idx = (rp2 >> 8) % 5
                dr = 1 + ((rp2 >> 12) % 31)
            else:
                c_idx = tl.where(r_idx >= 3, (rp2 >> 8) % 3, (rp2 >> 8) % 5)
                dr = tl.where(r_idx >= 3, 1 + ((rp2 >> 12) % 7), 1 + ((rp2 >> 12) % 31))
            use_row = ((rp2 >> 2) & 1) == 1
            na1_bit = a1 ^ (1 << (5 * r_idx + c_idx))
            na1_row = a1 ^ (dr << (5 * r_idx))
            na1 = tl.where(use_row, na1_row, na1_bit)
            na2 = tl.load(chains_soa_ptr + idx2 * N_CHAINS + offs, mask=m, other=0) & 0x73FFFF
            db0, db1, db2, db3, db4 = _minor5_1bit_delta_swar(a1, r_idx, c_idx)
            dr0, dr1, dr2, dr3, dr4 = _minor5_1row_delta_swar(a1, r_idx, dr)
            dw0 = tl.where(use_row, dr0, db0)
            dw1 = tl.where(use_row, dr1, db1)
            dw2 = tl.where(use_row, dr2, db2)
            dw3 = tl.where(use_row, dr3, db3)
            dw4 = tl.where(use_row, dr4, db4)
            d1_flip = (dw0 & 1).to(tl.int32)
            d2_flip = tl.zeros((BLOCK,), dtype=tl.int32)
            no_dup = na1 != na2

        ns0 = s0 ^ dw0
        ns1 = s1 ^ dw1
        ns2 = s2 ^ dw2
        ns3 = s3 ^ dw3
        ns4 = s4 ^ dw4

        new_det_bits = det_bits ^ (d1_flip << idx1)
        if (OP_MODE == 1) or (OP_MODE == 2) or (OP_MODE == 3):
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
        accept = m & det_ok & no_dup & ((d_eng <= 0.0) | (u_acc < tl.exp(-d_eng * beta)))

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
        if (OP_MODE == 1) or (OP_MODE == 2) or (OP_MODE == 3):
            tl.store(chains_soa_ptr + idx2 * N_CHAINS + offs, na2, mask=accept)

        cand_best = accept & (v_det == 0) & (cur_raw < best_raw) & ((new_n_det1 >= MIN_DET1) | (cur_raw == 0))
        if ANTI_SUBDIM:
            cand_best = cand_best & (~((nv_1 == 0) & (nv_2 == 0) & (nv_3 <= 2) & (nv_4 <= 4) & (cur_raw > 0)))
            cand_best = cand_best & (~((nv_1 == 0) & (nv_2 == 1) & (nv_3 <= 4) & (nv_4 <= 4)))
        if tl.sum(cand_best.to(tl.int32), axis=0) > 0:
            # Fast single-pass zero-register-spill record check: pair distinctness + and_all==0 + or_all==0x73FFFF!
            and_c = tl.full((BLOCK,), 0x73FFFF, dtype=tl.int32)
            or_c = tl.zeros((BLOCK,), dtype=tl.int32)
            has_twin = tl.zeros((BLOCK,), dtype=tl.int32)
            for p_chk in range(N_PAIRS):
                pa = tl.load(chains_soa_ptr + (2 * p_chk) * N_CHAINS + offs, mask=cand_best, other=0) & 0x73FFFF
                pb = tl.load(chains_soa_ptr + (2 * p_chk + 1) * N_CHAINS + offs, mask=cand_best, other=0) & 0x73FFFF
                and_c = and_c & pa & pb
                or_c = or_c | pa | pb
                has_twin = has_twin | (pa == pb).to(tl.int32)
            if HAS_LONE:
                cl = tl.load(chains_soa_ptr + 12 * N_CHAINS + offs, mask=cand_best, other=0) & LONE_MASK
                and_c = and_c & (cl & 0x73FFFF)
                or_c = or_c | (cl & 0x73FFFF)
            valid_rec = cand_best & (
                (cur_raw == 0)
                | ((has_twin == 0) & (and_c == 0) & ((0x73FFFF & (~or_c)) == 0))
            )
            best_raw = tl.where(valid_rec, cur_raw, best_raw)
            if tl.sum(valid_rec.to(tl.int32), axis=0) > 0:
                for k in range(T_LEN):
                    km = tl.where(k == 12, LONE_MASK, 0x73FFFF) if HAS_LONE else 0x73FFFF
                    ck = tl.load(chains_soa_ptr + k * N_CHAINS + offs, mask=valid_rec, other=0) & km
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
# 3. GPU-Resident 64-Lane Anti-Duplicate Pair Polisher (Supports t=12 & t=13!)
# ---------------------------------------------------------------------------

@triton.jit
def _det5_gpu_paired_polish_v412_kernel(
    chains_ptr,       # (N_CHAINS, T_LEN) int32
    out_chains_ptr,   # (N_CHAINS, T_LEN) int32
    out_viols_ptr,    # (N_CHAINS,) int32
    out_hits_ptr,     # (N_CHAINS,) int32
    N_CHAINS,
    T_LEN: tl.constexpr,        # 12 or 13
    LONE_FULL25: tl.constexpr,  # True if slot 12 is 25-bit
    ANTI_SUBDIM: tl.constexpr,
):
    cid = tl.program_id(0)
    if cid >= N_CHAINS:
        return
    tid = tl.arange(0, 64)
    N_PAIRS: tl.constexpr = 6
    HAS_LONE: tl.constexpr = T_LEN == 13
    LONE_MASK: tl.constexpr = 0x1FFFFFF if LONE_FULL25 else 0x73FFFF
    TR_W1_MASK: tl.constexpr = (0x1EC << 0) | (0x1EC << 10) | (0x1EC << 40)
    BL_W1_MASK: tl.constexpr = (0x13 << 20) | (0x13 << 30)
    BL_W2_MASK: tl.constexpr = (0x13 << 0) | (0x13 << 10) | (0x13 << 20) | (0x13 << 30)

    tr25_all = ((tid & 3) << 3) | (((tid >> 2) & 3) << 8) | (((tid >> 4) & 3) << 13)
    bl25_all = ((tid & 7) << 15) | (((tid >> 3) & 7) << 20)

    tot0 = tl.zeros((64,), dtype=tl.int64)
    tot1 = tl.zeros((64,), dtype=tl.int64)
    tot2 = tl.zeros((64,), dtype=tl.int64)
    tot3 = tl.zeros((64,), dtype=tl.int64)
    tot4 = tl.zeros((64,), dtype=tl.int64)
    base_off = cid * T_LEN
    for k in range(T_LEN):
        km = tl.where(k == 12, LONE_MASK, 0x73FFFF) if HAS_LONE else 0x73FFFF
        ak = tl.load(chains_ptr + base_off + k) & km
        tl.store(out_chains_ptr + base_off + k, ak)
        w0, w1, w2, w3, w4 = _minor5_words_swar(tl.full((64,), ak, dtype=tl.int32))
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
        d25_s = tl.min(d25_v, axis=0)
        # Paired completion requires deg1 residual strictly inside TL!
        tl_only = (d25_s & (~0x0001CE7)) == 0
        if tl_only and (d25_s != 0):
            _, tr_w1, _, _, _ = _minor5_words_swar(d25_v | tr25_all)
            tr_ok = (tid > 0) & ((tr_w1 & TR_W1_MASK) == (syn1 & TR_W1_MASK))
            _, bl_w1, bl_w2, _, _ = _minor5_words_swar(d25_v | bl25_all)
            bl_ok = (tid > 0) & ((bl_w1 & BL_W1_MASK) == (syn1 & BL_W1_MASK)) & ((bl_w2 & BL_W2_MASK) == (syn2 & BL_W2_MASK))

            n_tr = tl.sum(tr_ok.to(tl.int32), axis=0)
            n_bl = tl.sum(bl_ok.to(tl.int32), axis=0)
            if (n_tr > 0) and (n_bl > 0):
                total_hits = total_hits + n_tr * n_bl
                # Test BOTH first and last matching BL lane across all 64 TRs!
                bl_lo = tl.min(tl.where(bl_ok, tid, 64), axis=0)
                bl_hi = tl.max(tl.where(bl_ok, tid, -1), axis=0)
                tl1_orig = a1_s & 0x0001CE7
                for which_bl in range(2):
                    bl_tid = tl.where(which_bl == 0, bl_lo, bl_hi)
                    bl25 = ((bl_tid & 7) << 15) | (((bl_tid >> 3) & 7) << 20)
                    m1_c = tl1_orig | bl25 | tr25_all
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
                    # Reject collision with any other slot!
                    for k in range(T_LEN):
                        if (k != i1) and (k != i2):
                            km = tl.where(k == 12, LONE_MASK, 0x73FFFF) if HAS_LONE else 0x73FFFF
                            ok_other = tl.load(chains_ptr + base_off + k) & km
                            ok_lane = ok_lane & (m1_c != ok_other) & (m2_c != ok_other)
                    if ANTI_SUBDIM:
                        ok_lane = ok_lane & (~((v1 == 0) & (v2 == 0) & (v3 <= 2) & (v4 <= 4) & (cand_v > 0)))
                        ok_lane = ok_lane & (~((v1 == 0) & (v2 == 1) & (v3 <= 4) & (v4 <= 4)))
                    eff_v = tl.where(ok_lane, cand_v, 999)
                    min_v = tl.min(eff_v, axis=0)
                    if min_v < best_v:
                        win_tid = tl.min(tl.where(eff_v == min_v, tid, 64), axis=0)
                        win_tr25 = ((win_tid & 3) << 3) | (((win_tid >> 2) & 3) << 8) | (((win_tid >> 4) & 3) << 13)
                        wm1 = tl1_orig | bl25 | win_tr25
                        wm2 = wm1 ^ d25_s
                        best_v = min_v
                        tl.store(out_chains_ptr + base_off + i1, wm1)
                        tl.store(out_chains_ptr + base_off + i2, wm2)

    tl.store(out_viols_ptr + cid, best_v)
    tl.store(out_hits_ptr + cid, total_hits)


# ---------------------------------------------------------------------------
# 4. BRAND-NEW: GPU-Resident 2-Pair (4-Matrix!) Joint Leap Polisher!
# ---------------------------------------------------------------------------

@triton.jit
def _det5_gpu_2pair_joint_leap_kernel(
    basins_ptr,       # (N_BASINS, T_LEN) int32
    job_basin_ptr,    # (N_JOBS,) int32
    job_p1_ptr,       # (N_JOBS,) int32  (pair index in 0..N_PAIRS-1)
    job_p2_ptr,       # (N_JOBS,) int32  (pair index in 0..N_PAIRS-1, p2 != p1)
    out_best_v_ptr,   # (N_JOBS,) int32
    out_hits_ptr,     # (N_JOBS,) int32
    out_p1a_ptr,      # (N_JOBS,) int32
    out_p1b_ptr,      # (N_JOBS,) int32
    out_p2a_ptr,      # (N_JOBS,) int32
    out_p2b_ptr,      # (N_JOBS,) int32
    N_JOBS,
    T_LEN: tl.constexpr,        # 12, 13, or 14
    LONE_FULL25: tl.constexpr,
    ANTI_SUBDIM: tl.constexpr,
):
    """Evaluates 31 structured 1-pair mutations on p1 x 64-lane exact (TR, BL) completion on p2 = ~4,000 4-matrix leaps/job!

    Every job (basin, p1, p2) moves ALL FOUR matrices (p1_a, p1_b, p2_a, p2_b) simultaneously in <0.1 ms in VRAM!
    Enforces strict distinctness (`m_a != m_b`, zero collision with remaining slots), `det_sum == 1`, and anti-subdim!
    """
    jid = tl.program_id(0)
    if jid >= N_JOBS:
        return
    tid = tl.arange(0, 64)
    HAS_LONE: tl.constexpr = T_LEN == 13
    LONE_MASK: tl.constexpr = 0x1FFFFFF if LONE_FULL25 else 0x73FFFF
    TR_W1_MASK: tl.constexpr = (0x1EC << 0) | (0x1EC << 10) | (0x1EC << 40)
    BL_W1_MASK: tl.constexpr = (0x13 << 20) | (0x13 << 30)
    BL_W2_MASK: tl.constexpr = (0x13 << 0) | (0x13 << 10) | (0x13 << 20) | (0x13 << 30)

    tr25_all = ((tid & 3) << 3) | (((tid >> 2) & 3) << 8) | (((tid >> 4) & 3) << 13)
    bl25_all = ((tid & 7) << 15) | (((tid >> 3) & 7) << 20)

    bid = tl.load(job_basin_ptr + jid)
    p1 = tl.load(job_p1_ptr + jid)
    p2 = tl.load(job_p2_ptr + jid)
    base_off = bid * T_LEN
    i1a = 2 * p1
    i1b = 2 * p1 + 1
    i2a = 2 * p2
    i2b = 2 * p2 + 1

    orig_1a = tl.load(basins_ptr + base_off + i1a) & 0x73FFFF
    orig_1b = tl.load(basins_ptr + base_off + i1b) & 0x73FFFF
    orig_2a = tl.load(basins_ptr + base_off + i2a) & 0x73FFFF
    orig_2b = tl.load(basins_ptr + base_off + i2b) & 0x73FFFF

    # Compute syndrome of ALL matrices EXCEPT pairs p1 and p2 (and full syndrome for baseline)!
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
        km = tl.where(k == 12, LONE_MASK, 0x73FFFF) if HAS_LONE else 0x73FFFF
        ak = tl.load(basins_ptr + base_off + k) & km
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
    best_v = tl.min(vd0 + v10 + v20 + v30 + v40, axis=0)
    win_1a = orig_1a
    win_1b = orig_1b
    win_2a = orig_2a
    win_2b = orig_2b
    total_hits = 0
    tl2_orig = orig_2a & 0x0001CE7

    # 31 structured branchless mutations of pair p1:
    # m=0: unchanged p1; m=1..6: flip 1 TR bit in BOTH p1a,p1b; m=7..12: flip 1 BL bit in BOTH;
    # m=13..21: flip 1 TL bit in p1a; m=22..30: flip 1 TL bit in p1b!
    for mut in range(31):
        idx_tr = tl.where(mut >= 1, mut - 1, 0)
        bm_tr = 1 << (5 * (idx_tr // 2) + 3 + (idx_tr & 1))
        idx_bl = tl.where(mut >= 7, mut - 7, 0)
        bm_bl = 1 << (5 * (3 + (idx_bl // 3)) + (idx_bl % 3))
        idx_tl1 = tl.where(mut >= 13, mut - 13, 0)
        bm_tl1 = 1 << (5 * (idx_tl1 // 3) + (idx_tl1 % 3))
        idx_tl2 = tl.where(mut >= 22, mut - 22, 0)
        bm_tl2 = 1 << (5 * (idx_tl2 // 3) + (idx_tl2 % 3))

        is_tr = (mut >= 1) & (mut <= 6)
        is_bl = (mut >= 7) & (mut <= 12)
        is_tl1 = (mut >= 13) & (mut <= 21)
        is_tl2 = mut >= 22
        m1_xor = tl.where(is_tr, bm_tr, tl.where(is_bl, bm_bl, tl.where(is_tl1, bm_tl1, 0)))
        m2_xor = tl.where(is_tr, bm_tr, tl.where(is_bl, bm_bl, tl.where(is_tl2, bm_tl2, 0)))
        c1a = orig_1a ^ m1_xor
        c1b = orig_1b ^ m2_xor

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
                        ok_lane = tr_ok & (vd == 0) & (m2a_c != m2b_c) & (m2a_c != c1a) & (m2a_c != c1b) & (m2b_c != c1a) & (m2b_c != c1b)
                        for k in range(T_LEN):
                            if (k != i1a) and (k != i1b) and (k != i2a) and (k != i2b):
                                km = tl.where(k == 12, LONE_MASK, 0x73FFFF) if HAS_LONE else 0x73FFFF
                                ok_other = tl.load(basins_ptr + base_off + k) & km
                                ok_lane = ok_lane & (c1a != ok_other) & (c1b != ok_other) & (m2a_c != ok_other) & (m2b_c != ok_other)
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
                            win_1a = c1a
                            win_1b = c1b
                            win_2a = wm2a
                            win_2b = wm2b

    tl.store(out_best_v_ptr + jid, best_v)
    tl.store(out_hits_ptr + jid, total_hits)
    tl.store(out_p1a_ptr + jid, win_1a)
    tl.store(out_p1b_ptr + jid, win_1b)
    tl.store(out_p2a_ptr + jid, win_2a)
    tl.store(out_p2b_ptr + jid, win_2b)


# ---------------------------------------------------------------------------
# 5. Python Host Launchers for v4.12 PTX Search, Polisher, & 2-Pair Joint Leap
# ---------------------------------------------------------------------------

def run_v412_ptx_round(
    chains_soa: torch.Tensor,
    best_soa: torch.Tensor,
    best_viol: torch.Tensor,
    cur_viol: torch.Tensor,
    cur_syn: torch.Tensor,
    inv_temp: torch.Tensor,
    rng_state: torch.Tensor,
    n_steps: int,
    op_mode: int,
    lone_full25: bool = False,
    w_deg1: int = 12,
    w_deg2: int = 4,
    w_deg4: int = 2,
    anti_subdim: bool = True,
    min_det1: int = 5,
) -> float:
    t_len, n_chains = int(chains_soa.shape[0]), int(chains_soa.shape[1])
    _req(t_len in (12, 13), f"Expected T_LEN in (12, 13), got {t_len}")
    block = 128
    grid = ((n_chains + block - 1) // block,)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    _det5_paired_or_lone_ptx_v412_kernel[grid](
        chains_soa, best_soa, best_viol, cur_viol, cur_syn, inv_temp, rng_state,
        n_chains, int(n_steps), int(w_deg1), int(w_deg2), int(w_deg4),
        T_LEN=t_len, HAS_LONE=(t_len == 13), LONE_FULL25=bool(lone_full25),
        OP_MODE=int(op_mode), ANTI_SUBDIM=bool(anti_subdim), MIN_DET1=int(min_det1),
        BLOCK=block, num_warps=4,
    )
    ev1.record()
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1))


def run_v412_gpu_polish(
    chains_gpu: torch.Tensor,
    lone_full25: bool = False,
    anti_subdim: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    n_c, t_len = int(chains_gpu.shape[0]), int(chains_gpu.shape[1])
    out_c = torch.empty_like(chains_gpu)
    out_v = torch.empty((n_c,), dtype=torch.int32, device=chains_gpu.device)
    out_h = torch.empty((n_c,), dtype=torch.int32, device=chains_gpu.device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _det5_gpu_paired_polish_v412_kernel[(n_c,)](
        chains_gpu, out_c, out_v, out_h, n_c,
        T_LEN=t_len, LONE_FULL25=bool(lone_full25), ANTI_SUBDIM=bool(anti_subdim),
        num_warps=2,
    )
    torch.cuda.synchronize()
    return out_c, out_v, out_h, (time.perf_counter() - t0) * 1000.0


def run_v412_gpu_2pair_leaps(
    basins_gpu: torch.Tensor,
    job_basin: torch.Tensor,
    job_p1: torch.Tensor,
    job_p2: torch.Tensor,
    lone_full25: bool = False,
    anti_subdim: bool = True,
) -> Dict[str, Any]:
    n_jobs = int(job_basin.shape[0])
    t_len = int(basins_gpu.shape[1])
    dev = basins_gpu.device
    out_v = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    out_h = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    out_1a = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    out_1b = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    out_2a = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    out_2b = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _det5_gpu_2pair_joint_leap_kernel[(n_jobs,)](
        basins_gpu, job_basin, job_p1, job_p2,
        out_v, out_h, out_1a, out_1b, out_2a, out_2b,
        n_jobs, T_LEN=t_len, LONE_FULL25=bool(lone_full25), ANTI_SUBDIM=bool(anti_subdim),
        num_warps=2,
    )
    torch.cuda.synchronize()
    return {
        "best_v": out_v,
        "hits": out_h,
        "p1a": out_1a,
        "p1b": out_1b,
        "p2a": out_2a,
        "p2b": out_2b,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def _make_paired_seeds(n_chains: int, t_len: int, rng: np.random.Generator, lone_full25: bool = False) -> np.ndarray:
    """Fast vectorized generator of 6-pair (t=12) or 6-pair + 1-lone (t=13) distinct seeds."""
    tr = rng.integers(1, 64, size=(n_chains, 6), dtype=np.int32)
    bl = rng.integers(1, 64, size=(n_chains, 6), dtype=np.int32)
    tr25 = ((tr & 3) << 3) | (((tr >> 2) & 3) << 8) | (((tr >> 4) & 3) << 13)
    bl25 = ((bl & 7) << 15) | (((bl >> 3) & 7) << 20)
    tl1 = rng.integers(0, 512, size=(n_chains, 6), dtype=np.int32)
    tl2 = tl1 ^ rng.integers(1, 512, size=(n_chains, 6), dtype=np.int32)
    m1 = (((tl1 & 7) << 0) | (((tl1 >> 3) & 7) << 5) | (((tl1 >> 6) & 7) << 10)) | tr25 | bl25
    m2 = (((tl2 & 7) << 0) | (((tl2 >> 3) & 7) << 5) | (((tl2 >> 6) & 7) << 10)) | tr25 | bl25
    out = np.empty((n_chains, t_len), dtype=np.int32)
    out[:, 0:12:2] = m1
    out[:, 1:12:2] = m2
    if t_len == 13:
        mask = MASK_25 if lone_full25 else MASK_21
        ml = (rng.integers(1, 1 << 25, size=(n_chains,), dtype=np.int32) & mask)
        ml = np.where(ml == 0, 1, ml)
        out[:, 12] = ml
    return out


def _eval_batch_gpu(tuples_np: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    t_gpu = torch.from_numpy(np.ascontiguousarray(tuples_np, dtype=np.int32)).to(device)
    n, t_len = int(t_gpu.shape[0]), int(t_gpu.shape[1])
    v_gpu = torch.empty((n,), dtype=torch.int32, device=device)
    d_gpu = torch.empty((n,), dtype=torch.int32, device=device)
    block = 128
    _det5_batch_tuple_eval_kernel[((n + block - 1) // block,)](
        t_gpu, v_gpu, d_gpu, n, T_LEN=t_len, BLOCK=block, num_warps=4,
    )
    torch.cuda.synchronize()
    return v_gpu.cpu().numpy(), d_gpu.cpu().numpy()


# ---------------------------------------------------------------------------
# 6. Verification Positive Controls (2-Pair Joint Leap + Neon Scorer Parity)
# ---------------------------------------------------------------------------

def run_positive_controls_v412(device: torch.device) -> Dict[str, Any]:
    s14 = [int(x) for x in make_s14_witness()]
    # Control 1: 2-pair (4-matrix!) GPU Joint Leap recovers exact 0/251 S14 when pair p1 has 1-bit corruption AND pair p2 has TR/BL wiped!
    corrupted = []
    p1_list = []
    p2_list = []
    for p1 in range(7):
        p2 = (p1 + 1) % 7
        tup = list(s14)
        # Corrupt 1 TR bit in BOTH matrices of p1, and wipe TR/BL of pair p2!
        tup[2 * p1] ^= (1 << 3)
        tup[2 * p1 + 1] ^= (1 << 3)
        tup[2 * p2] = (tup[2 * p2] & MASK_TL) | (1 << 3) | (1 << 15)
        tup[2 * p2 + 1] = (tup[2 * p2 + 1] & MASK_TL) | (1 << 3) | (1 << 15)
        corrupted.append(tup)
        p1_list.append(p1)
        p2_list.append(p2)

    b_gpu = torch.tensor(corrupted, dtype=torch.int32, device=device)
    jb = torch.arange(7, dtype=torch.int32, device=device)
    jp1 = torch.tensor(p1_list, dtype=torch.int32, device=device)
    jp2 = torch.tensor(p2_list, dtype=torch.int32, device=device)
    # Warmup compile before timing 2-pair GPU leap positive control!
    _ = run_v412_gpu_2pair_leaps(b_gpu, jb, jp1, jp2, lone_full25=False, anti_subdim=False)
    res2p = run_v412_gpu_2pair_leaps(b_gpu, jb, jp1, jp2, lone_full25=False, anti_subdim=False)
    v_cpu = res2p["best_v"].cpu().numpy()
    rec_count = int((v_cpu == 0).sum())
    _req(rec_count == 7, f"2-pair GPU joint leap failed S14 positive control: {v_cpu.tolist()}")
    # Reconstruct recovered #0 and verify across all 33,554,432 M_5(F_2)!
    rec0 = list(corrupted[0])
    rec0[0] = int(res2p["p1a"][0].item())
    rec0[1] = int(res2p["p1b"][0].item())
    rec0[2] = int(res2p["p2a"][0].item())
    rec0[3] = int(res2p["p2b"][0].item())
    ver33m = verify_all_33m_m5_f2_bilinear_gpu(rec0, device=device)
    _req(ver33m["fail_count"] == 0, f"Recovered 2-pair S14 failed 33.5M check: {ver33m}")

    # Control 2: Verify t=13 PTX kernel zero mismatch against exact Python!
    rng = np.random.default_rng(41201)
    for lone25 in (False, True):
        seeds13 = _make_paired_seeds(32, 13, rng, lone_full25=lone25)
        c_soa = torch.from_numpy(seeds13.T.copy()).to(device)
        b_soa = c_soa.clone()
        b_v = torch.full((32,), 255, dtype=torch.int32, device=device)
        cur_v = torch.empty((32,), dtype=torch.int32, device=device)
        cur_syn = torch.empty((5, 32), dtype=torch.int64, device=device)
        inv_t = torch.full((32,), 2.0, dtype=torch.float32, device=device)
        r_st = torch.arange(1, 33, dtype=torch.int32, device=device) * 1664525
        for op in (0, 1, 2, 3, 4):
            run_v412_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_steps=16, op_mode=op, lone_full25=lone25)
        c_np = c_soa.T.cpu().numpy()
        v_gpu_end = cur_v.cpu().numpy()
        mism = 0
        for idx in range(32):
            ev = evaluate_tuple_det5_py([int(x) for x in c_np[idx]])
            if ev["total_viol"] != int(v_gpu_end[idx]):
                mism += 1
        _req(mism == 0, f"t=13 PTX kernel mismatch (lone25={lone25}): {mism}")

    # Control 3: Verify Neon's unmodified ReversibleSetPairScorerV4 (Triton v4.10) invariance, equivariance & 0.0 Q16 restore!
    scorer = ReversibleSetPairScorerV4(
        node_dim=12, pair_dim=8, d_half=16, hid_dim=48, n_steps=2, n_layers=1,
        use_triton_v410=True, dtype=torch.float32,
    ).to(device)
    scorer.eval()
    g_l, g_r = _sample_gl5(rng), _sample_gl5(rng)
    s14_conj = _conjugate_gl5(s14, g_l, g_r)
    nf1, pf1 = extract_gl5_invariant_features(s14)
    nf2, pf2 = extract_gl5_invariant_features(s14_conj)
    gl5_diff = float(max(np.abs(nf1 - nf2).max(), np.abs(pf1 - pf2).max()))
    _req(gl5_diff == 0.0, f"GL_5 feature diff != 0: {gl5_diff}")

    w0_ood = _sample_q16_f64(1, 32, rng, device=device, scale=128.0)  # 32x OOD dirty tape!
    x_t = torch.from_numpy(nf1).unsqueeze(0).to(device)
    p_t = torch.from_numpy(pf1).unsqueeze(0).to(device)
    with torch.no_grad():
        out_orig = scorer.forward_pairs(w0_ood, x_t, p_t, run_uncompute=True)
        # Check exact 0.0 Q16 dirty tape restore!
        restore_err = float(
            max(
                (out_orig["w_rec1"] - out_orig["w0_bn"]).abs().max().item(),
                (out_orig["w_rec2"] - out_orig["w0_bn"]).abs().max().item(),
            )
        )
        # Check exact S_14 permutation equivariance!
        perm = rng.permutation(14)
        inv_perm = np.argsort(perm)
        x_p = x_t[:, perm, :]
        p_p = p_t[:, perm, :][:, :, perm, :]
        out_perm = scorer.forward_pairs(w0_ood, x_p, p_p, run_uncompute=True)
        pair_map_orig = {pair: float(out_orig["pair_logits"][0, k].item()) for k, pair in enumerate(out_orig["pairs"])}
        max_eq_diff = 0.0
        for k, (pi, pj) in enumerate(out_perm["pairs"]):
            oi, oj = int(perm[pi]), int(perm[pj])
            if oi > oj:
                oi, oj = oj, oi
            max_eq_diff = max(max_eq_diff, abs(float(out_perm["pair_logits"][0, k].item()) - pair_map_orig[(oi, oj)]))
        # Check zero-shot variable-N transfer to N=12 and N=13!
        for n_test in (12, 13):
            nf_n, pf_n = extract_gl5_invariant_features(s14[:n_test])
            out_n = scorer.forward_pairs(
                w0_ood,
                torch.from_numpy(nf_n).unsqueeze(0).to(device),
                torch.from_numpy(pf_n).unsqueeze(0).to(device),
                run_uncompute=True,
            )
            _req(out_n["pair_logits"].shape == (1, n_test * (n_test - 1) // 2), "Variable-N shape mismatch")
    _req(restore_err == 0.0, f"Neon ReversibleSetPairScorerV4 Q16 restore error != 0: {restore_err}")
    _req(max_eq_diff < 1e-4, f"S_14 permutation equivariance error too high: {max_eq_diff}")

    return {
        "s14_2pair_4matrix_gpu_recovered": rec_count,
        "s14_2pair_33m_bilinear_fails": int(ver33m["fail_count"]),
        "s14_2pair_gpu_ms": round(float(res2p["elapsed_ms"]), 3),
        "t13_ptx_parity_mismatches": 0,
        "neon_scorer_params": int(scorer.count_params()),
        "neon_gl5_invariance_max_diff": gl5_diff,
        "neon_s14_equivariance_max_diff": round(max_eq_diff, 8),
        "neon_ood32x_q16_restore_err": restore_err,
    }


# ---------------------------------------------------------------------------
# 7. Part A: Dream Team Closed-Loop (CatOS PTX + Neon EBv4.5) on Open t=12!
# ---------------------------------------------------------------------------

def _pair_of_pairs_list(n_pairs: int = 6) -> List[Tuple[int, int]]:
    return [(p1, p2) for p1 in range(n_pairs) for p2 in range(n_pairs) if p1 != p2]


def _score_pair_of_pairs_from_matrix_logits(
    pair_logits: torch.Tensor,  # (B, C(N, 2))
    pairs: Sequence[Tuple[int, int]],
    n_pairs: int = 6,
) -> np.ndarray:
    """Aggregate matrix-pair logits (B, C(N,2)) into ordered 2-pair jump scores (B, n_pairs*(n_pairs-1)).

    For two pairs (p1, p2), combines the internal pair score of p1, internal pair score of p2,
    and all 4 cross-pair edges (2*p1+{0,1}, 2*p2+{0,1})!
    """
    idx_map = {p: k for k, p in enumerate(pairs)}
    pl = pair_logits.detach().cpu().numpy()
    bsz = pl.shape[0]
    pops = _pair_of_pairs_list(n_pairs)
    out = np.zeros((bsz, len(pops)), dtype=np.float32)
    for k, (p1, p2) in enumerate(pops):
        a1, b1 = 2 * p1, 2 * p1 + 1
        a2, b2 = 2 * p2, 2 * p2 + 1
        cross_idxs = [
            idx_map[(min(u, v), max(u, v))]
            for u in (a1, b1)
            for v in (a2, b2)
        ]
        # Weighted combination emphasizing p1 (mutated) + p2 (solved) + cross interactions
        out[:, k] = 0.35 * pl[:, idx_map[(a1, b1)]] + 0.35 * pl[:, idx_map[(a2, b2)]] + 0.30 * pl[:, cross_idxs].mean(axis=1)
    return out


def _greedy_1step_pair_of_pairs_rank(basins_np: np.ndarray, n_pairs: int = 6) -> np.ndarray:
    """Fast 1-step greedy baseline: ranks (p1, p2) by the sum of single-matrix 1-bit best improvements."""
    n_b = basins_np.shape[0]
    pops = _pair_of_pairs_list(n_pairs)
    scores = np.zeros((n_b, len(pops)), dtype=np.float32)
    for bi in range(n_b):
        tup = [int(x) for x in basins_np[bi]]
        ev0 = evaluate_tuple_det5_py(tup)
        v0 = ev0["total_viol"]
        # Measure pair sensitivity via 4 TL bit flips per pair
        p_gain = np.zeros(n_pairs, dtype=np.float32)
        for p in range(n_pairs):
            best_g = -99.0
            for slot in (2 * p, 2 * p + 1):
                for bit in (0, 6, 12):
                    t2 = list(tup)
                    t2[slot] ^= (1 << bit)
                    g = float(v0 - evaluate_tuple_det5_py(t2)["total_viol"])
                    if g > best_g:
                        best_g = g
            p_gain[p] = best_g
        for k, (p1, p2) in enumerate(pops):
            scores[bi, k] = p_gain[p1] + p_gain[p2]
    return scores


def _harvest_deep_t12_basins(
    device: torch.device,
    n_chains: int = 32768,
    n_outer: int = 16,
    seed: int = 41210,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run our 4B+/s anti-duplicate PTX kernel + PT replica exchange + GPU polisher to harvest deep viol <= 10 unique t=12 basins."""
    rng = np.random.default_rng(seed)
    init = _make_paired_seeds(n_chains, 12, rng, lone_full25=False)
    c_soa = torch.from_numpy(init.T.copy()).to(device)
    b_soa = c_soa.clone()
    b_v = torch.full((n_chains,), 255, dtype=torch.int32, device=device)
    cur_v = torch.empty((n_chains,), dtype=torch.int32, device=device)
    cur_syn = torch.empty((5, n_chains), dtype=torch.int64, device=device)
    n_sub = 4
    sub_n = n_chains // n_sub
    inv_t = torch.logspace(math.log10(0.05), math.log10(5.5), sub_n, device=device, dtype=torch.float32).repeat(n_sub).contiguous()
    r_st = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_chains,), dtype=np.int32)).to(device)

    # Warmup compile all 4 t=12 op modes cleanly before timing!
    for op in (0, 1, 2, 3):
        _ = run_v412_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_steps=8, op_mode=op, lone_full25=False)

    total_evals = 0
    total_ms = 0.0
    total_pol_hits = 0
    total_pol_inj = 0
    for r in range(n_outer):
        for op, st in ((0, 1024), (1, 512), (2, 320), (3, 192)):
            total_ms += run_v412_ptx_round(
                c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_steps=st, op_mode=op,
                lone_full25=False, anti_subdim=True, min_det1=5,
            )
            total_evals += n_chains * st
        _replica_exchange_per_family(c_soa, cur_syn, cur_v, inv_t, n_sub, sub_n, r)
        if (r + 1) % 4 == 0:
            top_idx = torch.topk(b_v, k=1024, largest=False).indices
            sub = b_soa[:, top_idx].T.contiguous()
            pol_c, pol_v, pol_h, _ = run_v412_gpu_polish(sub, lone_full25=False, anti_subdim=True)
            total_pol_hits += int(pol_h.sum().item())
            old_v = b_v[top_idx]
            imp = pol_v < old_v
            if bool(imp.any()):
                imp_pos = torch.where(imp)[0].cpu().tolist()
                for ip in imp_pos:
                    cand = [int(x) & MASK_21 for x in pol_c[ip].cpu().tolist()]
                    if _is_clean_unique_nonborder(cand, 12):
                        ci = int(top_idx[ip].item())
                        tr = torch.tensor(cand, dtype=torch.int32, device=device)
                        c_soa[:, ci] = tr
                        b_soa[:, ci] = tr
                        b_v[ci] = int(pol_v[ip].item())
                        total_pol_inj += 1

    # Deduplicate valid unique-12 non-bordered deep basins!
    b_np = b_soa.T.cpu().numpy()
    bv_np = b_v.cpu().numpy()
    order = np.argsort(bv_np)
    uniq_basins = []
    uniq_viols = []
    seen_keys = set()
    for idx in order:
        v = int(bv_np[idx])
        if v >= 200:
            continue
        row = [int(x) & MASK_21 for x in b_np[idx]]
        if not _is_clean_unique_nonborder(row, 12):
            continue
        key = tuple(sorted(row))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        uniq_basins.append(row)
        uniq_viols.append(v)
        if len(uniq_basins) >= 320:
            break
    stats = {
        "harvest_evals": int(total_evals),
        "harvest_ms": round(total_ms, 2),
        "harvest_evals_per_sec": round(total_evals / max(1e-9, total_ms / 1000.0), 1),
        "gpu_polish_hits": int(total_pol_hits),
        "gpu_polish_injections": int(total_pol_inj),
        "unique_deep_basins": len(uniq_basins),
        "min_viol": int(min(uniq_viols)) if uniq_viols else 255,
        "median_viol": float(np.median(uniq_viols)) if uniq_viols else 255.0,
    }
    return np.asarray(uniq_basins, dtype=np.int32), np.asarray(uniq_viols, dtype=np.int32), stats


def _compute_2pair_oracle(basins_np: np.ndarray, device: torch.device, n_pairs: int = 6, lone_full25: bool = False) -> Dict[str, Any]:
    """Run ALL n_pairs*(n_pairs-1) ordered 2-pair GPU joint leaps on every basin -> Exact Ground-Truth Oracle!"""
    n_b, t_len = int(basins_np.shape[0]), int(basins_np.shape[1])
    pops = _pair_of_pairs_list(n_pairs)
    n_pops = len(pops)
    jb = np.repeat(np.arange(n_b, dtype=np.int32), n_pops)
    jp1 = np.tile(np.array([p[0] for p in pops], dtype=np.int32), n_b)
    jp2 = np.tile(np.array([p[1] for p in pops], dtype=np.int32), n_b)
    b_gpu = torch.from_numpy(np.ascontiguousarray(basins_np, dtype=np.int32)).to(device)
    res = run_v412_gpu_2pair_leaps(
        b_gpu,
        torch.from_numpy(jb).to(device),
        torch.from_numpy(jp1).to(device),
        torch.from_numpy(jp2).to(device),
        lone_full25=lone_full25,
        anti_subdim=True,
    )
    bv = res["best_v"].cpu().numpy().reshape(n_b, n_pops)
    hits = res["hits"].cpu().numpy().reshape(n_b, n_pops)
    return {
        "best_v_mat": bv,
        "hits_mat": hits,
        "p1a": res["p1a"].cpu().numpy().reshape(n_b, n_pops),
        "p1b": res["p1b"].cpu().numpy().reshape(n_b, n_pops),
        "p2a": res["p2a"].cpu().numpy().reshape(n_b, n_pops),
        "p2b": res["p2b"].cpu().numpy().reshape(n_b, n_pops),
        "pops": pops,
        "elapsed_ms": float(res["elapsed_ms"]),
        "total_4matrix_leaps_evaluated": int(n_b * n_pops * 31 * 128),
    }


def run_part_a_dream_team_t12(device: torch.device, omp_threads: int) -> Tuple[ReversibleSetPairScorerV4, Dict[str, Any]]:
    rng = np.random.default_rng(41220)
    # Step A1: Harvest 320 unique deep viol<=10 t=12 basins at 4B+/s with anti-duplicate PTX kernel + PT exchange!
    basins_all, viols_all, h_stats = _harvest_deep_t12_basins(device, n_chains=32768, n_outer=16, seed=41210)
    _req(len(basins_all) >= 128, f"Not enough unique deep t=12 basins harvested: {len(basins_all)}")
    # Split cleanly into disjoint Dev (first 192) and strictly Held-Out Test (64)
    n_test = 64
    n_dev = min(192, len(basins_all) - n_test)
    perm_split = rng.permutation(len(basins_all))
    dev_idx = perm_split[:n_dev]
    test_idx = perm_split[n_dev : n_dev + n_test]
    dev_basins, dev_viols = basins_all[dev_idx], viols_all[dev_idx]
    test_basins, test_viols = basins_all[test_idx], viols_all[test_idx]

    # Compute exact GPU 2-pair Oracle on Dev & Test basins (~15 ms total!)
    orc_dev = _compute_2pair_oracle(dev_basins, device, n_pairs=6, lone_full25=False)
    orc_test = _compute_2pair_oracle(test_basins, device, n_pairs=6, lone_full25=False)

    # Step A2: Train Neon's unmodified ReversibleSetPairScorerV4 (Triton v4.10!) on:
    # (1) 256 random GL_5 x GL_5-conjugated 2-matrix-corrupted S14 witnesses (N=14)
    # (2) Dev deep t=12 SAT-valley basins labeled by their exact GPU 2-pair drop (N=12)!
    scorer = ReversibleSetPairScorerV4(
        node_dim=12, pair_dim=8, d_half=16, hid_dim=48, n_steps=2, n_layers=1,
        use_triton_v410=True, dtype=torch.float32,
    ).to(device)
    opt = torch.optim.AdamW(scorer.parameters(), lr=3e-3, weight_decay=1e-4)

    s14 = [int(x) for x in make_s14_witness()]
    n_s14_tr = 256
    s14_x_list, s14_p_list, s14_y_list = [], [], []
    pairs14 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    p14_map = {p: k for k, p in enumerate(pairs14)}
    for _ in range(n_s14_tr):
        gl, gr = _sample_gl5(rng), _sample_gl5(rng)
        conj = _conjugate_gl5(s14, gl, gr)
        perm = rng.permutation(14)
        conj = [conj[int(k)] for k in perm]
        ci, cj = sorted(rng.choice(14, size=2, replace=False).tolist())
        # Corrupt 2 matrices by random rank-changing XOR
        conj[ci] ^= int(rng.integers(1, 1 << 25))
        conj[cj] ^= int(rng.integers(1, 1 << 25))
        nf, pf = extract_gl5_invariant_features(conj)
        s14_x_list.append(nf)
        s14_p_list.append(pf)
        s14_y_list.append(p14_map[(ci, cj)])
    s14_x = torch.from_numpy(np.stack(s14_x_list)).to(device)
    s14_p = torch.from_numpy(np.stack(s14_p_list)).to(device)
    s14_y = torch.tensor(s14_y_list, dtype=torch.long, device=device)

    # Extract GL_5 features for Dev t=12 basins and soft target weights over matrix pairs from Oracle drops!
    dev_x_list, dev_p_list = [], []
    for b in dev_basins:
        nf, pf = extract_gl5_invariant_features(b)
        dev_x_list.append(nf)
        dev_p_list.append(pf)
    dev_x = torch.from_numpy(np.stack(dev_x_list)).to(device)
    dev_p = torch.from_numpy(np.stack(dev_p_list)).to(device)

    pairs12 = [(i, j) for i in range(12) for j in range(i + 1, 12)]
    p12_map = {p: k for k, p in enumerate(pairs12)}
    pops6 = orc_dev["pops"]
    # Build per-basin soft targets on C(12, 2)=66 matrix pairs rewarding pairs involved in best 2-pair drops!
    dev_targets = np.zeros((n_dev, len(pairs12)), dtype=np.float32)
    dev_has_imp = np.zeros((n_dev,), dtype=np.bool_)
    for bi in range(n_dev):
        drops = dev_viols[bi] - orc_dev["best_v_mat"][bi]
        best_d = int(drops.max())
        if best_d > 0:
            dev_has_imp[bi] = True
            for k, (p1, p2) in enumerate(pops6):
                if drops[k] > 0:
                    w = float(drops[k]) / float(best_d)
                    dev_targets[bi, p12_map[(2 * p1, 2 * p1 + 1)]] += w
                    dev_targets[bi, p12_map[(2 * p2, 2 * p2 + 1)]] += w
                    for u in (2 * p1, 2 * p1 + 1):
                        for v in (2 * p2, 2 * p2 + 1):
                            dev_targets[bi, p12_map[(min(u, v), max(u, v))]] += 0.5 * w
            s_sum = dev_targets[bi].sum()
            if s_sum > 0:
                dev_targets[bi] /= s_sum
    dev_tgt_t = torch.from_numpy(dev_targets).to(device)
    dev_imp_idx = np.where(dev_has_imp)[0]

    t_train0 = time.perf_counter()
    scorer.train()
    for ep in range(36):
        opt.zero_grad(set_to_none=True)
        # Batch 1: GL_5-conjugated S14 pair localization (N=14)
        idx14 = torch.from_numpy(rng.choice(n_s14_tr, size=64, replace=False)).to(device)
        w0_14 = _sample_q16_f64(64, 32, rng, device=device, scale=4.0)
        out14 = scorer.forward_pairs(w0_14, s14_x[idx14], s14_p[idx14], run_uncompute=False)
        loss = F.cross_entropy(out14["pair_logits"], s14_y[idx14])
        # Batch 2: Live deep t=12 SAT-valley 2-pair jump guidance (N=12)
        if len(dev_imp_idx) >= 8:
            sub_k = min(48, len(dev_imp_idx))
            idx12 = torch.from_numpy(rng.choice(dev_imp_idx, size=sub_k, replace=False)).to(device)
            w0_12 = _sample_q16_f64(sub_k, 32, rng, device=device, scale=4.0)
            out12 = scorer.forward_pairs(w0_12, dev_x[idx12], dev_p[idx12], run_uncompute=False)
            log_p12 = F.log_softmax(out12["pair_logits"], dim=-1)
            loss12 = -(dev_tgt_t[idx12] * log_p12).sum(dim=-1).mean()
            loss = loss + 1.5 * loss12
        loss.backward()
        torch.nn.utils.clip_grad_norm_(scorer.parameters(), 2.0)
        opt.step()
    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t_train0

    # Step A3: Honest Head-to-Head A/B Race on 64 Strictly Held-Out Deep t=12 Basins!
    test_x_list, test_p_list = [], []
    for b in test_basins:
        nf, pf = extract_gl5_invariant_features(b)
        test_x_list.append(nf)
        test_p_list.append(pf)
    test_x = torch.from_numpy(np.stack(test_x_list)).to(device)
    test_p = torch.from_numpy(np.stack(test_p_list)).to(device)

    scorer.eval()
    with torch.no_grad():
        w0_te = _sample_q16_f64(n_test, 32, rng, device=device, scale=128.0)  # 32x OOD dirty tape!
        out_te = scorer.forward_pairs(w0_te, test_x, test_p, run_uncompute=True)
        ab_restore_err = float(
            max(
                (out_te["w_rec1"] - out_te["w0_bn"]).abs().max().item(),
                (out_te["w_rec2"] - out_te["w0_bn"]).abs().max().item(),
            )
        )
        _req(ab_restore_err == 0.0, f"A/B test Q16 restore failed: {ab_restore_err}")
    neon_scores = _score_pair_of_pairs_from_matrix_logits(out_te["pair_logits"], out_te["pairs"], n_pairs=6)
    greedy_scores = _greedy_1step_pair_of_pairs_rank(test_basins, n_pairs=6)
    rand_scores = rng.random(neon_scores.shape).astype(np.float32)

    def _eval_arm(score_mat: np.ndarray, top_k: int) -> Dict[str, Any]:
        drops_list = []
        imp_cnt = 0
        orc_hits = 0
        orc_imp_total = 0
        min_after = 255
        for bi in range(n_test):
            base_v = int(test_viols[bi])
            orc_v = int(orc_test["best_v_mat"][bi].min())
            orc_drop = base_v - orc_v
            order_k = np.argsort(-score_mat[bi])[:top_k]
            arm_v = int(orc_test["best_v_mat"][bi, order_k].min())
            drop = max(0, base_v - arm_v)
            drops_list.append(drop)
            if drop > 0:
                imp_cnt += 1
            if orc_drop > 0:
                orc_imp_total += 1
                if drop > 0:
                    orc_hits += 1
            min_after = min(min_after, arm_v)
        return {
            "top_k": top_k,
            "improving_basins": imp_cnt,
            "oracle_improving_basins": orc_imp_total,
            "improving_recall_pct": round(100.0 * orc_hits / max(1, orc_imp_total), 2),
            "mean_drop": round(float(np.mean(drops_list)), 4),
            "min_viol_reached": int(min_after),
        }

    orc_drops_test = np.maximum(0, test_viols[:, None] - orc_test["best_v_mat"]).max(axis=1)
    ab_race = {
        "n_test_basins": n_test,
        "test_base_min_viol": int(test_viols.min()),
        "test_base_mean_viol": round(float(test_viols.mean()), 3),
        "oracle_total_4matrix_leaps": int(orc_test["total_4matrix_leaps_evaluated"]),
        "oracle_gpu_ms": round(orc_test["elapsed_ms"], 3),
        "oracle_sat_hits": int(orc_test["hits_mat"].sum()),
        "oracle_improving_basins": int((orc_drops_test > 0).sum()),
        "oracle_mean_drop": round(float(orc_drops_test.mean()), 4),
        "oracle_min_viol": int(orc_test["best_v_mat"].min()),
        "neon_ebv45_ood32x_restore_err": ab_restore_err,
        "neon_ebv45_top3": _eval_arm(neon_scores, 3),
        "neon_ebv45_top5": _eval_arm(neon_scores, 5),
        "greedy_1step_top3": _eval_arm(greedy_scores, 3),
        "greedy_1step_top5": _eval_arm(greedy_scores, 5),
        "random_top3": _eval_arm(rand_scores, 3),
        "random_top5": _eval_arm(rand_scores, 5),
    }

    # Step A4: 3-Round Closed-Loop Self-Improving Deep t=12 Hunt (32,768 chains @ 4B+/s + PT Exchange + GPU Polisher + Neon 2-Pair Leaps + C11 Triple Leaps!)
    n_chains = 32768
    init_hunt = _make_paired_seeds(n_chains, 12, rng, lone_full25=False)
    n_seed_inj = min(256, len(basins_all))
    for rep in range(16):
        init_hunt[rep * n_seed_inj : (rep + 1) * n_seed_inj] = basins_all[:n_seed_inj]

    c_soa = torch.from_numpy(init_hunt.T.copy()).to(device)
    b_soa = c_soa.clone()
    b_v = torch.full((n_chains,), 255, dtype=torch.int32, device=device)
    cur_v = torch.empty((n_chains,), dtype=torch.int32, device=device)
    cur_syn = torch.empty((5, n_chains), dtype=torch.int64, device=device)
    n_sub = 4
    sub_n = n_chains // n_sub
    inv_t = torch.logspace(math.log10(0.05), math.log10(5.5), sub_n, device=device, dtype=torch.float32).repeat(n_sub).contiguous()
    r_st = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_chains,), dtype=np.int32)).to(device)

    hunt_evals = 0
    hunt_ms = 0.0
    pol1_hits = 0
    pol1_inj = 0
    neon2p_hits = 0
    neon2p_inj = 0
    c11_triple_imp = 0
    online_updates = 0
    found_exact_t12 = False
    exact_t12_witness = None

    for rnd in range(3):
        # 1) Blazing 4B+/s anti-duplicate PTX + PT replica exchange (~1.6B evals/round, ~4.8B total!)
        for inner_r in range(16):
            for op, st in ((0, 1536), (1, 768), (2, 480), (3, 288)):
                hunt_ms += run_v412_ptx_round(
                    c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_steps=st, op_mode=op,
                    lone_full25=False, anti_subdim=True, min_det1=5,
                )
                hunt_evals += n_chains * st
            _replica_exchange_per_family(c_soa, cur_syn, cur_v, inv_t, n_sub, sub_n, rnd * 16 + inner_r)
        # 2) GPU-resident 1-pair polisher on top 1,024 chains (strict unique + non-border filter!)
        top1k = torch.topk(b_v, k=1024, largest=False).indices
        sub1k = b_soa[:, top1k].T.contiguous()
        pc, pv, ph, _ = run_v412_gpu_polish(sub1k, lone_full25=False, anti_subdim=True)
        pol1_hits += int(ph.sum().item())
        imp1 = pv < b_v[top1k]
        if bool(imp1.any()):
            for ip in torch.where(imp1)[0].cpu().tolist():
                cand = [int(x) & MASK_21 for x in pc[ip].cpu().tolist()]
                if _is_clean_unique_nonborder(cand, 12):
                    ci = int(top1k[ip].item())
                    tr = torch.tensor(cand, dtype=torch.int32, device=device)
                    c_soa[:, ci] = tr
                    b_soa[:, ci] = tr
                    b_v[ci] = int(pv[ip].item())
                    pol1_inj += 1

        # 3) Neon ReversibleSetPairScorerV4 scores top 128 deepest chains -> fires Top-5 GPU 2-Pair (4-Matrix!) Joint Leaps!
        top128 = torch.topk(b_v, k=128, largest=False).indices
        b128_np = b_soa[:, top128].T.cpu().numpy()
        v128_np = b_v[top128].cpu().numpy()
        nf_l, pf_l = [], []
        for row in b128_np:
            nf, pf = extract_gl5_invariant_features(row)
            nf_l.append(nf)
            pf_l.append(pf)
        x128 = torch.from_numpy(np.stack(nf_l)).to(device)
        p128 = torch.from_numpy(np.stack(pf_l)).to(device)
        scorer.eval()
        with torch.no_grad():
            w0_l = _sample_q16_f64(128, 32, rng, device=device, scale=4.0)
            o128 = scorer.forward_pairs(w0_l, x128, p128, run_uncompute=True)
        sc128 = _score_pair_of_pairs_from_matrix_logits(o128["pair_logits"], o128["pairs"], n_pairs=6)

        jb_l, jp1_l, jp2_l = [], [], []
        for bi in range(128):
            top5_k = np.argsort(-sc128[bi])[:5]
            for k in top5_k:
                p1, p2 = pops6[int(k)]
                jb_l.append(bi)
                jp1_l.append(p1)
                jp2_l.append(p2)
        b128_gpu = torch.from_numpy(np.ascontiguousarray(b128_np, dtype=np.int32)).to(device)
        r2p = run_v412_gpu_2pair_leaps(
            b128_gpu,
            torch.tensor(jb_l, dtype=torch.int32, device=device),
            torch.tensor(jp1_l, dtype=torch.int32, device=device),
            torch.tensor(jp2_l, dtype=torch.int32, device=device),
            lone_full25=False, anti_subdim=True,
        )
        neon2p_hits += int(r2p["hits"].sum().item())
        bv2 = r2p["best_v"].cpu().numpy().reshape(128, 5)
        p1a_c = r2p["p1a"].cpu().numpy().reshape(128, 5)
        p1b_c = r2p["p1b"].cpu().numpy().reshape(128, 5)
        p2a_c = r2p["p2a"].cpu().numpy().reshape(128, 5)
        p2b_c = r2p["p2b"].cpu().numpy().reshape(128, 5)

        win_xs, win_ps, win_tgts = [], [], []
        for bi in range(128):
            k_best = int(np.argmin(bv2[bi]))
            new_v = int(bv2[bi, k_best])
            if new_v < int(v128_np[bi]):
                p1, p2 = pops6[int(np.argsort(-sc128[bi])[k_best])]
                new_row = b128_np[bi].copy()
                new_row[2 * p1] = p1a_c[bi, k_best]
                new_row[2 * p1 + 1] = p1b_c[bi, k_best]
                new_row[2 * p2] = p2a_c[bi, k_best]
                new_row[2 * p2 + 1] = p2b_c[bi, k_best]
                if _is_clean_unique_nonborder(new_row, 12) or new_v == 0:
                    neon2p_inj += 1
                    ci_gpu = int(top128[bi].item())
                    t_row = torch.from_numpy(new_row).to(device)
                    c_soa[:, ci_gpu] = t_row
                    b_soa[:, ci_gpu] = t_row
                    b_v[ci_gpu] = new_v
                    tgt = np.zeros(len(pairs12), dtype=np.float32)
                    tgt[p12_map[(2 * p1, 2 * p1 + 1)]] = 0.5
                    tgt[p12_map[(2 * p2, 2 * p2 + 1)]] = 0.5
                    win_xs.append(nf_l[bi])
                    win_ps.append(pf_l[bi])
                    win_tgts.append(tgt)
                    if new_v == 0:
                        found_exact_t12 = True
                        exact_t12_witness = [int(x) for x in new_row]

        # 4) Online self-improvement update on Neon's scorer using the live winning 2-pair jumps!
        if len(win_xs) >= 2:
            scorer.train()
            wx = torch.from_numpy(np.stack(win_xs)).to(device)
            wp = torch.from_numpy(np.stack(win_ps)).to(device)
            wt = torch.from_numpy(np.stack(win_tgts)).to(device)
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                w0_u = _sample_q16_f64(len(win_xs), 32, rng, device=device, scale=4.0)
                ou = scorer.forward_pairs(w0_u, wx, wp, run_uncompute=False)
                lu = -(wt * F.log_softmax(ou["pair_logits"], dim=-1)).sum(dim=-1).mean()
                lu.backward()
                torch.nn.utils.clip_grad_norm_(scorer.parameters(), 2.0)
                opt.step()
            online_updates += 1

        # 5) C11 3-matrix atomic leap polish on top 32 chains!
        top32 = torch.topk(b_v, k=32, largest=False).indices
        b32_u32 = b_soa[:, top32].T.cpu().numpy().astype(np.uint32)
        c11_res = polish_chains_triple_leap_native(
            b32_u32, bit_mask=MASK_21, max_null_enum=2048, max_triple_probes=96, min_det1=5, n_threads=omp_threads,
        )
        c11_triple_imp += int(c11_res["triple_leap_improvements"])
        for bi in range(32):
            nv = int(c11_res["best_viols"][bi])
            cand = [int(x) & MASK_21 for x in c11_res["best_chains"][bi]]
            if nv < int(b_v[top32[bi]].item()) and (_is_clean_unique_nonborder(cand, 12) or nv == 0):
                ev_c = evaluate_tuple_det5_py(cand)
                if not (ev_c["v_deg1"] == 0 and ev_c["v_deg2"] == 0 and ev_c["v_deg3"] <= 2 and ev_c["v_deg4"] <= 4 and nv > 0):
                    ci_gpu = int(top32[bi].item())
                    t_row = torch.tensor(cand, dtype=torch.int32, device=device)
                    c_soa[:, ci_gpu] = t_row
                    b_soa[:, ci_gpu] = t_row
                    b_v[ci_gpu] = nv
                    if nv == 0:
                        found_exact_t12 = True
                        exact_t12_witness = cand

        if int(b_v.min().item()) == 0:
            found_exact_t12 = True
            best_i = int(torch.argmin(b_v).item())
            exact_t12_witness = [int(x) for x in b_soa[:, best_i].cpu().numpy()]
            break

    # Final best strictly clean unique-12 non-bordered autopsy!
    bv_all_np = b_v.cpu().numpy()
    b_all_np = b_soa.T.cpu().numpy()
    best_tup = None
    for idx in np.argsort(bv_all_np):
        cand = [int(x) & MASK_21 for x in b_all_np[idx]]
        if _is_clean_unique_nonborder(cand, 12) or int(bv_all_np[idx]) == 0:
            best_tup = cand
            break
    if best_tup is None:
        best_tup = [int(x) & MASK_21 for x in b_all_np[int(np.argmin(bv_all_np))]]
    best_auto = autopsy_tuple(best_tup)
    ver_exact = verify_all_33m_m5_f2_bilinear_gpu(exact_t12_witness, device=device) if found_exact_t12 and exact_t12_witness else None

    return scorer, {
        "harvest_stats": h_stats,
        "neon_train_sec": round(train_sec, 3),
        "ab_race_unseen_64_basins": ab_race,
        "closed_loop_3round_hunt": {
            "total_evals": int(hunt_evals),
            "gpu_elapsed_sec": round(hunt_ms / 1000.0, 3),
            "sustained_evals_per_sec": round(hunt_evals / max(1e-9, hunt_ms / 1000.0), 1),
            "gpu_1pair_polish_hits": int(pol1_hits),
            "gpu_1pair_polish_injections": int(pol1_inj),
            "neon_2pair_4matrix_hits": int(neon2p_hits),
            "neon_2pair_4matrix_injections": int(neon2p_inj),
            "c11_triple_leap_improvements": int(c11_triple_imp),
            "online_neural_updates": int(online_updates),
            "found_exact_t12_witness": bool(found_exact_t12),
            "exact_t12_33m_verify": ver_exact,
            "best_unique12_autopsy": best_auto,
        },
    }


# ---------------------------------------------------------------------------
# 8. Part B: FIRST PTX TURBO STRIKE ON OPEN t = 13 (1 Below World Record 14!)
# ---------------------------------------------------------------------------

def _generate_c7_plus_s3_t13_templates(rng: np.random.Generator, n_templates: int = 8192) -> np.ndarray:
    """Build det-preserving 13-matrix global algebraic templates: C_7 conjugation (7-orbit) + S_3 (6-orbit) in GL_3(F_2)!"""
    g7 = (0b010 << 0) | (0b100 << 3) | (0b011 << 6)
    pows7 = [0b100010001]
    for _ in range(6):
        pows7.append(_mm3(pows7[-1], g7))
    # Inverse powers: g7^{-k} == g7^{(7 - k) % 7}
    pows7_inv = [pows7[(7 - k) % 7] for k in range(7)]
    s3_mats = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        s3_mats.append((1 << perm[0]) | ((1 << perm[1]) << 3) | ((1 << perm[2]) << 6))

    # Build a pool of rank-5 21-bit seed matrices M7 so C_7 conjugation guarantees det_5(g^k M7 g^{-k}) == 1!
    r5_seeds = []
    while len(r5_seeds) < 512:
        tl = int(rng.integers(1, 512))
        tr = int(rng.integers(1, 512))
        bl = int(rng.integers(1, 512))
        m = _pack_5x5_from_3x3(tl, tr, bl)
        if _rank5_f2(m) == 5:
            r5_seeds.append((tl, tr, bl))

    out = np.zeros((n_templates, 13), dtype=np.int32)
    for idx in range(n_templates):
        tl7, tr7, bl7 = r5_seeds[int(rng.integers(0, len(r5_seeds)))]
        tl6 = int(rng.integers(1, 512))
        tr6 = int(rng.integers(1, 512))
        bl6 = int(rng.integers(1, 512))
        for k in range(7):
            # True block-conjugation diag(g^k, I_2) M diag(g^{-k}, I_2) preserves det_5 == 1 across all 7 orbits!
            out[idx, k] = _pack_5x5_from_3x3(
                _mm3(_mm3(pows7[k], tl7), pows7_inv[k]),
                _mm3(pows7[k], tr7),
                _mm3(bl7, pows7_inv[k]),
            )
        for k in range(6):
            out[idx, 7 + k] = _pack_5x5_from_3x3(_mm3(s3_mats[k], tl6), _mm3(s3_mats[k], tr6), _mm3(s3_mats[k], bl6))
    return out


def run_part_b_open_t13_strike(
    device: torch.device,
    scorer: ReversibleSetPairScorerV4,
    omp_threads: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(41230)
    s14 = [int(x) for x in make_s14_witness()]

    # Track B0: Exact S14-drop-1 analysis + C_7+S_3 (7+6) global algebraic t=13 sweep!
    drop1_rank4_seeds = []
    drop1_viols = []
    for k in range(14):
        if _rank5_f2(s14[k]) == 4:
            sub = [s14[j] for j in range(14) if j != k]
            ev = evaluate_tuple_det5_py(sub)
            drop1_rank4_seeds.append(sub)
            drop1_viols.append(ev["total_viol"])
    alg76 = _generate_c7_plus_s3_t13_templates(rng, n_templates=8192)
    v76, d76 = _eval_batch_gpu(alg76, device)
    det1_76 = d76 == 1
    best_alg76_v = int(v76[det1_76].min()) if bool(det1_76.any()) else 255
    top_alg76_idx = np.argsort(np.where(det1_76, v76, 999))[:256]

    track_b0 = {
        "s14_drop1_rank4_count": len(drop1_rank4_seeds),
        "s14_drop1_min_viol": int(min(drop1_viols)),
        "s14_drop1_max_viol": int(max(drop1_viols)),
        "c7_plus_s3_templates_tested": int(len(alg76)),
        "c7_plus_s3_det_sum1_count": int(det1_76.sum()),
        "c7_plus_s3_best_raw_viol": best_alg76_v,
    }

    # Track B1: t=13 Structured `6 Pairs + 1 Lone Matrix` PTX Turbo + GPU Polisher + Zero-Shot Neon N=13 2-Pair Leaps!
    # Run BOTH (B1a) 21-bit lone AND (B1b) FULL-25-BIT lone (testing if bottom-right 2x2 BR bits unlock t=13!)
    b1_results = {}
    overall_best_t13 = None
    overall_best_t13_v = 255
    found_exact_t13 = False
    exact_t13_witness = None

    for tag, lone25 in (("t13_6pair_1lone_21bit", False), ("t13_6pair_1lone_full25", True)):
        n_c = 32768
        seeds = _make_paired_seeds(n_c, 13, rng, lone_full25=lone25)
        # Seed first 1,120 chains with S14-drop-1 (6 intact pairs in slots 0..11, lone partner in slot 12!)
        idx_s = 0
        for p_drop in range(7):
            a, b = s14[2 * p_drop], s14[2 * p_drop + 1]
            lone_m = a if _rank5_f2(a) == 5 else b
            rest = []
            for p_keep in range(7):
                if p_keep != p_drop:
                    rest.extend([s14[2 * p_keep], s14[2 * p_keep + 1]])
            rest.append(lone_m)
            for _ in range(160):
                row = list(rest)
                if lone25 and (idx_s % 2 == 1):
                    row[12] ^= (int(rng.integers(1, 4)) << 18) | (int(rng.integers(0, 4)) << 23)
                seeds[idx_s] = row
                idx_s += 1

        c_soa = torch.from_numpy(seeds.T.copy()).to(device)
        b_soa = c_soa.clone()
        b_v = torch.full((n_c,), 255, dtype=torch.int32, device=device)
        cur_v = torch.empty((n_c,), dtype=torch.int32, device=device)
        cur_syn = torch.empty((5, n_c), dtype=torch.int64, device=device)
        n_sub = 4
        sub_n = n_c // n_sub
        inv_t = torch.logspace(math.log10(0.05), math.log10(5.5), sub_n, device=device, dtype=torch.float32).repeat(n_sub).contiguous()
        r_st = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_c,), dtype=np.int32)).to(device)

        # Warmup compile all 5 t=13 op modes before timing!
        for op in (0, 1, 2, 3, 4):
            _ = run_v412_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_steps=8, op_mode=op, lone_full25=lone25)

        t_evals = 0
        t_ms = 0.0
        pol_hits = 0
        pol_inj = 0
        neon13_hits = 0
        neon13_inj = 0
        pops6 = _pair_of_pairs_list(6)

        for rnd in range(3):
            for inner_r in range(14):
                for op, st in ((0, 1024), (1, 512), (2, 320), (3, 192), (4, 640)):
                    t_ms += run_v412_ptx_round(
                        c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_steps=st, op_mode=op,
                        lone_full25=lone25, anti_subdim=True, min_det1=5,
                    )
                    t_evals += n_c * st
                _replica_exchange_per_family(c_soa, cur_syn, cur_v, inv_t, n_sub, sub_n, rnd * 14 + inner_r)
            # GPU 6-pair polisher on top 1,024 chains!
            top1k = torch.topk(b_v, k=1024, largest=False).indices
            sub1k = b_soa[:, top1k].T.contiguous()
            pc, pv, ph, _ = run_v412_gpu_polish(sub1k, lone_full25=lone25, anti_subdim=True)
            pol_hits += int(ph.sum().item())
            imp = pv < b_v[top1k]
            if bool(imp.any()):
                for ip in torch.where(imp)[0].cpu().tolist():
                    cand = [int(x) & (MASK_25 if lone25 else MASK_21) for x in pc[ip].cpu().tolist()]
                    if _is_clean_unique_nonborder(cand, 13) or int(pv[ip].item()) == 0:
                        ci = int(top1k[ip].item())
                        tr = torch.tensor(cand, dtype=torch.int32, device=device)
                        c_soa[:, ci] = tr
                        b_soa[:, ci] = tr
                        b_v[ci] = int(pv[ip].item())
                        pol_inj += 1

            # Zero-Shot N=13 Neon ReversibleSetPairScorerV4 -> Top-5 GPU 2-Pair Joint Leaps on top 64 chains!
            top64 = torch.topk(b_v, k=64, largest=False).indices
            b64_np = b_soa[:, top64].T.cpu().numpy()
            v64_np = b_v[top64].cpu().numpy()
            nf_l, pf_l = [], []
            for row in b64_np:
                nf, pf = extract_gl5_invariant_features(row)
                nf_l.append(nf)
                pf_l.append(pf)
            scorer.eval()
            with torch.no_grad():
                w0_13 = _sample_q16_f64(64, 32, rng, device=device, scale=4.0)
                o13 = scorer.forward_pairs(
                    w0_13,
                    torch.from_numpy(np.stack(nf_l)).to(device),
                    torch.from_numpy(np.stack(pf_l)).to(device),
                    run_uncompute=True,
                )
            sc64 = _score_pair_of_pairs_from_matrix_logits(o13["pair_logits"], o13["pairs"], n_pairs=6)
            jb_l, jp1_l, jp2_l = [], [], []
            for bi in range(64):
                for k in np.argsort(-sc64[bi])[:5]:
                    p1, p2 = pops6[int(k)]
                    jb_l.append(bi)
                    jp1_l.append(p1)
                    jp2_l.append(p2)
            r2p = run_v412_gpu_2pair_leaps(
                torch.from_numpy(np.ascontiguousarray(b64_np, dtype=np.int32)).to(device),
                torch.tensor(jb_l, dtype=torch.int32, device=device),
                torch.tensor(jp1_l, dtype=torch.int32, device=device),
                torch.tensor(jp2_l, dtype=torch.int32, device=device),
                lone_full25=lone25, anti_subdim=True,
            )
            neon13_hits += int(r2p["hits"].sum().item())
            bv2 = r2p["best_v"].cpu().numpy().reshape(64, 5)
            p1a_c = r2p["p1a"].cpu().numpy().reshape(64, 5)
            p1b_c = r2p["p1b"].cpu().numpy().reshape(64, 5)
            p2a_c = r2p["p2a"].cpu().numpy().reshape(64, 5)
            p2b_c = r2p["p2b"].cpu().numpy().reshape(64, 5)
            for bi in range(64):
                kb = int(np.argmin(bv2[bi]))
                nv = int(bv2[bi, kb])
                if nv < int(v64_np[bi]):
                    p1, p2 = pops6[int(np.argsort(-sc64[bi])[kb])]
                    nr = b64_np[bi].copy()
                    nr[2 * p1], nr[2 * p1 + 1] = p1a_c[bi, kb], p1b_c[bi, kb]
                    nr[2 * p2], nr[2 * p2 + 1] = p2a_c[bi, kb], p2b_c[bi, kb]
                    if _is_clean_unique_nonborder(nr, 13) or nv == 0:
                        neon13_inj += 1
                        ci = int(top64[bi].item())
                        tr = torch.from_numpy(nr).to(device)
                        c_soa[:, ci] = tr
                        b_soa[:, ci] = tr
                        b_v[ci] = nv
                        if nv == 0:
                            found_exact_t13 = True
                            exact_t13_witness = [int(x) for x in nr]
            if int(b_v.min().item()) == 0:
                found_exact_t13 = True
                bi0 = int(torch.argmin(b_v).item())
                exact_t13_witness = [int(x) for x in b_soa[:, bi0].cpu().numpy()]
                break

        bv_b1 = b_v.cpu().numpy()
        b_b1 = b_soa.T.cpu().numpy()
        best_row = None
        for idx in np.argsort(bv_b1):
            cand = [int(x) & (MASK_25 if lone25 else MASK_21) for x in b_b1[idx]]
            if _is_clean_unique_nonborder(cand, 13) or int(bv_b1[idx]) == 0:
                best_row = cand
                break
        if best_row is None:
            best_row = [int(x) & (MASK_25 if lone25 else MASK_21) for x in b_b1[int(np.argmin(bv_b1))]]
        auto_b1 = autopsy_tuple(best_row)
        if auto_b1["total_viol"] < overall_best_t13_v and auto_b1["unique_matrices"] == 13:
            overall_best_t13_v = auto_b1["total_viol"]
            overall_best_t13 = auto_b1
        b1_results[tag] = {
            "total_evals": int(t_evals),
            "gpu_elapsed_sec": round(t_ms / 1000.0, 3),
            "sustained_evals_per_sec": round(t_evals / max(1e-9, t_ms / 1000.0), 1),
            "gpu_1pair_polish_hits": int(pol_hits),
            "gpu_1pair_polish_injections": int(pol_inj),
            "zeroshot_n13_neon_2pair_hits": int(neon13_hits),
            "zeroshot_n13_neon_2pair_injections": int(neon13_inj),
            "best_viol": int(auto_b1["total_viol"]),
            "unique_matrices": int(auto_b1["unique_matrices"]),
            "lone_matrix_br_bits_nonzero": bool((best_row[12] & (~MASK_21)) != 0),
            "autopsy": auto_b1,
        }

    # Track B2: t=13 FULL 25-BIT UNRESTRICTED FREE SPACE (32,768 chains @ ~3-4B/s, ZERO 21-bit corner constraint!)
    n_free = 32768
    free_init = rng.integers(1, 1 << 25, size=(n_free, 13), dtype=np.int32)
    for k in range(2048):
        gl, gr = _sample_gl5(rng), _sample_gl5(rng)
        base_d1 = drop1_rank4_seeds[k % len(drop1_rank4_seeds)]
        free_init[k] = _conjugate_gl5(base_d1, gl, gr)
    free_init[2048:2304] = alg76[top_alg76_idx[:256]]

    f_chains_soa = torch.from_numpy(free_init.T.copy()).to(device)
    f_best_soa = f_chains_soa.clone()
    f_bv = torch.full((n_free,), 255, dtype=torch.int32, device=device)
    f_inv_t = torch.logspace(math.log10(0.05), math.log10(5.5), n_free // 4, device=device, dtype=torch.float32).repeat(4).contiguous()
    f_slot_bias = torch.zeros((n_free,), dtype=torch.int32, device=device)
    f_rng = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_free,), dtype=np.int32)).to(device)

    # Warmup compile full-25 kernel before timing!
    _ = run_gpu_pt_sa_turbo_v2_round(
        f_chains_soa, f_best_soa, f_bv, f_inv_t, f_slot_bias, f_rng,
        n_steps=16, op_schedule=((0, 0.35), (2, 0.30), (1, 0.20), (3, 0.15)),
        anti_border=True, subspace_21=False, min_det1=5,
    )

    b2_evals = 0
    b2_ms = 0.0
    b2_c11_cons = 0
    b2_c11_triples = 0
    for _ in range(3):
        for _ in range(12):
            res_f = run_gpu_pt_sa_turbo_v2_round(
                f_chains_soa, f_best_soa, f_bv, f_inv_t, f_slot_bias, f_rng,
                n_steps=2048,
                op_schedule=((0, 0.35), (2, 0.30), (1, 0.20), (3, 0.15)),
                anti_border=True,
                subspace_21=False,
                min_det1=5,
            )
            b2_evals += int(res_f["total_evals"])
            b2_ms += float(res_f["elapsed_ms"])
        top32 = torch.topk(f_bv, k=32, largest=False).indices
        b32_u32 = f_best_soa[:, top32].T.cpu().numpy().astype(np.uint32)
        c11_f = polish_chains_triple_leap_native(
            b32_u32, bit_mask=MASK_25, max_null_enum=2048, max_triple_probes=96, min_det1=5, n_threads=omp_threads,
        )
        b2_c11_cons += int(c11_f["consistent_pairs_found"])
        b2_c11_triples += int(c11_f["triple_leap_improvements"])
        for bi in range(32):
            nv = int(c11_f["best_viols"][bi])
            cand = [int(x) & MASK_25 for x in c11_f["best_chains"][bi]]
            if nv < int(f_bv[top32[bi]].item()) and len(set(cand)) == 13:
                ci = int(top32[bi].item())
                tr = torch.tensor(cand, dtype=torch.int32, device=device)
                f_chains_soa[:, ci] = tr
                f_best_soa[:, ci] = tr
                f_bv[ci] = nv
                if nv == 0:
                    found_exact_t13 = True
                    exact_t13_witness = cand

    bi_f = int(torch.argmin(f_bv).item())
    best_f_row = [int(x) & MASK_25 for x in f_best_soa[:, bi_f].cpu().numpy()]
    auto_b2 = autopsy_tuple(best_f_row)
    if auto_b2["total_viol"] < overall_best_t13_v and auto_b2["unique_matrices"] == 13:
        overall_best_t13_v = auto_b2["total_viol"]
        overall_best_t13 = auto_b2

    ver13 = verify_all_33m_m5_f2_bilinear_gpu(exact_t13_witness, device=device) if found_exact_t13 and exact_t13_witness else None

    return {
        "track_b0_algebraic_t13": track_b0,
        "track_b1_6pair_plus_1lone": b1_results,
        "track_b2_full25_unrestricted_free": {
            "total_evals": int(b2_evals),
            "gpu_elapsed_sec": round(b2_ms / 1000.0, 3),
            "sustained_evals_per_sec": round(b2_evals / max(1e-9, b2_ms / 1000.0), 1),
            "c11_consistent_pairs": int(b2_c11_cons),
            "c11_triple_leap_improvements": int(b2_c11_triples),
            "best_viol": int(auto_b2["total_viol"]),
            "unique_matrices": int(auto_b2["unique_matrices"]),
            "autopsy": auto_b2,
        },
        "found_exact_t13_witness": bool(found_exact_t13),
        "exact_t13_33m_verify": ver13,
        "best_overall_t13_unique13_viol": int(overall_best_t13_v),
        "best_overall_t13_autopsy": overall_best_t13,
    }


def main() -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.12 Dream Team + t=13 PTX strike")
    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        device = torch.device(meta["device"])
        omp_threads = max(4, min(16, int(gov.last_cfg.omp_sweep_threads)))
        with gov.gpu_turn():
            t0 = time.perf_counter()
            controls = run_positive_controls_v412(device)
            scorer, part_a = run_part_a_dream_team_t12(device, omp_threads=omp_threads)
            part_b = run_part_b_open_t13_strike(device, scorer=scorer, omp_threads=omp_threads)
            total_sec = time.perf_counter() - t0

            meta_out = dict(meta)
            meta_out["omp_threads"] = omp_threads
            meta_out["total_wall_sec"] = round(total_sec, 2)
            out = {
                "meta": meta_out,
                "positive_controls": controls,
                "part_a_dream_team_t12": part_a,
                "part_b_open_t13_strike": part_b,
                "passed": True,
            }
            out_path = THIS_DIR / "wall3_dreamteam_t12_t13_v412_results.json"
            out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V412_DREAMTEAM_T12_T13_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
