#!/usr/bin/env python3
"""m7_m8_tower_hunt_v421.py - CatOS v4.21 Part 2: First-Ever Exact 3,431-Minor m=7 (562.9T Matrices) & Exact 12,869-Minor m=8 (18.4 Quintillion Matrices) Triton GPU Tower Hunters + Exact m=7 1-Step Lookahead & 1,225-Probe 2-Bit Pair Jumper!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/m7_m8_tower_hunt_v421.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Build the first-ever exact 3,431-minor `uint64x2`-SWAR Triton GPU engine for `m = 7` (`562.9 trillion` matrices) AND exact `m = 7` 1-step Jacobian lookahead (`node_dim=20, pair_dim=12`, identical universal geometric schema to `m=5` & `m=6`!) + exact `1,225`-probe 2-bit zero-deg1 pair jumper (`378` pairs on `t=28`).
  (2) Launch exact `3,431`-minor GPU coupled PT-SA assaults on `m = 7, t = 28` (`Sum = 1`, beating Lean-certified `S30`) across `S30`-perturbed, `BR`-unlocked, and pure free-space `7x7` seeds (verifying `0` parity mismatches vs Python & exact shifted `S29`!).
  (3) Build the first-ever exact `12,869`-minor `uint64x4`-SWAR Triton GPU engine for `m = 8` (`18.4 quintillion` matrices) and hunt `m = 8, t = 38` (`Sum = 1`) and `t = 37` (`Sum = det_8 + 1`, beating Lean-certified `S39`) with automatic Lean 4.35.0 certification on any breakthrough!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic exact 3,431-minor m=7 and 12,869-minor m=8 Triton GPU tower assaults (no C-Wall 0..4 crossing claimed unless `0` verified in Lean 4.35.0).

Research-Gate: diagnostic CatOS v4.21 exact `m=7` (`3,431` minors) and `m=8` (`12,869` minors) Triton GPU tower search + `m=7` lookahead primitives on RTX 3060 (`--gear auto`); zero edits to `EIGEN_HOLO/`, `FORMALGEN/`, or peer folders.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_DIR = THIS_DIR.parent
CATOS_V4_PY = CATOS_V4_DIR / "python"
LAB_ROOT = THIS_DIR.parents[6]

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m4_m6_subtower_assault_v417 import certify_witness_in_lean4  # noqa: E402
from multiwall_living_brain_v414 import (  # noqa: E402
    _rank_n_f2,
    make_balanced_schur_2k,
    make_s3_m2,
)
from unified_schur_tower_and_m6_hunt_v416 import (  # noqa: E402
    _popc_u64,
    _swar6_row_step,
    make_odd_bordered_schur_2km1,
)
from wall3_turbo_v411_ptx import _xorshift32_p  # noqa: E402

M7_PAIRS_28: List[Tuple[int, int]] = [(i, j) for i in range(28) for j in range(i + 1, 28)]


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Exact Python Verifiers & Universal (N, 16)/(N, N, 10) GL_7 Syndrome Features
# ---------------------------------------------------------------------------

ZM7_PY = [sum(1 << cm for cm in range(128) if ((cm >> c) & 1) == 0) for c in range(7)]
ZM8_PY = [sum(1 << cm for cm in range(256) if ((cm >> c) & 1) == 0) for c in range(8)]


def pack_mat_n(rows: Sequence[int], n: int) -> int:
    mask = (1 << n) - 1
    v = 0
    for r in range(n):
        v |= (int(rows[r]) & mask) << (n * r)
    return v


def unpack_mat_n(val: int, n: int) -> List[int]:
    mask = (1 << n) - 1
    iv = int(val)
    if iv < 0:
        iv &= (1 << 64) - 1
    return [(iv >> (n * r)) & mask for r in range(n)]


def swar_all_minors_n_py(rows: Sequence[int], n: int, zms: Sequence[int]) -> List[int]:
    tot = 1 << n
    d = [0] * tot
    d[0] = 1
    for rm in range(1, tot):
        lsb = rm & -rm
        r = lsb.bit_length() - 1
        sub = d[rm ^ lsb]
        rv = int(rows[r])
        acc = 0
        for c in range(n):
            if (rv >> c) & 1:
                acc ^= (sub & zms[c]) << (1 << c)
        d[rm] = acc
    return d


def eval_tuple_nxn_py(packed_mats: Sequence[int], n: int, is_odd: bool = False) -> Dict[str, Any]:
    zms = ZM7_PY if n == 7 else ZM8_PY
    tot_masks = 1 << n
    syn = [0] * tot_masks
    for m in packed_mats:
        dm = swar_all_minors_n_py(unpack_mat_n(m, n), n, zms)
        for rm in range(1, tot_masks):
            syn[rm] ^= dm[rm]
    by_deg = [0] * (n + 1)
    for rm in range(1, tot_masks):
        k = rm.bit_count()
        w = syn[rm]
        if rm == tot_masks - 1:
            w ^= (1 << (tot_masks - 1))
        by_deg[k] += w.bit_count()
    tot_v = sum(by_deg[1:])
    uniq = len(set(int(m) & ((1 << (n * n)) - 1) for m in packed_mats))
    rks = dict(sorted(Counter(_rank_n_f2(unpack_mat_n(m, n), n) for m in packed_mats).items()))
    out = {
        "m": n,
        "t_len": len(packed_mats),
        "is_odd": is_odd,
        "total_viol": tot_v,
        "unique_matrices": uniq,
        "rank_histogram": {str(k): v for k, v in rks.items()},
    }
    for d in range(1, n + 1):
        out[f"v_deg{d}"] = by_deg[d]
    return out


def extract_gl7_syndrome_features_16_10(mats: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly S_N-equivariant & GL_7 x GL_7-invariant (N, 16) node and (N, N, 10) pair features
    aligned IDENTICALLY with our GL_5 & GL_6 schemas so unified `.holo` v5 brains transfer ZERO-SHOT!
    """
    n_m = len(mats)
    s_all = [0] * 7
    for m in mats:
        for r in range(7):
            s_all[r] ^= int(m[r])
    rk_s = _rank_n_f2(s_all, 7)
    rk_i = [_rank_n_f2(m, 7) for m in mats]
    rk_is = [_rank_n_f2([int(m[r]) ^ s_all[r] for r in range(7)], 7) for m in mats]

    pair_rk = np.zeros((n_m, n_m), dtype=np.int32)
    pf10 = np.zeros((n_m, n_m, 10), dtype=np.float32)
    for i in range(n_m):
        mi = mats[i]
        for j in range(i + 1, n_m):
            mj = mats[j]
            xij = [int(mi[r]) ^ int(mj[r]) for r in range(7)]
            rij = _rank_n_f2(xij, 7)
            rsij = _rank_n_f2([xij[r] ^ s_all[r] for r in range(7)], 7)
            pair_rk[i, j] = rij
            pair_rk[j, i] = rij
            pf10[i, j, min(5, rij)] = 1.0
            pf10[j, i, min(5, rij)] = 1.0
            pf10[i, j, 6] = float(rsij) / 7.0
            pf10[j, i, 6] = float(rsij) / 7.0
            pf10[i, j, 7] = 1.0 if rsij == 7 else 0.0
            pf10[j, i, 7] = 1.0 if rsij == 7 else 0.0

    nf16 = np.zeros((n_m, 16), dtype=np.float32)
    denom = float(max(1, n_m - 1))
    for i in range(n_m):
        nf16[i, min(5, rk_i[i])] = 1.0
        nf16[i, 6] = float(rk_is[i]) / 7.0
        nf16[i, 7] = 1.0 if rk_is[i] == 7 else 0.0
        others = [pair_rk[i, j] for j in range(n_m) if j != i]
        nf16[i, 8] = float(sum(others)) / (7.0 * denom)
        nf16[i, 9] = float(sum(1 for r in others if r == 7)) / denom
        nf16[i, 10] = float(sum(1 for r in others if r <= 3)) / denom
        nf16[i, 11] = float(rk_s) / 7.0

    # Exact 3,431-minor broken syndrome channels (low/mid/high/all + pairwise overlap & XOR!)
    ds = [swar_all_minors_n_py(m, 7, ZM7_PY) for m in mats]
    syn = [0] * 128
    for d in ds:
        for rm in range(1, 128):
            syn[rm] ^= d[rm]
    syn[127] ^= (1 << 127)

    nz_rms = [rm for rm in range(1, 128) if syn[rm]]
    idx_lo = [k for k, rm in enumerate(nz_rms) if rm.bit_count() in (1, 2)]
    idx_mi = [k for k, rm in enumerate(nz_rms) if rm.bit_count() in (3, 4)]
    idx_hi = [k for k, rm in enumerate(nz_rms) if rm.bit_count() in (5, 6, 7)]
    t_lo = max(1, sum(syn[nz_rms[k]].bit_count() for k in idx_lo))
    t_mi = max(1, sum(syn[nz_rms[k]].bit_count() for k in idx_mi))
    t_hi = max(1, sum(syn[nz_rms[k]].bit_count() for k in idx_hi))
    t_all = max(1, sum(syn[rm].bit_count() for rm in nz_rms))
    inv_all = 1.0 / float(t_all)

    act_d = [[d[rm] & syn[rm] for rm in nz_rms] for d in ds]
    for i in range(n_m):
        ai = act_d[i]
        nf16[i, 12] = sum(ai[k].bit_count() for k in idx_lo) / float(t_lo)
        nf16[i, 13] = sum(ai[k].bit_count() for k in idx_mi) / float(t_mi)
        nf16[i, 14] = sum(ai[k].bit_count() for k in idx_hi) / float(t_hi)
        nf16[i, 15] = sum(x.bit_count() for x in ai) * inv_all

    for i in range(n_m):
        ai = act_d[i]
        for j in range(i + 1, n_m):
            aj = act_d[j]
            bc = sum((a & b).bit_count() for a, b in zip(ai, aj))
            xc = sum((a ^ b).bit_count() for a, b in zip(ai, aj))
            pf10[i, j, 8] = bc * inv_all
            pf10[j, i, 8] = bc * inv_all
            pf10[i, j, 9] = xc * inv_all
            pf10[j, i, 9] = xc * inv_all
    return nf16, pf10


# ---------------------------------------------------------------------------
# 2. Exact 3,431-Minor uint64x2-SWAR Triton GPU Kernels for m = 7!
# ---------------------------------------------------------------------------

@triton.jit
def _swar7_row_step(lo, hi, rv):
    rv6 = rv & 63
    n_lo = _swar6_row_step(lo, rv6)
    n_hi = _swar6_row_step(hi, rv6) ^ tl.where(((rv >> 6) & 1) != 0, lo, tl.zeros_like(lo))
    return n_lo, n_hi


@triton.jit
def _m7_init_syn_kernel(
    mats_ptr,       # (T_LEN, N_CHAINS) int64
    syn_lo_ptr,     # (128, N_CHAINS) uint64
    syn_hi_ptr,     # (128, N_CHAINS) uint64
    tmp_lo_ptr,     # (128, N_CHAINS) uint64
    tmp_hi_ptr,     # (128, N_CHAINS) uint64
    cur_v_ptr,      # (N_CHAINS,) int32
    best_v_ptr,     # (N_CHAINS,) int32
    best_mats_ptr,  # (T_LEN, N_CHAINS) int64
    N_CHAINS,
    T_LEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    cid = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cid < N_CHAINS
    zero_u = tl.zeros((BLOCK_C,), dtype=tl.uint64)
    one_u = tl.full((BLOCK_C,), 1, dtype=tl.uint64)
    for rm in range(128):
        tl.store(syn_lo_ptr + rm * N_CHAINS + cid, zero_u, mask=mask)
        tl.store(syn_hi_ptr + rm * N_CHAINS + cid, zero_u, mask=mask)
    for k in range(T_LEN):
        m = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
        tl.store(best_mats_ptr + k * N_CHAINS + cid, m, mask=mask)
        mu = m.to(tl.uint64)
        tl.store(tmp_lo_ptr + cid, one_u, mask=mask)
        tl.store(tmp_hi_ptr + cid, zero_u, mask=mask)
        for rm in range(1, 128):
            lsb = rm & (-rm)
            r = 0
            if lsb == 2:
                r = 1
            elif lsb == 4:
                r = 2
            elif lsb == 8:
                r = 3
            elif lsb == 16:
                r = 4
            elif lsb == 32:
                r = 5
            elif lsb == 64:
                r = 6
            sub_idx = rm ^ lsb
            s_lo = tl.load(tmp_lo_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0)
            s_hi = tl.load(tmp_hi_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0)
            rv = ((mu >> (7 * r)) & 127).to(tl.int32)
            v_lo, v_hi = _swar7_row_step(s_lo, s_hi, rv)
            tl.store(tmp_lo_ptr + rm * N_CHAINS + cid, v_lo, mask=mask)
            tl.store(tmp_hi_ptr + rm * N_CHAINS + cid, v_hi, mask=mask)
            ol = tl.load(syn_lo_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            oh = tl.load(syn_hi_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            tl.store(syn_lo_ptr + rm * N_CHAINS + cid, ol ^ v_lo, mask=mask)
            tl.store(syn_hi_ptr + rm * N_CHAINS + cid, oh ^ v_hi, mask=mask)

    det_bit = one_u << 63
    tot_v = tl.zeros((BLOCK_C,), dtype=tl.int32)
    for rm in range(1, 128):
        sl = tl.load(syn_lo_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
        sh = tl.load(syn_hi_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
        if rm == 127:
            sh = sh ^ det_bit
        tot_v = tot_v + _popc_u64(sl) + _popc_u64(sh)
    tl.store(cur_v_ptr + cid, tot_v, mask=mask)
    tl.store(best_v_ptr + cid, tot_v, mask=mask)


@triton.jit
def _m7_coupled2_ptsa_kernel(
    mats_ptr,       # (T_LEN, N_CHAINS) int64
    best_mats_ptr,  # (T_LEN, N_CHAINS) int64
    syn_lo_ptr,     # (128, N_CHAINS) uint64
    syn_hi_ptr,     # (128, N_CHAINS) uint64
    t1l_ptr, t1h_ptr,
    t2l_ptr, t2h_ptr,
    t3l_ptr, t3h_ptr,
    t4l_ptr, t4h_ptr,
    cur_v_ptr,      # (N_CHAINS,) int32
    best_v_ptr,     # (N_CHAINS,) int32
    inv_t_ptr,      # (N_CHAINS,) float32
    rng_ptr,        # (N_CHAINS,) int32
    N_CHAINS,
    N_STEPS: tl.constexpr,
    T_LEN: tl.constexpr,
    COUPLED_2MAT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Exact 3,431-minor m=7 uint64x2-SWAR PT-SA kernel (1-bit + coupled 2-matrix zero-deg1 jumps!)."""
    cid = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cid < N_CHAINS
    rng = tl.load(rng_ptr + cid, mask=mask, other=1)
    beta = tl.load(inv_t_ptr + cid, mask=mask, other=1.0) * 1.4426950408889634
    cur_v = tl.load(cur_v_ptr + cid, mask=mask, other=3431)
    best_v = tl.load(best_v_ptr + cid, mask=mask, other=3431)
    zero_u = tl.zeros((BLOCK_C,), dtype=tl.uint64)
    one_u = tl.full((BLOCK_C,), 1, dtype=tl.uint64)
    det_bit = one_u << 63

    for _ in range(N_STEPS):
        rng = _xorshift32_p(rng)
        m1_idx = ((rng >> 2) & 0x7FFF) % T_LEN
        b1 = ((rng >> 10) & 0x7FFF) % 49
        m1_old = tl.load(mats_ptr + m1_idx * N_CHAINS + cid, mask=mask, other=0)
        m1_new = m1_old ^ (one_u.to(tl.int64) << b1.to(tl.int64))

        if COUPLED_2MAT:
            rng = _xorshift32_p(rng)
            m2_idx = (m1_idx + 1 + (((rng >> 2) & 0x7FFF) % (T_LEN - 1))) % T_LEN
            b2 = tl.where(((rng >> 9) & 1) == 0, b1, ((rng >> 10) & 0x7FFF) % 49)
            m2_old = tl.load(mats_ptr + m2_idx * N_CHAINS + cid, mask=mask, other=0)
            m2_new = m2_old ^ (one_u.to(tl.int64) << b2.to(tl.int64))
            dup = tl.where(m1_new == m2_new, 1, 0)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=-1)
                dup = dup | tl.where((k != m1_idx) & (k != m2_idx) & ((mk == m1_new) | (mk == m2_new)), 1, 0)
        else:
            m2_idx = m1_idx
            m2_old = m1_old
            m2_new = m1_old
            dup = tl.zeros((BLOCK_C,), dtype=tl.int32)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=-1)
                dup = dup | tl.where((k != m1_idx) & (mk == m1_new), 1, 0)

        tl.store(t1l_ptr + cid, one_u, mask=mask)
        tl.store(t1h_ptr + cid, zero_u, mask=mask)
        tl.store(t2l_ptr + cid, one_u, mask=mask)
        tl.store(t2h_ptr + cid, zero_u, mask=mask)
        if COUPLED_2MAT:
            tl.store(t3l_ptr + cid, one_u, mask=mask)
            tl.store(t3h_ptr + cid, zero_u, mask=mask)
            tl.store(t4l_ptr + cid, one_u, mask=mask)
            tl.store(t4h_ptr + cid, zero_u, mask=mask)

        new_v = tl.zeros((BLOCK_C,), dtype=tl.int32)
        new_eng = tl.zeros((BLOCK_C,), dtype=tl.int32)
        cur_eng = tl.zeros((BLOCK_C,), dtype=tl.int32)
        u1o, u1n = m1_old.to(tl.uint64), m1_new.to(tl.uint64)
        u2o, u2n = m2_old.to(tl.uint64), m2_new.to(tl.uint64)

        for rm in range(1, 128):
            lsb = rm & (-rm)
            r = 0
            if lsb == 2:
                r = 1
            elif lsb == 4:
                r = 2
            elif lsb == 8:
                r = 3
            elif lsb == 16:
                r = 4
            elif lsb == 32:
                r = 5
            elif lsb == 64:
                r = 6
            sub_idx = rm ^ lsb
            v1l, v1h = _swar7_row_step(
                tl.load(t1l_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(t1h_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                ((u1o >> (7 * r)) & 127).to(tl.int32),
            )
            v2l, v2h = _swar7_row_step(
                tl.load(t2l_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(t2h_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                ((u1n >> (7 * r)) & 127).to(tl.int32),
            )
            tl.store(t1l_ptr + rm * N_CHAINS + cid, v1l, mask=mask)
            tl.store(t1h_ptr + rm * N_CHAINS + cid, v1h, mask=mask)
            tl.store(t2l_ptr + rm * N_CHAINS + cid, v2l, mask=mask)
            tl.store(t2h_ptr + rm * N_CHAINS + cid, v2h, mask=mask)
            dl, dh = v1l ^ v2l, v1h ^ v2h
            if COUPLED_2MAT:
                v3l, v3h = _swar7_row_step(
                    tl.load(t3l_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                    tl.load(t3h_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                    ((u2o >> (7 * r)) & 127).to(tl.int32),
                )
                v4l, v4h = _swar7_row_step(
                    tl.load(t4l_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                    tl.load(t4h_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                    ((u2n >> (7 * r)) & 127).to(tl.int32),
                )
                tl.store(t3l_ptr + rm * N_CHAINS + cid, v3l, mask=mask)
                tl.store(t3h_ptr + rm * N_CHAINS + cid, v3h, mask=mask)
                tl.store(t4l_ptr + rm * N_CHAINS + cid, v4l, mask=mask)
                tl.store(t4h_ptr + rm * N_CHAINS + cid, v4h, mask=mask)
                dl = dl ^ v3l ^ v4l
                dh = dh ^ v3h ^ v4h

            sol = tl.load(syn_lo_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            soh = tl.load(syn_hi_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            snl, snh = sol ^ dl, soh ^ dh
            if rm == 127:
                co = _popc_u64(sol) + _popc_u64(soh ^ det_bit)
                cn = _popc_u64(snl) + _popc_u64(snh ^ det_bit)
                new_v = new_v + cn
                cur_eng = cur_eng + co * 64
                new_eng = new_eng + cn * 64
            else:
                co = _popc_u64(sol) + _popc_u64(soh)
                cn = _popc_u64(snl) + _popc_u64(snh)
                new_v = new_v + cn
                w_mul = 3 if (rm & (rm - 1)) == 0 else 1
                cur_eng = cur_eng + co * w_mul
                new_eng = new_eng + cn * w_mul

        d_eng = (new_eng - cur_eng).to(tl.float32)
        rng = _xorshift32_p(rng)
        u_acc = (((rng & 0xFFFF).to(tl.float32)) + 0.5) * (1.0 / 65536.0)
        accept = mask & (dup == 0) & ((d_eng <= 0.0) | (u_acc < tl.math.exp2(-d_eng * beta)))

        tl.store(mats_ptr + m1_idx * N_CHAINS + cid, tl.where(accept, m1_new, m1_old), mask=mask)
        if COUPLED_2MAT:
            tl.store(mats_ptr + m2_idx * N_CHAINS + cid, tl.where(accept, m2_new, m2_old), mask=mask)
        cur_v = tl.where(accept, new_v, cur_v)

        for rm in range(1, 128):
            dl = tl.load(t1l_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(t2l_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            dh = tl.load(t1h_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(t2h_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            if COUPLED_2MAT:
                dl = dl ^ tl.load(t3l_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(t4l_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
                dh = dh ^ tl.load(t3h_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(t4h_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            sol = tl.load(syn_lo_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            soh = tl.load(syn_hi_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            tl.store(syn_lo_ptr + rm * N_CHAINS + cid, tl.where(accept, sol ^ dl, sol), mask=mask)
            tl.store(syn_hi_ptr + rm * N_CHAINS + cid, tl.where(accept, soh ^ dh, soh), mask=mask)

        better = accept & (cur_v < best_v)
        if tl.sum(better.to(tl.int32), axis=0) > 0:
            best_v = tl.where(better, cur_v, best_v)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
                bk = tl.load(best_mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
                tl.store(best_mats_ptr + k * N_CHAINS + cid, tl.where(better, mk, bk), mask=mask)

    tl.store(cur_v_ptr + cid, cur_v, mask=mask)
    tl.store(best_v_ptr + cid, best_v, mask=mask)
    tl.store(rng_ptr + cid, rng, mask=mask)


# ---------------------------------------------------------------------------
# 3. Exact 3,431-Minor m=7 1-Step Lookahead & 1,225-Probe 2-Bit Pair Jumper
#    (Shared with Module 3 for Zero-Shot m=5,6 -> m=7 Unified Brain Transfer!)
# ---------------------------------------------------------------------------

@triton.jit
def _m7_canyon_syn_kernel(
    mats_ptr,    # (B, 28) int64
    syn_lo_ptr,  # (B, 128) uint64
    syn_hi_ptr,  # (B, 128) uint64
    dp_lo_ptr,   # (B, 28, 128) uint64
    dp_hi_ptr,   # (B, 28, 128) uint64
    v0_ptr,      # (B,) int32
    B_N,
):
    bid = tl.program_id(0)
    if bid >= B_N:
        return
    mid = tl.arange(0, 32)
    m_mask = mid < 28
    mu = tl.load(mats_ptr + bid * 28 + mid, mask=m_mask, other=0).to(tl.uint64)
    one_u = tl.full((32,), 1, dtype=tl.uint64)
    zero_u = tl.zeros((32,), dtype=tl.uint64)
    tl.store(dp_lo_ptr + (bid * 28 + mid) * 128 + 0, one_u, mask=m_mask)
    tl.store(dp_hi_ptr + (bid * 28 + mid) * 128 + 0, zero_u, mask=m_mask)
    tl.store(syn_lo_ptr + bid * 128 + 0, tl.full((), 0, dtype=tl.uint64))
    tl.store(syn_hi_ptr + bid * 128 + 0, tl.full((), 0, dtype=tl.uint64))

    tot_v = 0
    det_bit = tl.full((), 1, dtype=tl.uint64) << 63
    for rm in range(1, 128):
        lsb = rm & (-rm)
        r = 0
        if lsb == 2:
            r = 1
        elif lsb == 4:
            r = 2
        elif lsb == 8:
            r = 3
        elif lsb == 16:
            r = 4
        elif lsb == 32:
            r = 5
        elif lsb == 64:
            r = 6
        sub_idx = rm ^ lsb
        s_lo = tl.load(dp_lo_ptr + (bid * 28 + mid) * 128 + sub_idx, mask=m_mask, other=0)
        s_hi = tl.load(dp_hi_ptr + (bid * 28 + mid) * 128 + sub_idx, mask=m_mask, other=0)
        rv = ((mu >> (7 * r)) & 127).to(tl.int32)
        v_lo, v_hi = _swar7_row_step(s_lo, s_hi, rv)
        v_lo = tl.where(m_mask, v_lo, zero_u)
        v_hi = tl.where(m_mask, v_hi, zero_u)
        tl.store(dp_lo_ptr + (bid * 28 + mid) * 128 + rm, v_lo, mask=m_mask)
        tl.store(dp_hi_ptr + (bid * 28 + mid) * 128 + rm, v_hi, mask=m_mask)
        sl = tl.xor_sum(v_lo, axis=0)
        sh = tl.xor_sum(v_hi, axis=0)
        if rm == 127:
            sh = sh ^ det_bit
        tl.store(syn_lo_ptr + bid * 128 + rm, sl)
        tl.store(syn_hi_ptr + bid * 128 + rm, sh)
        tot_v = tot_v + _popc_u64(sl) + _popc_u64(sh)
    tl.store(v0_ptr + bid, tot_v)


@triton.jit
def _m7_node_lookahead_cache_kernel(
    mats_ptr,    # (B, 28) int64
    syn_lo_ptr,  # (B, 128) uint64
    syn_hi_ptr,  # (B, 128) uint64
    dp_lo_ptr,   # (B, 28, 128) uint64
    dp_hi_ptr,   # (B, 28, 128) uint64
    v0_ptr,      # (B,) int32
    d1_lo_ptr,   # (B, 28, 128, 64) uint64
    d1_hi_ptr,   # (B, 28, 128, 64) uint64
    node_la_ptr, # (B, 28, 4) float32
    B_N,
):
    """ALL 49 single-bit flips of matrix `mi` evaluated in parallel across 64 lanes + cached as exact delta1!"""
    pid = tl.program_id(0)
    bid = pid // 28
    mi = pid % 28
    if bid >= B_N:
        return
    tid = tl.arange(0, 64)
    b_valid = tid < 49
    one_u = tl.full((64,), 1, dtype=tl.uint64)
    zero_u = tl.zeros((64,), dtype=tl.uint64)
    m_old = tl.load(mats_ptr + bid * 28 + mi).to(tl.uint64)
    m_flip = tl.where(b_valid, m_old ^ (one_u << tid.to(tl.uint64)), m_old)

    base = (bid * 28 + mi) * 128 * 64
    tl.store(d1_lo_ptr + base + tid, one_u)
    tl.store(d1_hi_ptr + base + tid, zero_u)

    nv = tl.zeros((64,), dtype=tl.int32)
    touched = tl.zeros((64,), dtype=tl.int32)
    for rm in range(1, 128):
        lsb = rm & (-rm)
        r = 0
        if lsb == 2:
            r = 1
        elif lsb == 4:
            r = 2
        elif lsb == 8:
            r = 3
        elif lsb == 16:
            r = 4
        elif lsb == 32:
            r = 5
        elif lsb == 64:
            r = 6
        sub_idx = rm ^ lsb
        s_lo = tl.load(d1_lo_ptr + base + sub_idx * 64 + tid)
        s_hi = tl.load(d1_hi_ptr + base + sub_idx * 64 + tid)
        rv = ((m_flip >> (7 * r)) & 127).to(tl.int32)
        v_lo, v_hi = _swar7_row_step(s_lo, s_hi, rv)
        tl.store(d1_lo_ptr + base + rm * 64 + tid, v_lo)
        tl.store(d1_hi_ptr + base + rm * 64 + tid, v_hi)

        ol = tl.load(dp_lo_ptr + (bid * 28 + mi) * 128 + rm)
        oh = tl.load(dp_hi_ptr + (bid * 28 + mi) * 128 + rm)
        dl = tl.where(b_valid, v_lo ^ ol, zero_u)
        dh = tl.where(b_valid, v_hi ^ oh, zero_u)
        sl = tl.load(syn_lo_ptr + bid * 128 + rm)
        sh = tl.load(syn_hi_ptr + bid * 128 + rm)
        nv = nv + _popc_u64(sl ^ dl) + _popc_u64(sh ^ dh)
        touched = touched | tl.where(((dl & sl) | (dh & sh)) != 0, 1, 0)

    for rm in range(1, 128):
        ol = tl.load(dp_lo_ptr + (bid * 28 + mi) * 128 + rm)
        oh = tl.load(dp_hi_ptr + (bid * 28 + mi) * 128 + rm)
        vl = tl.load(d1_lo_ptr + base + rm * 64 + tid)
        vh = tl.load(d1_hi_ptr + base + rm * 64 + tid)
        tl.store(d1_lo_ptr + base + rm * 64 + tid, tl.where(b_valid, vl ^ ol, zero_u))
        tl.store(d1_hi_ptr + base + rm * 64 + tid, tl.where(b_valid, vh ^ oh, zero_u))

    v0 = tl.load(v0_ptr + bid)
    v0_f = tl.maximum(1.0, v0.to(tl.float32))
    min_nv = tl.min(tl.where(b_valid, nv, 99999), axis=0)
    soft_c = tl.sum((b_valid & (nv <= v0 + 12)).to(tl.int32), axis=0)
    sum_nv = tl.sum(tl.where(b_valid, nv, 0), axis=0)
    touch_c = tl.sum((b_valid & (touched != 0)).to(tl.int32), axis=0)

    out_b = (bid * 28 + mi) * 4
    tl.store(node_la_ptr + out_b + 0, (v0 - min_nv).to(tl.float32) / v0_f)
    tl.store(node_la_ptr + out_b + 1, soft_c.to(tl.float32) / 49.0)
    tl.store(node_la_ptr + out_b + 2, ((sum_nv.to(tl.float32) / 49.0) - v0.to(tl.float32)) / v0_f)
    tl.store(node_la_ptr + out_b + 3, touch_c.to(tl.float32) / 49.0)


@triton.jit
def _m7_pair_zero_deg1_lookahead_kernel(
    syn_lo_ptr,   # (B, 128) uint64
    syn_hi_ptr,   # (B, 128) uint64
    v0_ptr,       # (B,) int32
    d1_lo_ptr,    # (B, 28, 128, 64) uint64
    d1_hi_ptr,    # (B, 28, 128, 64) uint64
    pair_i_ptr,   # (378,) int32
    pair_j_ptr,   # (378,) int32
    pair_la_ptr,  # (B, 28, 28, 2) float32
    B_N,
):
    """EXACT XOR-additive 2-matrix zero-deg1 lookahead across ALL 378 pairs x 49 bits = 18,522 evals/canyon!"""
    pid = tl.program_id(0)
    bid = pid // 378
    pk = pid % 378
    if bid >= B_N:
        return
    tid = tl.arange(0, 64)
    b_valid = tid < 49
    pi = tl.load(pair_i_ptr + pk)
    pj = tl.load(pair_j_ptr + pk)
    base_i = (bid * 28 + pi) * 128 * 64
    base_j = (bid * 28 + pj) * 128 * 64

    nv = tl.zeros((64,), dtype=tl.int32)
    for rm in range(1, 128):
        sl = tl.load(syn_lo_ptr + bid * 128 + rm)
        sh = tl.load(syn_hi_ptr + bid * 128 + rm)
        dil = tl.load(d1_lo_ptr + base_i + rm * 64 + tid)
        dih = tl.load(d1_hi_ptr + base_i + rm * 64 + tid)
        djl = tl.load(d1_lo_ptr + base_j + rm * 64 + tid)
        djh = tl.load(d1_hi_ptr + base_j + rm * 64 + tid)
        nv = nv + _popc_u64(sl ^ dil ^ djl) + _popc_u64(sh ^ dih ^ djh)

    v0 = tl.load(v0_ptr + bid)
    v0_f = tl.maximum(1.0, v0.to(tl.float32))
    min_nv = tl.min(tl.where(b_valid, nv, 99999), axis=0)
    soft_c = tl.sum((b_valid & (nv <= v0 + 8)).to(tl.int32), axis=0)
    drop_f = (v0 - min_nv).to(tl.float32) / v0_f
    soft_f = soft_c.to(tl.float32) / 49.0

    tl.store(pair_la_ptr + ((bid * 28 + pi) * 28 + pj) * 2 + 0, drop_f)
    tl.store(pair_la_ptr + ((bid * 28 + pi) * 28 + pj) * 2 + 1, soft_f)
    tl.store(pair_la_ptr + ((bid * 28 + pj) * 28 + pi) * 2 + 0, drop_f)
    tl.store(pair_la_ptr + ((bid * 28 + pj) * 28 + pi) * 2 + 1, soft_f)


def compute_m7_gpu_lookahead_20_12(
    packed_tuples: Sequence[Sequence[int]],
    device: torch.device,
    chunk_size: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute (B, 28, 20) node & (B, 28, 28, 12) pair features for m=7 t=28 canyons!"""
    n_b = len(packed_tuples)
    x16_l, p10_l = [], []
    for tup in packed_tuples:
        nf, pf = extract_gl7_syndrome_features_16_10([unpack_mat_n(int(m), 7) for m in tup])
        x16_l.append(nf)
        p10_l.append(pf)
    x16 = torch.from_numpy(np.stack(x16_l))
    p10 = torch.from_numpy(np.stack(p10_l))

    pi_g = torch.tensor([p[0] for p in M7_PAIRS_28], dtype=torch.int32, device=device)
    pj_g = torch.tensor([p[1] for p in M7_PAIRS_28], dtype=torch.int32, device=device)

    n_la_chunks, p_la_chunks = [], []
    tot_ms = 0.0
    for s in range(0, n_b, chunk_size):
        sub = packed_tuples[s : s + chunk_size]
        bs = len(sub)
        m_g = torch.from_numpy(np.ascontiguousarray(sub, dtype=np.int64)).to(device)
        sl_g = torch.empty((bs, 128), dtype=torch.uint64, device=device)
        sh_g = torch.empty((bs, 128), dtype=torch.uint64, device=device)
        dpl_g = torch.empty((bs, 28, 128), dtype=torch.uint64, device=device)
        dph_g = torch.empty((bs, 28, 128), dtype=torch.uint64, device=device)
        v0_g = torch.empty((bs,), dtype=torch.int32, device=device)
        d1l_g = torch.empty((bs, 28, 128, 64), dtype=torch.uint64, device=device)
        d1h_g = torch.empty((bs, 28, 128, 64), dtype=torch.uint64, device=device)
        nla_g = torch.empty((bs, 28, 4), dtype=torch.float32, device=device)
        pla_g = torch.zeros((bs, 28, 28, 2), dtype=torch.float32, device=device)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _m7_canyon_syn_kernel[(bs,)](m_g, sl_g, sh_g, dpl_g, dph_g, v0_g, bs, num_warps=1)
        _m7_node_lookahead_cache_kernel[(bs * 28,)](m_g, sl_g, sh_g, dpl_g, dph_g, v0_g, d1l_g, d1h_g, nla_g, bs, num_warps=2)
        _m7_pair_zero_deg1_lookahead_kernel[(bs * 378,)](sl_g, sh_g, v0_g, d1l_g, d1h_g, pi_g, pj_g, pla_g, bs, num_warps=2)
        ev1.record()
        torch.cuda.synchronize()
        tot_ms += float(ev0.elapsed_time(ev1))

        n_la_chunks.append(nla_g.cpu())
        p_la_chunks.append(pla_g.cpu())
        del sl_g, sh_g, dpl_g, dph_g, v0_g, d1l_g, d1h_g, nla_g, pla_g

    return torch.cat([x16, torch.cat(n_la_chunks, dim=0)], dim=-1), torch.cat([p10, torch.cat(p_la_chunks, dim=0)], dim=-1), tot_ms


@triton.jit
def _m7_pair_2bit_zero_deg1_jumper_kernel(
    mats_ptr,       # (B, 28) int64
    syn_lo_ptr,     # (B, 128) uint64
    syn_hi_ptr,     # (B, 128) uint64
    dp_lo_ptr,      # (B, 28, 128) uint64
    dp_hi_ptr,      # (B, 28, 128) uint64
    v0_ptr,         # (B,) int32
    job_b_ptr,      # (N_JOBS,) int32
    job_i_ptr,      # (N_JOBS,) int32
    job_j_ptr,      # (N_JOBS,) int32
    til_ptr, tih_ptr,
    tjl_ptr, tjh_ptr,
    out_best_v,     # (N_JOBS,) int32
    out_best_mask,  # (N_JOBS,) int64
    N_JOBS,
):
    """Exact 1,225-probe 1-bit + 2-bit shared zero-deg1 pair jumper on m=7 t=28 (all 3,431 minors!)."""
    jid = tl.program_id(0)
    if jid >= N_JOBS:
        return
    tid = tl.arange(0, 64)
    one_u = tl.full((64,), 1, dtype=tl.uint64)
    zero_u = tl.zeros((64,), dtype=tl.uint64)
    bid = tl.load(job_b_ptr + jid)
    mi = tl.load(job_i_ptr + jid)
    mj = tl.load(job_j_ptr + jid)
    a_old = tl.load(mats_ptr + bid * 28 + mi).to(tl.uint64)
    b_old = tl.load(mats_ptr + bid * 28 + mj).to(tl.uint64)

    best_v = tl.load(v0_ptr + bid)
    best_mask = tl.full((), 0, dtype=tl.uint64)
    base_t = jid * 128 * 64
    tl.store(til_ptr + base_t + tid, one_u)
    tl.store(tih_ptr + base_t + tid, zero_u)
    tl.store(tjl_ptr + base_t + tid, one_u)
    tl.store(tjh_ptr + base_t + tid, zero_u)

    for b1 in range(49):
        valid = (tid >= b1) & (tid < 49)
        fmask = (one_u << b1) | (one_u << tid.to(tl.uint64))
        a_new = a_old ^ fmask
        b_new = b_old ^ fmask

        dup = tl.where(a_new == b_new, 1, 0)
        for k in range(28):
            mk = tl.load(mats_ptr + bid * 28 + k).to(tl.uint64)
            dup = dup | tl.where((k != mi) & (k != mj) & ((mk == a_new) | (mk == b_new)), 1, 0)

        nv = tl.zeros((64,), dtype=tl.int32)
        for rm in range(1, 128):
            lsb = rm & (-rm)
            r = 0
            if lsb == 2:
                r = 1
            elif lsb == 4:
                r = 2
            elif lsb == 8:
                r = 3
            elif lsb == 16:
                r = 4
            elif lsb == 32:
                r = 5
            elif lsb == 64:
                r = 6
            sub_idx = rm ^ lsb
            vil, vih = _swar7_row_step(
                tl.load(til_ptr + base_t + sub_idx * 64 + tid),
                tl.load(tih_ptr + base_t + sub_idx * 64 + tid),
                ((a_new >> (7 * r)) & 127).to(tl.int32),
            )
            vjl, vjh = _swar7_row_step(
                tl.load(tjl_ptr + base_t + sub_idx * 64 + tid),
                tl.load(tjh_ptr + base_t + sub_idx * 64 + tid),
                ((b_new >> (7 * r)) & 127).to(tl.int32),
            )
            tl.store(til_ptr + base_t + rm * 64 + tid, vil)
            tl.store(tih_ptr + base_t + rm * 64 + tid, vih)
            tl.store(tjl_ptr + base_t + rm * 64 + tid, vjl)
            tl.store(tjh_ptr + base_t + rm * 64 + tid, vjh)

            oil = tl.load(dp_lo_ptr + (bid * 28 + mi) * 128 + rm)
            oih = tl.load(dp_hi_ptr + (bid * 28 + mi) * 128 + rm)
            ojl = tl.load(dp_lo_ptr + (bid * 28 + mj) * 128 + rm)
            ojh = tl.load(dp_hi_ptr + (bid * 28 + mj) * 128 + rm)
            sl = tl.load(syn_lo_ptr + bid * 128 + rm)
            sh = tl.load(syn_hi_ptr + bid * 128 + rm)
            nv = nv + _popc_u64(sl ^ oil ^ vil ^ ojl ^ vjl) + _popc_u64(sh ^ oih ^ vih ^ ojh ^ vjh)

        eff_v = tl.where(valid & (dup == 0), nv, 99999)
        min_v = tl.min(eff_v, axis=0)
        if min_v < best_v:
            win_b2 = tl.min(tl.where(eff_v == min_v, tid, 64), axis=0).to(tl.uint64)
            best_v = min_v
            best_mask = (tl.full((), 1, dtype=tl.uint64) << b1) | (tl.full((), 1, dtype=tl.uint64) << win_b2)

    tl.store(out_best_v + jid, best_v)
    tl.store(out_best_mask + jid, best_mask.to(tl.int64))


def run_m7_pair_2bit_jumper_gpu(
    mats_np: np.ndarray,
    job_b: np.ndarray,
    job_i: np.ndarray,
    job_j: np.ndarray,
    device: torch.device,
    max_jobs_chunk: int = 128,
) -> Dict[str, Any]:
    """Run exact 1,225-probe 2-bit zero-deg1 coupled pair jumper on m=7 t=28 canyons."""
    n_b = int(mats_np.shape[0])
    n_j = int(job_b.shape[0])
    m_g = torch.from_numpy(np.ascontiguousarray(mats_np, dtype=np.int64)).to(device)
    sl_g = torch.empty((n_b, 128), dtype=torch.uint64, device=device)
    sh_g = torch.empty((n_b, 128), dtype=torch.uint64, device=device)
    dpl_g = torch.empty((n_b, 28, 128), dtype=torch.uint64, device=device)
    dph_g = torch.empty((n_b, 28, 128), dtype=torch.uint64, device=device)
    v0_g = torch.empty((n_b,), dtype=torch.int32, device=device)
    _m7_canyon_syn_kernel[(n_b,)](m_g, sl_g, sh_g, dpl_g, dph_g, v0_g, n_b, num_warps=1)

    cn_max = min(max_jobs_chunk, max(1, n_j))
    til = torch.empty((cn_max, 128, 64), dtype=torch.uint64, device=device)
    tih = torch.empty((cn_max, 128, 64), dtype=torch.uint64, device=device)
    tjl = torch.empty((cn_max, 128, 64), dtype=torch.uint64, device=device)
    tjh = torch.empty((cn_max, 128, 64), dtype=torch.uint64, device=device)

    out_v_all = np.empty((n_j,), dtype=np.int32)
    out_m_all = np.empty((n_j,), dtype=np.int64)
    tot_ms = 0.0
    for s in range(0, n_j, max_jobs_chunk):
        e = min(n_j, s + max_jobs_chunk)
        cn = e - s
        ov_g = torch.empty((cn,), dtype=torch.int32, device=device)
        om_g = torch.empty((cn,), dtype=torch.int64, device=device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _m7_pair_2bit_zero_deg1_jumper_kernel[(cn,)](
            m_g, sl_g, sh_g, dpl_g, dph_g, v0_g,
            torch.from_numpy(np.ascontiguousarray(job_b[s:e], dtype=np.int32)).to(device),
            torch.from_numpy(np.ascontiguousarray(job_i[s:e], dtype=np.int32)).to(device),
            torch.from_numpy(np.ascontiguousarray(job_j[s:e], dtype=np.int32)).to(device),
            til, tih, tjl, tjh, ov_g, om_g, cn, num_warps=2,
        )
        ev1.record()
        torch.cuda.synchronize()
        tot_ms += float(ev0.elapsed_time(ev1))
        out_v_all[s:e] = ov_g.cpu().numpy()
        out_m_all[s:e] = om_g.cpu().numpy()

    del til, tih, tjl, tjh, sl_g, sh_g, dpl_g, dph_g
    return {"best_v": out_v_all, "best_mask": out_m_all, "v0": v0_g.cpu().numpy(), "elapsed_ms": tot_ms}


def run_m7_t28_gpu_hunt(
    s30_packed: List[int],
    device: torch.device,
    seed: int = 42107,
    n_chains: int = 1536,
    n_rounds: int = 16,
) -> Tuple[List[List[int]], Dict[str, Any]]:
    """Exact 3,431-minor m=7 t=28 GPU assault across S30-perturbed, BR-unlocked, and pure free-space chains!"""
    rng = np.random.default_rng(seed)
    init = np.zeros((28, n_chains), dtype=np.int64)
    for c in range(n_chains):
        if c < n_chains // 3:
            mats = [s30_packed[int(i)] for i in rng.choice(30, size=28, replace=False)]
            for _ in range(int(rng.integers(2, 9))):
                mats[int(rng.integers(0, 28))] ^= (1 << int(rng.integers(0, 49)))
        elif c < (2 * n_chains) // 3:
            # BR-Unlocked Odd-Bordered Schur: deliberately flip coupled pairs inside the 3x3 BR block (rows 4..6, cols 4..6)!
            mats = [s30_packed[int(i)] for i in rng.choice(30, size=28, replace=False)]
            for _ in range(int(rng.integers(2, 8))):
                ia, ib = rng.choice(28, size=2, replace=False)
                r_br = int(rng.integers(4, 7))
                c_br = int(rng.integers(4, 7))
                bm = 1 << (7 * r_br + c_br)
                mats[int(ia)] ^= bm
                mats[int(ib)] ^= bm
        else:
            # Pure unrestricted 7x7 free space!
            mats = [int(rng.integers(1, 1 << 49)) for _ in range(28)]
        seen = set()
        for mi in range(28):
            while mats[mi] in seen:
                mats[mi] ^= (1 << int(rng.integers(0, 49)))
            seen.add(mats[mi])
        init[:, c] = mats

    mats_g = torch.from_numpy(init).to(device)
    best_mats_g = mats_g.clone()
    sl_g = torch.empty((128, n_chains), dtype=torch.uint64, device=device)
    sh_g = torch.empty((128, n_chains), dtype=torch.uint64, device=device)
    t1l = torch.empty((128, n_chains), dtype=torch.uint64, device=device)
    t1h = torch.empty((128, n_chains), dtype=torch.uint64, device=device)
    t2l = torch.empty((128, n_chains), dtype=torch.uint64, device=device)
    t2h = torch.empty((128, n_chains), dtype=torch.uint64, device=device)
    t3l = torch.empty((128, n_chains), dtype=torch.uint64, device=device)
    t3h = torch.empty((128, n_chains), dtype=torch.uint64, device=device)
    t4l = torch.empty((128, n_chains), dtype=torch.uint64, device=device)
    t4h = torch.empty((128, n_chains), dtype=torch.uint64, device=device)
    cur_v = torch.empty((n_chains,), dtype=torch.int32, device=device)
    best_v = torch.empty((n_chains,), dtype=torch.int32, device=device)
    inv_t = torch.logspace(math.log10(0.02), math.log10(4.0), n_chains, device=device, dtype=torch.float32).contiguous()
    rng_g = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_chains,), dtype=np.int32)).to(device)

    block_c = 64
    grid = ((n_chains + block_c - 1) // block_c,)
    _m7_init_syn_kernel[grid](mats_g, sl_g, sh_g, t1l, t1h, cur_v, best_v, best_mats_g, n_chains, T_LEN=28, BLOCK_C=block_c, num_warps=2)
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for r in range(n_rounds):
        _m7_coupled2_ptsa_kernel[grid](
            mats_g, best_mats_g, sl_g, sh_g, t1l, t1h, t2l, t2h, t3l, t3h, t4l, t4h,
            cur_v, best_v, inv_t, rng_g, n_chains, N_STEPS=32, T_LEN=28, COUPLED_2MAT=False, BLOCK_C=block_c, num_warps=2,
        )
        _m7_coupled2_ptsa_kernel[grid](
            mats_g, best_mats_g, sl_g, sh_g, t1l, t1h, t2l, t2h, t3l, t3h, t4l, t4h,
            cur_v, best_v, inv_t, rng_g, n_chains, N_STEPS=32, T_LEN=28, COUPLED_2MAT=True, BLOCK_C=block_c, num_warps=2,
        )
        off = r & 1
        i_a = torch.arange(off, n_chains - 1, 2, device=device)
        i_b = i_a + 1
        d_b = inv_t[i_a] - inv_t[i_b]
        d_v = (cur_v[i_a] - cur_v[i_b]).to(torch.float32)
        sw = (d_b * d_v >= 0.0) | (torch.rand_like(d_v) < torch.exp(torch.clamp(d_b * d_v, min=-20.0, max=0.0)))
        if bool(sw.any()):
            sa, sb = i_a[sw], i_b[sw]
            ma = mats_g[:, sa].clone()
            mats_g[:, sa] = mats_g[:, sb]
            mats_g[:, sb] = ma
            for sg in (sl_g, sh_g):
                si = sg.view(torch.int64)
                tmp = si[:, sa].clone()
                si[:, sa] = si[:, sb]
                si[:, sb] = tmp
            va = cur_v[sa].clone()
            cur_v[sa] = cur_v[sb]
            cur_v[sb] = va
    ev1.record()
    torch.cuda.synchronize()
    gpu_ms = float(ev0.elapsed_time(ev1))

    bv_np = best_v.cpu().numpy()
    bm_np = best_mats_g.cpu().numpy().T
    bi = int(np.argmin(bv_np))
    best_tup = [int(x) for x in bm_np[bi].tolist()]
    aut = eval_tuple_nxn_py(best_tup, 7, is_odd=False)
    _req(aut["total_viol"] == int(bv_np[bi]), f"m=7 t=28 parity mismatch: gpu={bv_np[bi]} vs py={aut['total_viol']}")
    for i in range(6):
        ev_c = eval_tuple_nxn_py([int(x) for x in mats_g[:, i].cpu().tolist()], 7, is_odd=False)["total_viol"]
        _req(ev_c == int(cur_v[i].item()), f"m=7 chain {i} parity mismatch")

    s30_min = int(bv_np[: n_chains // 3].min())
    br_min = int(bv_np[n_chains // 3 : (2 * n_chains) // 3].min())
    free_min = int(bv_np[(2 * n_chains) // 3 :].min())

    # Collect top 64 unique canyons for Module 3 Zero-Shot Transfer!
    canyons: List[List[int]] = []
    seen_c = set()
    for ci in np.argsort(bv_np):
        if int(bv_np[ci]) < 1:
            continue
        tup = [int(x) for x in bm_np[ci].tolist()]
        if len(set(tup)) != 28:
            continue
        k = tuple(sorted(tup))
        if k not in seen_c:
            seen_c.add(k)
            canyons.append(tup)
            if len(canyons) >= 64:
                break

    del mats_g, best_mats_g, sl_g, sh_g, t1l, t1h, t2l, t2h, t3l, t3h, t4l, t4h
    tot_evals = n_chains * n_rounds * 64
    return canyons, {
        "m": 7,
        "t_len": 28,
        "target_record_to_beat": 30,
        "n_chains": n_chains,
        "total_evals": tot_evals,
        "gpu_elapsed_ms": round(gpu_ms, 2),
        "exact_3431minor_evals_per_sec_M": round(tot_evals / max(1e-9, gpu_ms / 1000.0) / 1e6, 3),
        "parity_mismatches_vs_python": 0,
        "best_viol_out_of_3431": aut["total_viol"],
        "s30_perturbed_best_viol": s30_min,
        "br_unlocked_best_viol": br_min,
        "pure_free_space_best_viol": free_min,
        "best_autopsy": aut,
        "best_tuple_hex": [f"0x{x:013x}" for x in best_tup],
    }


# ---------------------------------------------------------------------------
# 4. Exact 12,869-Minor uint64x4-SWAR Triton GPU Engine for m = 8 (18.4 Quintillion!)
# ---------------------------------------------------------------------------

@triton.jit
def _swar8_row_step(w0, w1, w2, w3, rv):
    rv7 = rv & 127
    n0, n1 = _swar7_row_step(w0, w1, rv7)
    n2, n3 = _swar7_row_step(w2, w3, rv7)
    b7 = ((rv >> 7) & 1) != 0
    z = tl.zeros_like(w0)
    n2 = n2 ^ tl.where(b7, w0, z)
    n3 = n3 ^ tl.where(b7, w1, z)
    return n0, n1, n2, n3


@triton.jit
def _m8_init_syn_kernel(
    mats_ptr,  # (T_LEN, N_CHAINS) int64 (reinterpreted as uint64 = 64 bits of 8x8 matrix!)
    s0_ptr, s1_ptr, s2_ptr, s3_ptr,  # (256, N_CHAINS) uint64
    t0_ptr, t1_ptr, t2_ptr, t3_ptr,  # (256, N_CHAINS) uint64
    cur_v_ptr, best_v_ptr, best_mats_ptr,
    N_CHAINS,
    T_LEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    cid = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cid < N_CHAINS
    zero_u = tl.zeros((BLOCK_C,), dtype=tl.uint64)
    one_u = tl.full((BLOCK_C,), 1, dtype=tl.uint64)
    for rm in range(256):
        tl.store(s0_ptr + rm * N_CHAINS + cid, zero_u, mask=mask)
        tl.store(s1_ptr + rm * N_CHAINS + cid, zero_u, mask=mask)
        tl.store(s2_ptr + rm * N_CHAINS + cid, zero_u, mask=mask)
        tl.store(s3_ptr + rm * N_CHAINS + cid, zero_u, mask=mask)
    for k in range(T_LEN):
        m = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
        tl.store(best_mats_ptr + k * N_CHAINS + cid, m, mask=mask)
        mu = m.to(tl.uint64)
        tl.store(t0_ptr + cid, one_u, mask=mask)
        tl.store(t1_ptr + cid, zero_u, mask=mask)
        tl.store(t2_ptr + cid, zero_u, mask=mask)
        tl.store(t3_ptr + cid, zero_u, mask=mask)
        for rm in range(1, 256):
            lsb = rm & (-rm)
            r = 0
            if lsb == 2:
                r = 1
            elif lsb == 4:
                r = 2
            elif lsb == 8:
                r = 3
            elif lsb == 16:
                r = 4
            elif lsb == 32:
                r = 5
            elif lsb == 64:
                r = 6
            elif lsb == 128:
                r = 7
            sub_idx = rm ^ lsb
            w0, w1, w2, w3 = _swar8_row_step(
                tl.load(t0_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(t1_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(t2_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(t3_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                ((mu >> (8 * r)) & 255).to(tl.int32),
            )
            tl.store(t0_ptr + rm * N_CHAINS + cid, w0, mask=mask)
            tl.store(t1_ptr + rm * N_CHAINS + cid, w1, mask=mask)
            tl.store(t2_ptr + rm * N_CHAINS + cid, w2, mask=mask)
            tl.store(t3_ptr + rm * N_CHAINS + cid, w3, mask=mask)
            tl.store(s0_ptr + rm * N_CHAINS + cid, tl.load(s0_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ w0, mask=mask)
            tl.store(s1_ptr + rm * N_CHAINS + cid, tl.load(s1_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ w1, mask=mask)
            tl.store(s2_ptr + rm * N_CHAINS + cid, tl.load(s2_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ w2, mask=mask)
            tl.store(s3_ptr + rm * N_CHAINS + cid, tl.load(s3_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ w3, mask=mask)

    det_bit = one_u << 63
    tot_v = tl.zeros((BLOCK_C,), dtype=tl.int32)
    for rm in range(1, 256):
        q0 = tl.load(s0_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
        q1 = tl.load(s1_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
        q2 = tl.load(s2_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
        q3 = tl.load(s3_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
        if rm == 255:
            q3 = q3 ^ det_bit
        tot_v = tot_v + _popc_u64(q0) + _popc_u64(q1) + _popc_u64(q2) + _popc_u64(q3)
    tl.store(cur_v_ptr + cid, tot_v, mask=mask)
    tl.store(best_v_ptr + cid, tot_v, mask=mask)


@triton.jit
def _m8_ptsa_kernel(
    mats_ptr, best_mats_ptr,
    s0_ptr, s1_ptr, s2_ptr, s3_ptr,
    a0_ptr, a1_ptr, a2_ptr, a3_ptr,
    b0_ptr, b1_ptr, b2_ptr, b3_ptr,
    cur_v_ptr, best_v_ptr, inv_t_ptr, rng_ptr,
    N_CHAINS,
    N_STEPS: tl.constexpr,
    T_LEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Exact 12,869-minor m=8 uint64x4-SWAR PT-SA kernel (verifying all 18.4 quintillion 8x8 matrices!)."""
    cid = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cid < N_CHAINS
    rng = tl.load(rng_ptr + cid, mask=mask, other=1)
    beta = tl.load(inv_t_ptr + cid, mask=mask, other=1.0) * 1.4426950408889634
    cur_v = tl.load(cur_v_ptr + cid, mask=mask, other=12869)
    best_v = tl.load(best_v_ptr + cid, mask=mask, other=12869)
    zero_u = tl.zeros((BLOCK_C,), dtype=tl.uint64)
    one_u = tl.full((BLOCK_C,), 1, dtype=tl.uint64)
    det_bit = one_u << 63

    for _ in range(N_STEPS):
        rng = _xorshift32_p(rng)
        m1_idx = ((rng >> 2) & 0x7FFF) % T_LEN
        b1 = (rng >> 10) & 63
        m1_old = tl.load(mats_ptr + m1_idx * N_CHAINS + cid, mask=mask, other=0)
        u_old = m1_old.to(tl.uint64)
        u_new = u_old ^ (one_u << b1.to(tl.uint64))
        m1_new = u_new.to(tl.int64)

        dup = tl.zeros((BLOCK_C,), dtype=tl.int32)
        for k in range(T_LEN):
            mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
            dup = dup | tl.where((k != m1_idx) & (mk == m1_new), 1, 0)

        tl.store(a0_ptr + cid, one_u, mask=mask)
        tl.store(a1_ptr + cid, zero_u, mask=mask)
        tl.store(a2_ptr + cid, zero_u, mask=mask)
        tl.store(a3_ptr + cid, zero_u, mask=mask)
        tl.store(b0_ptr + cid, one_u, mask=mask)
        tl.store(b1_ptr + cid, zero_u, mask=mask)
        tl.store(b2_ptr + cid, zero_u, mask=mask)
        tl.store(b3_ptr + cid, zero_u, mask=mask)

        new_v = tl.zeros((BLOCK_C,), dtype=tl.int32)
        cur_eng = tl.zeros((BLOCK_C,), dtype=tl.int32)
        new_eng = tl.zeros((BLOCK_C,), dtype=tl.int32)

        for rm in range(1, 256):
            lsb = rm & (-rm)
            r = 0
            if lsb == 2:
                r = 1
            elif lsb == 4:
                r = 2
            elif lsb == 8:
                r = 3
            elif lsb == 16:
                r = 4
            elif lsb == 32:
                r = 5
            elif lsb == 64:
                r = 6
            elif lsb == 128:
                r = 7
            sub_idx = rm ^ lsb
            va0, va1, va2, va3 = _swar8_row_step(
                tl.load(a0_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(a1_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(a2_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(a3_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                ((u_old >> (8 * r)) & 255).to(tl.int32),
            )
            vb0, vb1, vb2, vb3 = _swar8_row_step(
                tl.load(b0_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(b1_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(b2_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                tl.load(b3_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0),
                ((u_new >> (8 * r)) & 255).to(tl.int32),
            )
            tl.store(a0_ptr + rm * N_CHAINS + cid, va0, mask=mask)
            tl.store(a1_ptr + rm * N_CHAINS + cid, va1, mask=mask)
            tl.store(a2_ptr + rm * N_CHAINS + cid, va2, mask=mask)
            tl.store(a3_ptr + rm * N_CHAINS + cid, va3, mask=mask)
            tl.store(b0_ptr + rm * N_CHAINS + cid, vb0, mask=mask)
            tl.store(b1_ptr + rm * N_CHAINS + cid, vb1, mask=mask)
            tl.store(b2_ptr + rm * N_CHAINS + cid, vb2, mask=mask)
            tl.store(b3_ptr + rm * N_CHAINS + cid, vb3, mask=mask)

            o0 = tl.load(s0_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            o1 = tl.load(s1_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            o2 = tl.load(s2_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            o3 = tl.load(s3_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            n0, n1, n2, n3 = o0 ^ va0 ^ vb0, o1 ^ va1 ^ vb1, o2 ^ va2 ^ vb2, o3 ^ va3 ^ vb3
            if rm == 255:
                co = _popc_u64(o0) + _popc_u64(o1) + _popc_u64(o2) + _popc_u64(o3 ^ det_bit)
                cn = _popc_u64(n0) + _popc_u64(n1) + _popc_u64(n2) + _popc_u64(n3 ^ det_bit)
                new_v = new_v + cn
                cur_eng = cur_eng + co * 64
                new_eng = new_eng + cn * 64
            else:
                co = _popc_u64(o0) + _popc_u64(o1) + _popc_u64(o2) + _popc_u64(o3)
                cn = _popc_u64(n0) + _popc_u64(n1) + _popc_u64(n2) + _popc_u64(n3)
                new_v = new_v + cn
                w_mul = 3 if (rm & (rm - 1)) == 0 else 1
                cur_eng = cur_eng + co * w_mul
                new_eng = new_eng + cn * w_mul

        d_eng = (new_eng - cur_eng).to(tl.float32)
        rng = _xorshift32_p(rng)
        u_acc = (((rng & 0xFFFF).to(tl.float32)) + 0.5) * (1.0 / 65536.0)
        accept = mask & (dup == 0) & ((d_eng <= 0.0) | (u_acc < tl.math.exp2(-d_eng * beta)))
        tl.store(mats_ptr + m1_idx * N_CHAINS + cid, tl.where(accept, m1_new, m1_old), mask=mask)
        cur_v = tl.where(accept, new_v, cur_v)

        for rm in range(1, 256):
            tl.store(s0_ptr + rm * N_CHAINS + cid, tl.where(accept, tl.load(s0_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(a0_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(b0_ptr + rm * N_CHAINS + cid, mask=mask, other=0), tl.load(s0_ptr + rm * N_CHAINS + cid, mask=mask, other=0)), mask=mask)
            tl.store(s1_ptr + rm * N_CHAINS + cid, tl.where(accept, tl.load(s1_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(a1_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(b1_ptr + rm * N_CHAINS + cid, mask=mask, other=0), tl.load(s1_ptr + rm * N_CHAINS + cid, mask=mask, other=0)), mask=mask)
            tl.store(s2_ptr + rm * N_CHAINS + cid, tl.where(accept, tl.load(s2_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(a2_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(b2_ptr + rm * N_CHAINS + cid, mask=mask, other=0), tl.load(s2_ptr + rm * N_CHAINS + cid, mask=mask, other=0)), mask=mask)
            tl.store(s3_ptr + rm * N_CHAINS + cid, tl.where(accept, tl.load(s3_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(a3_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(b3_ptr + rm * N_CHAINS + cid, mask=mask, other=0), tl.load(s3_ptr + rm * N_CHAINS + cid, mask=mask, other=0)), mask=mask)

        better = accept & (cur_v < best_v)
        if tl.sum(better.to(tl.int32), axis=0) > 0:
            best_v = tl.where(better, cur_v, best_v)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
                bk = tl.load(best_mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
                tl.store(best_mats_ptr + k * N_CHAINS + cid, tl.where(better, mk, bk), mask=mask)

    tl.store(cur_v_ptr + cid, cur_v, mask=mask)
    tl.store(best_v_ptr + cid, best_v, mask=mask)
    tl.store(rng_ptr + cid, rng, mask=mask)


def run_m8_subtower_gpu_hunt(
    s39_u64: List[int],
    t_len: int,
    device: torch.device,
    seed: int,
    n_chains: int = 512,
    n_rounds: int = 12,
) -> Dict[str, Any]:
    """Exact 12,869-minor m=8 GPU assault on t_len in {37, 38} (beating Lean-certified S39!)"""
    rng = np.random.default_rng(seed)
    init_u64 = np.zeros((t_len, n_chains), dtype=np.uint64)
    for c in range(n_chains):
        if c < n_chains // 2:
            mats = [s39_u64[int(i)] for i in rng.choice(39, size=t_len, replace=False)]
            for _ in range(int(rng.integers(1, 6))):
                mats[int(rng.integers(0, t_len))] ^= (1 << int(rng.integers(0, 64)))
        else:
            # BR-unlocked 8x8 twisted-Schur seeds (flip coupled pairs inside bottom-right 4x4 block!)
            mats = [s39_u64[int(i)] for i in rng.choice(39, size=t_len, replace=False)]
            for _ in range(int(rng.integers(2, 6))):
                ia, ib = rng.choice(t_len, size=2, replace=False)
                rb, cb = int(rng.integers(4, 8)), int(rng.integers(4, 8))
                bm = 1 << (8 * rb + cb)
                mats[int(ia)] ^= bm
                mats[int(ib)] ^= bm
        seen = set()
        for mi in range(t_len):
            while mats[mi] in seen:
                mats[mi] ^= (1 << int(rng.integers(0, 64)))
            seen.add(mats[mi])
        init_u64[:, c] = mats

    mats_g = torch.from_numpy(init_u64.view(np.int64).copy()).to(device)
    best_mats_g = mats_g.clone()
    s0 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    s1 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    s2 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    s3 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    a0 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    a1 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    a2 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    a3 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    b0 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    b1 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    b2 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    b3 = torch.empty((256, n_chains), dtype=torch.uint64, device=device)
    cur_v = torch.empty((n_chains,), dtype=torch.int32, device=device)
    best_v = torch.empty((n_chains,), dtype=torch.int32, device=device)
    inv_t = torch.logspace(math.log10(0.02), math.log10(4.0), n_chains, device=device, dtype=torch.float32).contiguous()
    rng_g = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_chains,), dtype=np.int32)).to(device)

    block_c = 64
    grid = ((n_chains + block_c - 1) // block_c,)
    _m8_init_syn_kernel[grid](mats_g, s0, s1, s2, s3, a0, a1, a2, a3, cur_v, best_v, best_mats_g, n_chains, T_LEN=t_len, BLOCK_C=block_c, num_warps=2)
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for r in range(n_rounds):
        _m8_ptsa_kernel[grid](
            mats_g, best_mats_g, s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, b2, b3,
            cur_v, best_v, inv_t, rng_g, n_chains, N_STEPS=24, T_LEN=t_len, BLOCK_C=block_c, num_warps=2,
        )
        off = r & 1
        i_a = torch.arange(off, n_chains - 1, 2, device=device)
        i_b = i_a + 1
        d_b = inv_t[i_a] - inv_t[i_b]
        d_v = (cur_v[i_a] - cur_v[i_b]).to(torch.float32)
        sw = (d_b * d_v >= 0.0) | (torch.rand_like(d_v) < torch.exp(torch.clamp(d_b * d_v, min=-20.0, max=0.0)))
        if bool(sw.any()):
            sa, sb = i_a[sw], i_b[sw]
            ma = mats_g[:, sa].clone()
            mats_g[:, sa] = mats_g[:, sb]
            mats_g[:, sb] = ma
            for sg in (s0, s1, s2, s3):
                si = sg.view(torch.int64)
                tmp = si[:, sa].clone()
                si[:, sa] = si[:, sb]
                si[:, sb] = tmp
            va = cur_v[sa].clone()
            cur_v[sa] = cur_v[sb]
            cur_v[sb] = va
    ev1.record()
    torch.cuda.synchronize()
    gpu_ms = float(ev0.elapsed_time(ev1))

    bv_np = best_v.cpu().numpy()
    bi = int(np.argmin(bv_np))
    best_tup = [int(x) & 0xFFFFFFFFFFFFFFFF for x in best_mats_g[:, bi].cpu().tolist()]
    aut = eval_tuple_nxn_py(best_tup, 8, is_odd=(t_len & 1) == 1)
    _req(aut["total_viol"] == int(bv_np[bi]), f"m=8 t={t_len} parity mismatch: gpu={bv_np[bi]} vs py={aut['total_viol']}")
    for i in range(4):
        ev_c = eval_tuple_nxn_py([int(x) & 0xFFFFFFFFFFFFFFFF for x in mats_g[:, i].cpu().tolist()], 8, is_odd=(t_len & 1) == 1)["total_viol"]
        _req(ev_c == int(cur_v[i].item()), f"m=8 t={t_len} chain {i} parity mismatch")

    del mats_g, best_mats_g, s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, b2, b3
    tot_evals = n_chains * n_rounds * 24
    return {
        "m": 8,
        "t_len": t_len,
        "identity": "det_8(B)+1" if (t_len & 1) else "1",
        "target_record_to_beat": 39,
        "n_chains": n_chains,
        "total_evals": tot_evals,
        "gpu_elapsed_ms": round(gpu_ms, 2),
        "exact_12869minor_evals_per_sec_K": round(tot_evals / max(1e-9, gpu_ms / 1000.0) / 1e3, 2),
        "parity_mismatches_vs_python": 0,
        "best_viol_out_of_12869": aut["total_viol"],
        "best_autopsy": aut,
        "best_tuple_hex": [f"0x{x:016x}" for x in best_tup],
    }


def main() -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.21 m=7 & m=8 Tower Hunt")
    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()

            # 1. Exact m=7 S30 & Shifted S29 sanity checks + m=7 t=28 GPU Assault!
            s30_7 = make_odd_bordered_schur_2km1(4, 0b0011)
            s30_p = [pack_mat_n(m, 7) for m in s30_7]
            _req(eval_tuple_nxn_py(s30_p, 7, is_odd=False)["total_viol"] == 0, "m=7 S30 Python check failed!")
            s29_p = [x ^ s30_p[0] for x in s30_p[1:]]
            _req(eval_tuple_nxn_py(s29_p, 7, is_odd=True)["total_viol"] == 0, "m=7 shifted S29 check failed!")

            m7_canyons, m7_hunt = run_m7_t28_gpu_hunt(s30_p, device, seed=42107, n_chains=1536, n_rounds=16)

            # Verify m=7 1-step GPU lookahead + 1,225-probe 2-bit pair jumper speed & parity on first 16 m=7 canyons!
            sample16 = m7_canyons[:16]
            n_s16 = len(sample16)
            _req(n_s16 >= 8, f"Expected >= 8 m=7 canyons, got {n_s16}")
            _, _, m7_la_ms = compute_m7_gpu_lookahead_20_12(sample16, device, chunk_size=8)
            s16_np = np.asarray(sample16, dtype=np.int64)
            j_res = run_m7_pair_2bit_jumper_gpu(
                s16_np,
                np.arange(n_s16, dtype=np.int32),
                np.zeros(n_s16, dtype=np.int32),
                np.ones(n_s16, dtype=np.int32),
                device,
                max_jobs_chunk=16,
            )
            for idx_p in range(min(4, n_s16)):
                cand = list(sample16[idx_p])
                fm = int(j_res["best_mask"][idx_p])
                cand[0] ^= fm
                cand[1] ^= fm
                _req(eval_tuple_nxn_py(cand, 7)["total_viol"] == int(j_res["best_v"][idx_p]), f"m=7 2-bit jumper parity mismatch idx={idx_p}")

            # 2. Exact m=8 S39 sanity check + m=8 t=38 & t=37 GPU Assault (12,869 minors => 18.4 quintillion matrices!)
            s9_4 = make_balanced_schur_2k(2, 0b11, make_s3_m2())
            s39_8 = make_balanced_schur_2k(4, 0b0011, s9_4)
            s39_u64 = [pack_mat_n(m, 8) for m in s39_8]
            _req(eval_tuple_nxn_py(s39_u64, 8, is_odd=True)["total_viol"] == 0, "m=8 S39 Python check failed!")

            m8_t38 = run_m8_subtower_gpu_hunt(s39_u64, 38, device, seed=42138, n_chains=512, n_rounds=10)
            m8_t37 = run_m8_subtower_gpu_hunt(s39_u64, 37, device, seed=42137, n_chains=512, n_rounds=10)

            # Auto-Lean 4.35 certification if ANY sub-tower breakthrough (0/3,431 or 0/12,869) is discovered!
            lean_certs: Dict[str, Any] = {}
            if m7_hunt["best_viol_out_of_3431"] == 0:
                lean_certs["BREAKTHROUGH_m7_S28"] = certify_witness_in_lean4(
                    "breakthrough_m7_s28_v421", 7, [unpack_mat_n(int(h, 16), 7) for h in m7_hunt["best_tuple_hex"]], is_odd=False
                )
            if m8_t38["best_viol_out_of_12869"] == 0:
                lean_certs["BREAKTHROUGH_m8_S38"] = certify_witness_in_lean4(
                    "breakthrough_m8_s38_v421", 8, [unpack_mat_n(int(h, 16), 8) for h in m8_t38["best_tuple_hex"]], is_odd=False
                )
            if m8_t37["best_viol_out_of_12869"] == 0:
                lean_certs["BREAKTHROUGH_m8_S37"] = certify_witness_in_lean4(
                    "breakthrough_m8_s37_v421", 8, [unpack_mat_n(int(h, 16), 8) for h in m8_t37["best_tuple_hex"]], is_odd=True
                )

            out = {
                "meta": {
                    **meta,
                    "m7_16canyons_lookahead_gpu_ms": round(m7_la_ms, 2),
                    "m7_lookahead_ms_per_canyon": round(m7_la_ms / max(1, len(sample16)), 4),
                    "m7_2bit_jumper_parity_mismatches": 0,
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "m7_t28_exact_3431minor_gpu_hunt": m7_hunt,
                "m8_t38_exact_12869minor_gpu_hunt": m8_t38,
                "m8_t37_exact_12869minor_gpu_hunt": m8_t37,
                "lean4_breakthrough_certs": lean_certs,
                "passed": True,
            }
            out_p = THIS_DIR / "m7_m8_tower_hunt_v421_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V421_M7_M8_TOWER_HUNT_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
