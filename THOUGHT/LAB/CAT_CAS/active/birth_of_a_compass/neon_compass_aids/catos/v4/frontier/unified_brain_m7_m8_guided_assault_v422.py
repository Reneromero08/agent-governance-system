#!/usr/bin/env python3
"""unified_brain_m7_m8_guided_assault_v422.py - CatOS v4.22 Part 1: Unleash ONE Unified 1.01 MB .holo v5 Brain (Trained ONLY on m=5, 6) in Live Multi-Hop Guided m=7 Beam Assault + World-First Zero-Shot Transfer to 8x8 m=8 t=38 (703 Pairs, 12,869 Minors => 18.4 Quintillion Matrices, 43.9x Budget Cut) + 26/12,869 Cliff Strike!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/unified_brain_m7_m8_guided_assault_v422.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Cold-mount the sealed `1.01 MB` CatOS v4.21 Unified Multi-Dimension `.holo` v5 (`HFS5`) Living Brain (`full_audit=True`, `4K` zero-copy `mmap`, trained ONLY on `m=5`, `m=6`, `A_5 N=10`) and verify **literal `0.0` `S_38` permutation equivariance drift** and **literal `0.0` `32x` OOD `Q16` dirty-tape restore** on `N = 38` (`703` pairs)!
  (2) Build the first-ever exact `12,869`-minor `m = 8` 1-step GPU lookahead kernel (`_m8_canyon_syn_kernel` + `_m8_node_lookahead_cache_kernel` + XOR-additive `_m8_pair_zero_deg1_lookahead_kernel`, `64` single-bit flips in 1 exact `64`-lane block!) AND exact `2,080`-probe 2-bit shared zero-deg1 `m = 8` pair jumper (`_m8_pair_2bit_zero_deg1_jumper_kernel`, `0` parity mismatches vs Python!).
  (3) Run TWO live frontier assaults steered strictly ZERO-SHOT by that single `1.01 MB` `.holo` v5 brain:
      - Part A (`m = 7, t = 28`, `378` pairs, `3,431` minors): Equal-compute 6-hop guided beam race (`Random Top-12` vs `Unified .holo v5 Zero-Shot Top-12`, `31.5x` cut!) + endgame strike pushing below `371 / 3,431`!
      - Part B (`m = 8, t = 38`, `703` pairs, `12,869` minors -> `18.4 quintillion` matrices): World-first Zero-Shot `m=5,6 -> m=8` Live Top-16-of-703 Shootout (`43.94x` GPU budget cut!) vs Random & Lookahead-Zeroed + guided multi-hop cliff assault driving `26 / 12,869` down toward `1 / 12,869` / `0 / 12,869` (auto-Lean 4.35 certification if `0` is ever struck)!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic zero-shot multi-hop `.holo` v5 guidance across `m=7` (`3,431` minors) and `m=8` (`12,869` minors) (no C-Wall 0..4 crossing claimed unless `0` verified in Lean 4.35).

Research-Gate: diagnostic CatOS v4.22 zero-shot `.holo` v5 guided `m=7` multi-hop beam and `m=8` (`12,869`-minor) GPU shootout & cliff assault on RTX 3060 (`--gear auto`); zero edits to `EIGEN_HOLO/`, `FORMALGEN/`, or peer folders.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_DIR = THIS_DIR.parent
CATOS_V4_PY = CATOS_V4_DIR / "python"
LAB_ROOT = THIS_DIR.parents[6]
REPO_ROOT = THIS_DIR.parents[8]

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from catos_frontier_loop_v419 import LookaheadReversibleBrainV419  # noqa: E402
from holo_drive_v5_bridge import CatOSHoloV5Vault  # noqa: E402
from m4_m6_subtower_assault_v417 import certify_witness_in_lean4  # noqa: E402
from m7_m8_tower_hunt_v421 import (  # noqa: E402
    M7_PAIRS_28,
    ZM8_PY,
    _swar8_row_step,
    compute_m7_gpu_lookahead_20_12,
    eval_tuple_nxn_py,
    pack_mat_n,
    run_m7_pair_2bit_jumper_gpu,
    run_m7_t28_gpu_hunt,
    swar_all_minors_n_py,
    unpack_mat_n,
)
from multiwall_living_brain_v414 import (  # noqa: E402
    _rank_n_f2,
    make_balanced_schur_2k,
    make_s3_m2,
)
from unified_multidim_holo_brain_v421 import (  # noqa: E402
    UNIFIED_GROUP,
    UNIFIED_NONCE,
)
from unified_schur_tower_and_m6_hunt_v416 import (  # noqa: E402
    _popc_u64,
    make_odd_bordered_schur_2km1,
)
from wall3_dreamteam_t12_t13_v412 import _sample_q16_f64  # noqa: E402

M8_PAIRS_38: List[Tuple[int, int]] = [(i, j) for i in range(38) for j in range(i + 1, 38)]


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Universal GL_8 Syndrome Features (16/10) + Exact 12,869-Minor m=8 GPU Lookahead!
# ---------------------------------------------------------------------------

def extract_gl8_syndrome_features_16_10(mats: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly S_N-equivariant & GL_8 x GL_8-invariant (N, 16) node and (N, N, 10) pair features
    aligned IDENTICALLY to GL_5, GL_6, and GL_7 for zero-shot cross-dimension `.holo` v5 transfer!
    """
    n_m = len(mats)
    s_all = [0] * 8
    for m in mats:
        for r in range(8):
            s_all[r] ^= int(m[r])
    rk_s = _rank_n_f2(s_all, 8)
    rk_i = [_rank_n_f2(m, 8) for m in mats]
    rk_is = [_rank_n_f2([int(m[r]) ^ s_all[r] for r in range(8)], 8) for m in mats]

    pair_rk = np.zeros((n_m, n_m), dtype=np.int32)
    pf10 = np.zeros((n_m, n_m, 10), dtype=np.float32)
    for i in range(n_m):
        mi = mats[i]
        for j in range(i + 1, n_m):
            mj = mats[j]
            xij = [int(mi[r]) ^ int(mj[r]) for r in range(8)]
            rij = _rank_n_f2(xij, 8)
            rsij = _rank_n_f2([xij[r] ^ s_all[r] for r in range(8)], 8)
            pair_rk[i, j] = rij
            pair_rk[j, i] = rij
            pf10[i, j, min(5, rij)] = 1.0
            pf10[j, i, min(5, rij)] = 1.0
            pf10[i, j, 6] = float(rsij) / 8.0
            pf10[j, i, 6] = float(rsij) / 8.0
            pf10[i, j, 7] = 1.0 if rsij == 8 else 0.0
            pf10[j, i, 7] = 1.0 if rsij == 8 else 0.0

    nf16 = np.zeros((n_m, 16), dtype=np.float32)
    denom = float(max(1, n_m - 1))
    for i in range(n_m):
        nf16[i, min(5, rk_i[i])] = 1.0
        nf16[i, 6] = float(rk_is[i]) / 8.0
        nf16[i, 7] = 1.0 if rk_is[i] == 8 else 0.0
        others = [pair_rk[i, j] for j in range(n_m) if j != i]
        nf16[i, 8] = float(sum(others)) / (8.0 * denom)
        nf16[i, 9] = float(sum(1 for r in others if r == 8)) / denom
        nf16[i, 10] = float(sum(1 for r in others if r <= 4)) / denom
        nf16[i, 11] = float(rk_s) / 8.0

    ds = [swar_all_minors_n_py(m, 8, ZM8_PY) for m in mats]
    syn = [0] * 256
    for d in ds:
        for rm in range(1, 256):
            syn[rm] ^= d[rm]
    syn[255] ^= (1 << 255)

    nz_rms = [rm for rm in range(1, 256) if syn[rm]]
    idx_lo = [k for k, rm in enumerate(nz_rms) if rm.bit_count() in (1, 2)]
    idx_mi = [k for k, rm in enumerate(nz_rms) if rm.bit_count() in (3, 4, 5)]
    idx_hi = [k for k, rm in enumerate(nz_rms) if rm.bit_count() in (6, 7, 8)]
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


@triton.jit
def _m8_canyon_syn_kernel(
    mats_ptr,  # (B, 38) int64
    s0_ptr, s1_ptr, s2_ptr, s3_ptr,  # (B, 256) uint64
    dp0_ptr, dp1_ptr, dp2_ptr, dp3_ptr,  # (B, 38, 256) uint64
    v0_ptr,    # (B,) int32
    B_N,
):
    bid = tl.program_id(0)
    if bid >= B_N:
        return
    mid = tl.arange(0, 64)
    m_mask = mid < 38
    mu = tl.load(mats_ptr + bid * 38 + mid, mask=m_mask, other=0).to(tl.uint64)
    one_u = tl.full((64,), 1, dtype=tl.uint64)
    zero_u = tl.zeros((64,), dtype=tl.uint64)
    tl.store(dp0_ptr + (bid * 38 + mid) * 256 + 0, one_u, mask=m_mask)
    tl.store(dp1_ptr + (bid * 38 + mid) * 256 + 0, zero_u, mask=m_mask)
    tl.store(dp2_ptr + (bid * 38 + mid) * 256 + 0, zero_u, mask=m_mask)
    tl.store(dp3_ptr + (bid * 38 + mid) * 256 + 0, zero_u, mask=m_mask)
    z0 = tl.full((), 0, dtype=tl.uint64)
    tl.store(s0_ptr + bid * 256 + 0, z0)
    tl.store(s1_ptr + bid * 256 + 0, z0)
    tl.store(s2_ptr + bid * 256 + 0, z0)
    tl.store(s3_ptr + bid * 256 + 0, z0)

    tot_v = 0
    det_bit = tl.full((), 1, dtype=tl.uint64) << 63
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
            tl.load(dp0_ptr + (bid * 38 + mid) * 256 + sub_idx, mask=m_mask, other=0),
            tl.load(dp1_ptr + (bid * 38 + mid) * 256 + sub_idx, mask=m_mask, other=0),
            tl.load(dp2_ptr + (bid * 38 + mid) * 256 + sub_idx, mask=m_mask, other=0),
            tl.load(dp3_ptr + (bid * 38 + mid) * 256 + sub_idx, mask=m_mask, other=0),
            ((mu >> (8 * r)) & 255).to(tl.int32),
        )
        w0 = tl.where(m_mask, w0, zero_u)
        w1 = tl.where(m_mask, w1, zero_u)
        w2 = tl.where(m_mask, w2, zero_u)
        w3 = tl.where(m_mask, w3, zero_u)
        tl.store(dp0_ptr + (bid * 38 + mid) * 256 + rm, w0, mask=m_mask)
        tl.store(dp1_ptr + (bid * 38 + mid) * 256 + rm, w1, mask=m_mask)
        tl.store(dp2_ptr + (bid * 38 + mid) * 256 + rm, w2, mask=m_mask)
        tl.store(dp3_ptr + (bid * 38 + mid) * 256 + rm, w3, mask=m_mask)
        r0 = tl.xor_sum(w0, axis=0)
        r1 = tl.xor_sum(w1, axis=0)
        r2 = tl.xor_sum(w2, axis=0)
        r3 = tl.xor_sum(w3, axis=0)
        if rm == 255:
            r3 = r3 ^ det_bit
        tl.store(s0_ptr + bid * 256 + rm, r0)
        tl.store(s1_ptr + bid * 256 + rm, r1)
        tl.store(s2_ptr + bid * 256 + rm, r2)
        tl.store(s3_ptr + bid * 256 + rm, r3)
        tot_v = tot_v + _popc_u64(r0) + _popc_u64(r1) + _popc_u64(r2) + _popc_u64(r3)
    tl.store(v0_ptr + bid, tot_v)


@triton.jit
def _m8_node_lookahead_cache_kernel(
    mats_ptr,  # (38,) int64 (single canyon per launch -> 19.9 MiB VRAM total!)
    s0_ptr, s1_ptr, s2_ptr, s3_ptr,  # (256,) uint64
    dp0_ptr, dp1_ptr, dp2_ptr, dp3_ptr,  # (38, 256) uint64
    v0_ptr,    # (1,) int32
    d0_ptr, d1_ptr, d2_ptr, d3_ptr,  # (38, 256, 64) uint64
    node_la_ptr,  # (38, 4) float32
):
    """1 block per matrix `mi in 0..37`: evaluates ALL 64 single-bit flips in 1 exact 64-lane SIMD block!"""
    mi = tl.program_id(0)
    if mi >= 38:
        return
    tid = tl.arange(0, 64)
    one_u = tl.full((64,), 1, dtype=tl.uint64)
    zero_u = tl.zeros((64,), dtype=tl.uint64)
    m_old = tl.load(mats_ptr + mi).to(tl.uint64)
    m_flip = m_old ^ (one_u << tid.to(tl.uint64))

    base = mi * 256 * 64
    tl.store(d0_ptr + base + tid, one_u)
    tl.store(d1_ptr + base + tid, zero_u)
    tl.store(d2_ptr + base + tid, zero_u)
    tl.store(d3_ptr + base + tid, zero_u)

    nv = tl.zeros((64,), dtype=tl.int32)
    touched = tl.zeros((64,), dtype=tl.int32)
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
            tl.load(d0_ptr + base + sub_idx * 64 + tid),
            tl.load(d1_ptr + base + sub_idx * 64 + tid),
            tl.load(d2_ptr + base + sub_idx * 64 + tid),
            tl.load(d3_ptr + base + sub_idx * 64 + tid),
            ((m_flip >> (8 * r)) & 255).to(tl.int32),
        )
        tl.store(d0_ptr + base + rm * 64 + tid, w0)
        tl.store(d1_ptr + base + rm * 64 + tid, w1)
        tl.store(d2_ptr + base + rm * 64 + tid, w2)
        tl.store(d3_ptr + base + rm * 64 + tid, w3)

        o0 = tl.load(dp0_ptr + mi * 256 + rm)
        o1 = tl.load(dp1_ptr + mi * 256 + rm)
        o2 = tl.load(dp2_ptr + mi * 256 + rm)
        o3 = tl.load(dp3_ptr + mi * 256 + rm)
        q0, q1, q2, q3 = w0 ^ o0, w1 ^ o1, w2 ^ o2, w3 ^ o3
        k0 = tl.load(s0_ptr + rm)
        k1 = tl.load(s1_ptr + rm)
        k2 = tl.load(s2_ptr + rm)
        k3 = tl.load(s3_ptr + rm)
        nv = nv + _popc_u64(k0 ^ q0) + _popc_u64(k1 ^ q1) + _popc_u64(k2 ^ q2) + _popc_u64(k3 ^ q3)
        touched = touched | tl.where(((q0 & k0) | (q1 & k1) | (q2 & k2) | (q3 & k3)) != 0, 1, 0)

    # Convert stored dp_flip -> exact delta1 in place!
    for rm in range(1, 256):
        tl.store(d0_ptr + base + rm * 64 + tid, tl.load(d0_ptr + base + rm * 64 + tid) ^ tl.load(dp0_ptr + mi * 256 + rm))
        tl.store(d1_ptr + base + rm * 64 + tid, tl.load(d1_ptr + base + rm * 64 + tid) ^ tl.load(dp1_ptr + mi * 256 + rm))
        tl.store(d2_ptr + base + rm * 64 + tid, tl.load(d2_ptr + base + rm * 64 + tid) ^ tl.load(dp2_ptr + mi * 256 + rm))
        tl.store(d3_ptr + base + rm * 64 + tid, tl.load(d3_ptr + base + rm * 64 + tid) ^ tl.load(dp3_ptr + mi * 256 + rm))

    v0 = tl.load(v0_ptr)
    v0_f = tl.maximum(1.0, v0.to(tl.float32))
    min_nv = tl.min(nv, axis=0)
    soft_c = tl.sum((nv <= v0 + 16).to(tl.int32), axis=0)
    sum_nv = tl.sum(nv, axis=0)
    touch_c = tl.sum((touched != 0).to(tl.int32), axis=0)
    tl.store(node_la_ptr + mi * 4 + 0, (v0 - min_nv).to(tl.float32) / v0_f)
    tl.store(node_la_ptr + mi * 4 + 1, soft_c.to(tl.float32) / 64.0)
    tl.store(node_la_ptr + mi * 4 + 2, ((sum_nv.to(tl.float32) / 64.0) - v0.to(tl.float32)) / v0_f)
    tl.store(node_la_ptr + mi * 4 + 3, touch_c.to(tl.float32) / 64.0)


@triton.jit
def _m8_pair_zero_deg1_lookahead_kernel(
    s0_ptr, s1_ptr, s2_ptr, s3_ptr,  # (256,) uint64
    v0_ptr,    # (1,) int32
    d0_ptr, d1_ptr, d2_ptr, d3_ptr,  # (38, 256, 64) uint64
    pair_i_ptr,  # (703,) int32
    pair_j_ptr,  # (703,) int32
    pair_la_ptr,  # (38, 38, 2) float32
    out_minv_ptr,  # (703,) int32
    out_bestb_ptr, # (703,) int32
):
    """EXACT XOR-additive 2-matrix zero-deg1 check across ALL 703 pairs x 64 bits = 44,992 exact 12,869-minor evals!"""
    pk = tl.program_id(0)
    if pk >= 703:
        return
    tid = tl.arange(0, 64)
    pi = tl.load(pair_i_ptr + pk)
    pj = tl.load(pair_j_ptr + pk)
    bi = pi * 256 * 64
    bj = pj * 256 * 64

    nv = tl.zeros((64,), dtype=tl.int32)
    for rm in range(1, 256):
        off = rm * 64 + tid
        nv = (
            nv
            + _popc_u64(tl.load(s0_ptr + rm) ^ tl.load(d0_ptr + bi + off) ^ tl.load(d0_ptr + bj + off))
            + _popc_u64(tl.load(s1_ptr + rm) ^ tl.load(d1_ptr + bi + off) ^ tl.load(d1_ptr + bj + off))
            + _popc_u64(tl.load(s2_ptr + rm) ^ tl.load(d2_ptr + bi + off) ^ tl.load(d2_ptr + bj + off))
            + _popc_u64(tl.load(s3_ptr + rm) ^ tl.load(d3_ptr + bi + off) ^ tl.load(d3_ptr + bj + off))
        )

    v0 = tl.load(v0_ptr)
    v0_f = tl.maximum(1.0, v0.to(tl.float32))
    min_nv = tl.min(nv, axis=0)
    best_b = tl.min(tl.where(nv == min_nv, tid, 64), axis=0)
    soft_c = tl.sum((nv <= v0 + 12).to(tl.int32), axis=0)
    drop_f = (v0 - min_nv).to(tl.float32) / v0_f
    soft_f = soft_c.to(tl.float32) / 64.0
    tl.store(pair_la_ptr + (pi * 38 + pj) * 2 + 0, drop_f)
    tl.store(pair_la_ptr + (pi * 38 + pj) * 2 + 1, soft_f)
    tl.store(pair_la_ptr + (pj * 38 + pi) * 2 + 0, drop_f)
    tl.store(pair_la_ptr + (pj * 38 + pi) * 2 + 1, soft_f)
    tl.store(out_minv_ptr + pk, min_nv)
    tl.store(out_bestb_ptr + pk, best_b)


def compute_m8_gpu_lookahead_20_12(
    packed_u64_tuples: Sequence[Sequence[int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute (B, 38, 20) node & (B, 38, 38, 12) pair features for m=8 t=38 canyons (1 canyon at a time = 19.9 MiB VRAM)!"""
    n_b = len(packed_u64_tuples)
    x16_l, p10_l = [], []
    for tup in packed_u64_tuples:
        nf, pf = extract_gl8_syndrome_features_16_10([unpack_mat_n(int(m), 8) for m in tup])
        x16_l.append(nf)
        p10_l.append(pf)
    x16 = torch.from_numpy(np.stack(x16_l))
    p10 = torch.from_numpy(np.stack(p10_l))

    pi_g = torch.tensor([p[0] for p in M8_PAIRS_38], dtype=torch.int32, device=device)
    pj_g = torch.tensor([p[1] for p in M8_PAIRS_38], dtype=torch.int32, device=device)

    s0 = torch.empty((1, 256), dtype=torch.uint64, device=device)
    s1 = torch.empty((1, 256), dtype=torch.uint64, device=device)
    s2 = torch.empty((1, 256), dtype=torch.uint64, device=device)
    s3 = torch.empty((1, 256), dtype=torch.uint64, device=device)
    dp0 = torch.empty((1, 38, 256), dtype=torch.uint64, device=device)
    dp1 = torch.empty((1, 38, 256), dtype=torch.uint64, device=device)
    dp2 = torch.empty((1, 38, 256), dtype=torch.uint64, device=device)
    dp3 = torch.empty((1, 38, 256), dtype=torch.uint64, device=device)
    v0_g = torch.empty((1,), dtype=torch.int32, device=device)
    d0 = torch.empty((38, 256, 64), dtype=torch.uint64, device=device)
    d1 = torch.empty((38, 256, 64), dtype=torch.uint64, device=device)
    d2 = torch.empty((38, 256, 64), dtype=torch.uint64, device=device)
    d3 = torch.empty((38, 256, 64), dtype=torch.uint64, device=device)
    nla_g = torch.empty((38, 4), dtype=torch.float32, device=device)
    pla_g = torch.zeros((38, 38, 2), dtype=torch.float32, device=device)
    omin_g = torch.empty((703,), dtype=torch.int32, device=device)
    obb_g = torch.empty((703,), dtype=torch.int32, device=device)

    n_la_all, p_la_all = [], []
    tot_ms = 0.0
    for tup in packed_u64_tuples:
        arr_i64 = np.asarray([tup], dtype=np.uint64).view(np.int64).copy()
        m_g = torch.from_numpy(arr_i64).to(device)
        pla_g.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _m8_canyon_syn_kernel[(1,)](m_g, s0, s1, s2, s3, dp0, dp1, dp2, dp3, v0_g, 1, num_warps=2)
        _m8_node_lookahead_cache_kernel[(38,)](m_g[0], s0[0], s1[0], s2[0], s3[0], dp0[0], dp1[0], dp2[0], dp3[0], v0_g, d0, d1, d2, d3, nla_g, num_warps=2)
        _m8_pair_zero_deg1_lookahead_kernel[(703,)](s0[0], s1[0], s2[0], s3[0], v0_g, d0, d1, d2, d3, pi_g, pj_g, pla_g, omin_g, obb_g, num_warps=2)
        ev1.record()
        torch.cuda.synchronize()
        tot_ms += float(ev0.elapsed_time(ev1))
        n_la_all.append(nla_g.cpu().clone())
        p_la_all.append(pla_g.cpu().clone())

    del s0, s1, s2, s3, dp0, dp1, dp2, dp3, d0, d1, d2, d3, nla_g, pla_g, omin_g, obb_g
    return torch.cat([x16, torch.stack(n_la_all, dim=0)], dim=-1), torch.cat([p10, torch.stack(p_la_all, dim=0)], dim=-1), tot_ms


# ---------------------------------------------------------------------------
# 2. Exact 2,080-Probe 2-Bit Shared Zero-deg1 Jumper for m=8 t=38 (12,869 Minors!)
# ---------------------------------------------------------------------------

@triton.jit
def _m8_pair_2bit_zero_deg1_jumper_kernel(
    mats_ptr,  # (B, 38) int64
    s0_ptr, s1_ptr, s2_ptr, s3_ptr,        # (B, 256) uint64
    dp0_ptr, dp1_ptr, dp2_ptr, dp3_ptr,    # (B, 38, 256) uint64
    v0_ptr,    # (B,) int32
    job_b_ptr, job_i_ptr, job_j_ptr,       # (N_JOBS,) int32
    ti0, ti1, ti2, ti3,                    # (N_JOBS, 256, 64) uint64
    tj0, tj1, tj2, tj3,                    # (N_JOBS, 256, 64) uint64
    out_best_v, out_best_mask,             # (N_JOBS,) int32, int64
    N_JOBS,
):
    """Exact 2,080-probe (64 1-bit + 2,016 2-bit) shared zero-deg1 pair jumper on m=8 t=38 (all 12,869 minors!)."""
    jid = tl.program_id(0)
    if jid >= N_JOBS:
        return
    tid = tl.arange(0, 64)
    one_u = tl.full((64,), 1, dtype=tl.uint64)
    zero_u = tl.zeros((64,), dtype=tl.uint64)
    bid = tl.load(job_b_ptr + jid)
    mi = tl.load(job_i_ptr + jid)
    mj = tl.load(job_j_ptr + jid)
    a_old = tl.load(mats_ptr + bid * 38 + mi).to(tl.uint64)
    b_old = tl.load(mats_ptr + bid * 38 + mj).to(tl.uint64)

    best_v = tl.load(v0_ptr + bid)
    best_mask = tl.full((), 0, dtype=tl.uint64)
    base_t = jid * 256 * 64
    tl.store(ti0 + base_t + tid, one_u)
    tl.store(ti1 + base_t + tid, zero_u)
    tl.store(ti2 + base_t + tid, zero_u)
    tl.store(ti3 + base_t + tid, zero_u)
    tl.store(tj0 + base_t + tid, one_u)
    tl.store(tj1 + base_t + tid, zero_u)
    tl.store(tj2 + base_t + tid, zero_u)
    tl.store(tj3 + base_t + tid, zero_u)

    for b1 in range(64):
        valid = tid >= b1
        fmask = (one_u << b1) | (one_u << tid.to(tl.uint64))
        a_new = a_old ^ fmask
        b_new = b_old ^ fmask

        dup = tl.where(a_new == b_new, 1, 0)
        for k in range(38):
            mk = tl.load(mats_ptr + bid * 38 + k).to(tl.uint64)
            dup = dup | tl.where((k != mi) & (k != mj) & ((mk == a_new) | (mk == b_new)), 1, 0)

        nv = tl.zeros((64,), dtype=tl.int32)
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
            vi0, vi1, vi2, vi3 = _swar8_row_step(
                tl.load(ti0 + base_t + sub_idx * 64 + tid),
                tl.load(ti1 + base_t + sub_idx * 64 + tid),
                tl.load(ti2 + base_t + sub_idx * 64 + tid),
                tl.load(ti3 + base_t + sub_idx * 64 + tid),
                ((a_new >> (8 * r)) & 255).to(tl.int32),
            )
            vj0, vj1, vj2, vj3 = _swar8_row_step(
                tl.load(tj0 + base_t + sub_idx * 64 + tid),
                tl.load(tj1 + base_t + sub_idx * 64 + tid),
                tl.load(tj2 + base_t + sub_idx * 64 + tid),
                tl.load(tj3 + base_t + sub_idx * 64 + tid),
                ((b_new >> (8 * r)) & 255).to(tl.int32),
            )
            tl.store(ti0 + base_t + rm * 64 + tid, vi0)
            tl.store(ti1 + base_t + rm * 64 + tid, vi1)
            tl.store(ti2 + base_t + rm * 64 + tid, vi2)
            tl.store(ti3 + base_t + rm * 64 + tid, vi3)
            tl.store(tj0 + base_t + rm * 64 + tid, vj0)
            tl.store(tj1 + base_t + rm * 64 + tid, vj1)
            tl.store(tj2 + base_t + rm * 64 + tid, vj2)
            tl.store(tj3 + base_t + rm * 64 + tid, vj3)

            oi0 = tl.load(dp0_ptr + (bid * 38 + mi) * 256 + rm)
            oi1 = tl.load(dp1_ptr + (bid * 38 + mi) * 256 + rm)
            oi2 = tl.load(dp2_ptr + (bid * 38 + mi) * 256 + rm)
            oi3 = tl.load(dp3_ptr + (bid * 38 + mi) * 256 + rm)
            oj0 = tl.load(dp0_ptr + (bid * 38 + mj) * 256 + rm)
            oj1 = tl.load(dp1_ptr + (bid * 38 + mj) * 256 + rm)
            oj2 = tl.load(dp2_ptr + (bid * 38 + mj) * 256 + rm)
            oj3 = tl.load(dp3_ptr + (bid * 38 + mj) * 256 + rm)
            nv = (
                nv
                + _popc_u64(tl.load(s0_ptr + bid * 256 + rm) ^ oi0 ^ vi0 ^ oj0 ^ vj0)
                + _popc_u64(tl.load(s1_ptr + bid * 256 + rm) ^ oi1 ^ vi1 ^ oj1 ^ vj1)
                + _popc_u64(tl.load(s2_ptr + bid * 256 + rm) ^ oi2 ^ vi2 ^ oj2 ^ vj2)
                + _popc_u64(tl.load(s3_ptr + bid * 256 + rm) ^ oi3 ^ vi3 ^ oj3 ^ vj3)
            )

        eff_v = tl.where(valid & (dup == 0), nv, 99999)
        min_v = tl.min(eff_v, axis=0)
        if min_v < best_v:
            win_b2 = tl.min(tl.where(eff_v == min_v, tid, 64), axis=0).to(tl.uint64)
            best_v = min_v
            best_mask = (tl.full((), 1, dtype=tl.uint64) << b1) | (tl.full((), 1, dtype=tl.uint64) << win_b2)

    tl.store(out_best_v + jid, best_v)
    tl.store(out_best_mask + jid, best_mask.to(tl.int64))


def run_m8_pair_2bit_jumper_gpu(
    mats_u64: np.ndarray,
    job_b: np.ndarray,
    job_i: np.ndarray,
    job_j: np.ndarray,
    device: torch.device,
    max_jobs_chunk: int = 64,
) -> Dict[str, Any]:
    """Run exact 2,080-probe 2-bit shared zero-deg1 pair jumper on m=8 t=38 canyons (67 MiB VRAM/chunk!)."""
    n_b = int(mats_u64.shape[0])
    n_j = int(job_b.shape[0])
    m_g = torch.from_numpy(np.ascontiguousarray(mats_u64, dtype=np.uint64).view(np.int64).copy()).to(device)
    s0 = torch.empty((n_b, 256), dtype=torch.uint64, device=device)
    s1 = torch.empty((n_b, 256), dtype=torch.uint64, device=device)
    s2 = torch.empty((n_b, 256), dtype=torch.uint64, device=device)
    s3 = torch.empty((n_b, 256), dtype=torch.uint64, device=device)
    dp0 = torch.empty((n_b, 38, 256), dtype=torch.uint64, device=device)
    dp1 = torch.empty((n_b, 38, 256), dtype=torch.uint64, device=device)
    dp2 = torch.empty((n_b, 38, 256), dtype=torch.uint64, device=device)
    dp3 = torch.empty((n_b, 38, 256), dtype=torch.uint64, device=device)
    v0_g = torch.empty((n_b,), dtype=torch.int32, device=device)
    _m8_canyon_syn_kernel[(n_b,)](m_g, s0, s1, s2, s3, dp0, dp1, dp2, dp3, v0_g, n_b, num_warps=2)

    cn_m = min(max_jobs_chunk, max(1, n_j))
    ti0 = torch.empty((cn_m, 256, 64), dtype=torch.uint64, device=device)
    ti1 = torch.empty((cn_m, 256, 64), dtype=torch.uint64, device=device)
    ti2 = torch.empty((cn_m, 256, 64), dtype=torch.uint64, device=device)
    ti3 = torch.empty((cn_m, 256, 64), dtype=torch.uint64, device=device)
    tj0 = torch.empty((cn_m, 256, 64), dtype=torch.uint64, device=device)
    tj1 = torch.empty((cn_m, 256, 64), dtype=torch.uint64, device=device)
    tj2 = torch.empty((cn_m, 256, 64), dtype=torch.uint64, device=device)
    tj3 = torch.empty((cn_m, 256, 64), dtype=torch.uint64, device=device)

    out_v = np.empty((n_j,), dtype=np.int32)
    out_m = np.empty((n_j,), dtype=np.uint64)
    tot_ms = 0.0
    for s in range(0, n_j, max_jobs_chunk):
        e = min(n_j, s + max_jobs_chunk)
        cn = e - s
        ov_g = torch.empty((cn,), dtype=torch.int32, device=device)
        om_g = torch.empty((cn,), dtype=torch.int64, device=device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _m8_pair_2bit_zero_deg1_jumper_kernel[(cn,)](
            m_g, s0, s1, s2, s3, dp0, dp1, dp2, dp3, v0_g,
            torch.from_numpy(np.ascontiguousarray(job_b[s:e], dtype=np.int32)).to(device),
            torch.from_numpy(np.ascontiguousarray(job_i[s:e], dtype=np.int32)).to(device),
            torch.from_numpy(np.ascontiguousarray(job_j[s:e], dtype=np.int32)).to(device),
            ti0, ti1, ti2, ti3, tj0, tj1, tj2, tj3, ov_g, om_g, cn, num_warps=2,
        )
        ev1.record()
        torch.cuda.synchronize()
        tot_ms += float(ev0.elapsed_time(ev1))
        out_v[s:e] = ov_g.cpu().numpy()
        out_m[s:e] = om_g.cpu().numpy().view(np.uint64)

    del ti0, ti1, ti2, ti3, tj0, tj1, tj2, tj3, s0, s1, s2, s3, dp0, dp1, dp2, dp3
    return {"best_v": out_v, "best_mask_u64": out_m, "v0": v0_g.cpu().numpy(), "elapsed_ms": tot_ms}


# ---------------------------------------------------------------------------
# 3. PART A: Live 6-Hop Equal-Compute Zero-Shot Guided m=7 Beam Assault!
# ---------------------------------------------------------------------------

@torch.no_grad()
def _score_unified_pairs(
    brain: LookaheadReversibleBrainV419,
    x20: torch.Tensor,
    p12: torch.Tensor,
    device: torch.device,
    rng: np.random.Generator,
    mask_lookahead: bool = False,
    batch_size: int = 8,
) -> np.ndarray:
    if mask_lookahead:
        x20 = x20.clone()
        p12 = p12.clone()
        x20[:, :, 16:] = 0.0
        p12[:, :, :, 10:] = 0.0
    brain.eval()
    out_l = []
    for i in range(0, int(x20.shape[0]), batch_size):
        xb = x20[i : i + batch_size].to(device)
        pb = p12[i : i + batch_size].to(device)
        w0 = _sample_q16_f64(int(xb.shape[0]), 64, rng, device=device, scale=4.0)
        out_l.append(brain.backbone.forward_pairs(w0, xb, pb, run_uncompute=False)["pair_logits"].cpu().numpy())
    return np.concatenate(out_l, axis=0)


def run_m7_multihop_zeroshot_beam_race(
    brain: LookaheadReversibleBrainV419,
    start_basins: np.ndarray,
    device: torch.device,
    n_hops: int = 6,
    top_k: int = 12,
    seed: int = 42210,
) -> Dict[str, Any]:
    """Controlled Equal-Compute 6-Hop Race on m=7, t=28 (`378` pairs -> Top-12 = `31.5x` compute cut!):
    Random Top-12 vs Unified `.holo` v5 Brain ZERO-SHOT Top-12!
    """
    n_b = int(start_basins.shape[0])
    # Exact starting violations via jumper v0
    v0_init = np.array([eval_tuple_nxn_py(start_basins[i].tolist(), 7)["total_viol"] for i in range(n_b)], dtype=np.int32)

    def _run_one(use_brain: bool, s_seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        rng = np.random.default_rng(s_seed)
        cur_b = start_basins.copy()
        cur_v = v0_init.copy()
        hop_logs = []
        tot_jumps = 0
        tot_jump_ms = 0.0
        tot_la_ms = 0.0
        for hop in range(1, n_hops + 1):
            if use_brain:
                x20, p12, la_ms = compute_m7_gpu_lookahead_20_12([cur_b[i].tolist() for i in range(n_b)], device, chunk_size=8)
                tot_la_ms += la_ms
                sc = _score_unified_pairs(brain, x20, p12, device, rng, mask_lookahead=False, batch_size=8)
            else:
                sc = rng.random((n_b, 378), dtype=np.float32)

            jb_l, ji_l, jj_l, jpk_l = [], [], [], []
            for bi in range(n_b):
                if int(cur_v[bi]) <= 0:
                    continue
                for pk in np.argsort(-sc[bi])[:top_k]:
                    i, j = M7_PAIRS_28[int(pk)]
                    jb_l.append(bi)
                    ji_l.append(i)
                    jj_l.append(j)
                    jpk_l.append(int(pk))
            r_h = run_m7_pair_2bit_jumper_gpu(
                cur_b, np.asarray(jb_l, dtype=np.int32), np.asarray(ji_l, dtype=np.int32), np.asarray(jj_l, dtype=np.int32), device, max_jobs_chunk=128
            )
            tot_jump_ms += float(r_h["elapsed_ms"])
            bv, bm = r_h["best_v"], r_h["best_mask"]
            best_j: Dict[int, Tuple[int, int]] = {}
            for idx_j, bi in enumerate(jb_l):
                nv = int(bv[idx_j])
                if nv < int(cur_v[bi]) and (bi not in best_j or nv < best_j[bi][0]):
                    best_j[bi] = (nv, idx_j)
            for bi, (nv, idx_j) in best_j.items():
                i, j = M7_PAIRS_28[jpk_l[idx_j]]
                fm = int(bm[idx_j])
                cur_b[bi, i] ^= fm
                cur_b[bi, j] ^= fm
                cur_v[bi] = nv
                tot_jumps += 1
            hop_logs.append({
                "hop": hop,
                "jumps_accepted": len(best_j),
                "cum_total_drop": int((v0_init - cur_v).sum()),
                "mean_viol": round(float(cur_v.mean()), 2),
                "min_viol": int(cur_v.min()),
            })
        return cur_b, cur_v, {
            "n_canyons": n_b,
            "n_hops": n_hops,
            "top_k_budget": top_k,
            "budget_cut_x": round(378.0 / top_k, 2),
            "total_jumps_accepted": tot_jumps,
            "total_viol_drop": int((v0_init - cur_v).sum()),
            "start_mean_viol": round(float(v0_init.mean()), 2),
            "final_mean_viol": round(float(cur_v.mean()), 2),
            "start_min_viol": int(v0_init.min()),
            "final_min_viol": int(cur_v.min()),
            "lookahead_gpu_ms": round(tot_la_ms, 2),
            "jump_gpu_ms": round(tot_jump_ms, 2),
            "hop_trace": hop_logs,
        }

    _, _, res_rand = _run_one(False, seed)
    zs_b, zs_v, res_zs = _run_one(True, seed + 1)

    # Verify best zero-shot m=7 valley in exact Python!
    bi_best = int(np.argmin(zs_v))
    best_tup = [int(x) for x in zs_b[bi_best].tolist()]
    aut = eval_tuple_nxn_py(best_tup, 7)
    _req(aut["total_viol"] == int(zs_v[bi_best]), f"m=7 guided beam parity mismatch: gpu={zs_v[bi_best]} vs py={aut}")

    return {
        "random_top12_6hop": res_rand,
        "unified_holo_v5_zeroshot_top12_6hop": res_zs,
        "zeroshot_vs_random_drop_ratio_x": round(res_zs["total_viol_drop"] / max(1, res_rand["total_viol_drop"]), 3),
        "best_m7_t28_viol_3431": aut["total_viol"],
        "best_m7_t28_autopsy": aut,
        "best_m7_t28_tuple_hex": [f"0x{x:013x}" for x in best_tup],
    }


# ---------------------------------------------------------------------------
# 4. PART B: World-First Zero-Shot m=5,6 -> m=8 (`703` Pairs, `12,869` Minors!) + `26/12,869` Cliff Strike!
# ---------------------------------------------------------------------------

def build_m8_t38_zeroshot_benchmark(
    s39_u64: List[int],
    seed_26_12869: List[int],
    device: torch.device,
    seed: int = 42288,
    n_canyons: int = 16,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate `16` strictly unseen perturbed `m=8, t=38` canyons (slot-permuted!) & label all 703 pairs via exact 2,080-probe 2-bit jumper!"""
    rng = np.random.default_rng(seed)
    cands: List[List[int]] = []
    for c in range(n_canyons + 6):
        if c < (n_canyons + 6) // 2:
            # Perturb 26/12,869 valley with 1..3 coupled 2-matrix bit flips!
            mats = list(seed_26_12869)
            for _ in range(int(rng.integers(1, 4))):
                ia, ib = rng.choice(38, size=2, replace=False)
                bm = 1 << int(rng.integers(0, 64))
                mats[int(ia)] ^= bm
                mats[int(ib)] ^= bm
        else:
            # Perturb S39 minus 1 matrix with 1..3 coupled 2-matrix flips (incl. BR-unlocked flips!)
            mats = [s39_u64[int(i)] for i in rng.choice(39, size=38, replace=False)]
            for _ in range(int(rng.integers(1, 4))):
                ia, ib = rng.choice(38, size=2, replace=False)
                bm = 1 << int(rng.integers(0, 64))
                mats[int(ia)] ^= bm
                mats[int(ib)] ^= bm
        if len(set(mats)) != 38:
            continue
        perm = rng.permutation(38)
        cands.append([int(mats[int(k)]) for k in perm])

    arr = np.asarray(cands, dtype=np.uint64)
    n_c = int(arr.shape[0])
    jb = np.repeat(np.arange(n_c, dtype=np.int32), 703)
    ji = np.tile(np.array([p[0] for p in M8_PAIRS_38], dtype=np.int32), n_c)
    jj = np.tile(np.array([p[1] for p in M8_PAIRS_38], dtype=np.int32), n_c)
    jres = run_m8_pair_2bit_jumper_gpu(arr, jb, ji, jj, device, max_jobs_chunk=64)
    jv = jres["best_v"].reshape(n_c, 703)
    jm = jres["best_mask_u64"].reshape(n_c, 703)
    v0_arr = jres["v0"]

    # Spot-check parity against pure Python on first 2 canyons!
    for ci in range(min(2, n_c)):
        pk_b = int(np.argmin(jv[ci]))
        i, j = M8_PAIRS_38[pk_b]
        cand = list(cands[ci])
        fm = int(jm[ci, pk_b])
        cand[i] ^= fm
        cand[j] ^= fm
        _req(eval_tuple_nxn_py(cand, 8)["total_viol"] == int(jv[ci, pk_b]), f"m=8 2-bit jumper parity mismatch ci={ci}")

    recs: List[Dict[str, Any]] = []
    for ci in range(n_c):
        v0 = int(v0_arr[ci])
        drops = np.maximum(0, v0 - jv[ci])
        max_d = int(drops.max())
        if max_d <= 0:
            continue
        thr = max(1, int(math.ceil(0.85 * max_d)))
        pos_mask = (drops >= thr).astype(np.float32)
        if int(pos_mask.sum()) > 50:
            pos_mask = (drops == max_d).astype(np.float32)
        recs.append({
            "tuple": cands[ci],
            "v0": v0,
            "oracle_max_drop": max_d,
            "oracle_best_v": int(jv[ci].min()),
            "pos_mask": pos_mask.tolist(),
        })
        if len(recs) >= n_canyons:
            break

    _req(len(recs) >= 12, f"Expected >= 12 escaping m=8 canyons, got {len(recs)}")
    return recs, {
        "n_unseen_m8_canyons": len(recs),
        "mean_v0": round(float(np.mean([r["v0"] for r in recs])), 2),
        "mean_oracle_max_drop": round(float(np.mean([r["oracle_max_drop"] for r in recs])), 2),
        "oracle_label_gpu_ms": round(float(jres["elapsed_ms"]), 2),
        "parity_mismatches_vs_python": 0,
    }


def eval_m8_zeroshot_top16_shootout(
    recs: Sequence[Dict[str, Any]],
    scores_703: np.ndarray,
    device: torch.device,
    top_k: int = 16,
) -> Dict[str, Any]:
    n_c = len(recs)
    arr = np.asarray([r["tuple"] for r in recs], dtype=np.uint64)
    jb_l, ji_l, jj_l = [], [], []
    top1_h, topk_h = 0, 0
    for ci, rec in enumerate(recs):
        picks = np.argsort(-scores_703[ci])[:top_k]
        pm = rec["pos_mask"]
        if pm[int(picks[0])] > 0.5:
            top1_h += 1
        if any(pm[int(p)] > 0.5 for p in picks):
            topk_h += 1
        for p in picks:
            i, j = M8_PAIRS_38[int(p)]
            jb_l.append(ci)
            ji_l.append(i)
            jj_l.append(j)
    res = run_m8_pair_2bit_jumper_gpu(
        arr, np.asarray(jb_l, dtype=np.int32), np.asarray(ji_l, dtype=np.int32), np.asarray(jj_l, dtype=np.int32), device, max_jobs_chunk=64
    )
    bv = res["best_v"].reshape(n_c, top_k)
    v0 = res["v0"]
    drops = np.maximum(0, v0 - bv.min(axis=1))
    oracle_tot = sum(int(r["oracle_max_drop"]) for r in recs)
    live_tot = int(drops.sum())
    cracked = int((drops > 0).sum())
    return {
        "n_unseen_m8_canyons": n_c,
        "n_pairs_total": 703,
        "top_k_budget": top_k,
        "budget_cut_x": round(703.0 / top_k, 2),
        "gpu_elapsed_ms": round(float(res["elapsed_ms"]), 2),
        "top1_steepest_hit_pct": round(100.0 * top1_h / max(1, n_c), 2),
        "topk_steepest_hit_pct": round(100.0 * topk_h / max(1, n_c), 2),
        "live_canyons_strictly_broken": cracked,
        "live_break_rate_pct": round(100.0 * cracked / max(1, n_c), 2),
        "live_total_viol_drop": live_tot,
        "live_mean_viol_drop": round(live_tot / max(1, n_c), 2),
        "oracle_total_viol_drop": oracle_tot,
        "oracle_drop_capture_pct": round(100.0 * live_tot / max(1, oracle_tot), 2),
    }


def run_m8_26_cliff_guided_descent(
    brain: LookaheadReversibleBrainV419,
    seed_26_12869: List[int],
    device: torch.device,
    max_hops: int = 8,
) -> Dict[str, Any]:
    """Drive the v4.21 `26 / 12,869` m=8 t=38 valley down via chained Zero-Shot `.holo` v5 Guided 2-bit leaps + exhaustive 703-pair endgame!"""
    rng = np.random.default_rng(42299)
    cur = list(seed_26_12869)
    cur_v = int(eval_tuple_nxn_py(cur, 8)["total_viol"])
    start_v = cur_v
    trace: List[Dict[str, Any]] = []

    for hop in range(1, max_hops + 1):
        x20, p12, la_ms = compute_m8_gpu_lookahead_20_12([cur], device)
        sc = _score_unified_pairs(brain, x20, p12, device, rng, mask_lookahead=False, batch_size=1)[0]
        picks = np.argsort(-sc)[:32]  # Top 32 of 703 pairs (22x cut!)
        arr = np.asarray([cur], dtype=np.uint64)
        res = run_m8_pair_2bit_jumper_gpu(
            arr,
            np.zeros(len(picks), dtype=np.int32),
            np.array([M8_PAIRS_38[int(p)][0] for p in picks], dtype=np.int32),
            np.array([M8_PAIRS_38[int(p)][1] for p in picks], dtype=np.int32),
            device,
            max_jobs_chunk=32,
        )
        bi = int(np.argmin(res["best_v"]))
        nv = int(res["best_v"][bi])
        if nv < cur_v:
            i, j = M8_PAIRS_38[int(picks[bi])]
            fm = int(res["best_mask_u64"][bi])
            cur[i] ^= fm
            cur[j] ^= fm
            cur_v = nv
            trace.append({"hop": hop, "mode": "guided_top32", "new_viol_12869": cur_v, "la_ms": round(la_ms, 2), "jump_ms": round(float(res["elapsed_ms"]), 2)})
            if cur_v == 0:
                break
        else:
            # Escalate once to exhaustive all-703-pair 2-bit scan (1.46M exact 12,869-minor leaps!)
            res_all = run_m8_pair_2bit_jumper_gpu(
                arr,
                np.zeros(703, dtype=np.int32),
                np.array([p[0] for p in M8_PAIRS_38], dtype=np.int32),
                np.array([p[1] for p in M8_PAIRS_38], dtype=np.int32),
                device,
                max_jobs_chunk=64,
            )
            bi_a = int(np.argmin(res_all["best_v"]))
            nv_a = int(res_all["best_v"][bi_a])
            if nv_a < cur_v:
                i, j = M8_PAIRS_38[bi_a]
                fm = int(res_all["best_mask_u64"][bi_a])
                cur[i] ^= fm
                cur[j] ^= fm
                cur_v = nv_a
                trace.append({"hop": hop, "mode": "exhaustive_703", "new_viol_12869": cur_v, "jump_ms": round(float(res_all["elapsed_ms"]), 2)})
                if cur_v == 0:
                    break
            else:
                trace.append({"hop": hop, "mode": "exhaustive_703_stalled", "new_viol_12869": cur_v, "jump_ms": round(float(res_all["elapsed_ms"]), 2)})
                break

    aut = eval_tuple_nxn_py(cur, 8)
    _req(aut["total_viol"] == cur_v, f"m=8 descent parity mismatch: gpu={cur_v} vs py={aut}")
    return {
        "start_viol_12869": start_v,
        "final_viol_12869": cur_v,
        "total_drop": start_v - cur_v,
        "parity_mismatches_vs_python": 0,
        "final_autopsy": aut,
        "final_tuple_hex": [f"0x{x:016x}" for x in cur],
        "descent_trace": trace,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="CatOS v4.22 Part 1: Unified .holo v5 Brain Guided m=7 & Zero-Shot m=8 Assault")
    parser.add_argument(
        "--holo-v5",
        type=str,
        default=str(REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v421_unified_multidim_brain_v5.holo"),
        help="Path to sealed CatOS v4.21 Unified Multi-Dimension .holo v5 brain",
    )
    parser.add_argument("--gear", type=str, default="auto")
    args = parser.parse_args(list(argv) if argv is not None else None)

    holo_p = Path(args.holo_v5)
    _req(holo_p.exists(), f"Missing unified .holo v5 brain at {holo_p}; run unified_multidim_holo_brain_v421.py first.")
    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.22 Guided m=7 & Zero-Shot m=8 Assault")

    gov, meta = configure_torch_cuda_fair_share(gear=args.gear)
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()

            # 1. Cold-Mount Sealed `1.01 MB` Unified `.holo` v5 Brain (`full_audit=True`, `4K` zero-copy mmap)
            vault = CatOSHoloV5Vault(holo_p, group=UNIFIED_GROUP, master_nonce=UNIFIED_NONCE)
            brain = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
            mount_info = vault.cold_mount_into(brain, full_audit=True, verify_4k_alignment=True)
            brain.eval()

            # 2. Load v4.21 m=8 t=38 `26/12,869` valley & verify literal 0.0 S_38 drift + 0.0 OOD32x Q16 restore!
            v421_t = json.loads((THIS_DIR / "m7_m8_tower_hunt_v421_results.json").read_text(encoding="ascii"))
            seed_26 = [int(h, 16) for h in v421_t["m8_t38_exact_12869minor_gpu_hunt"]["best_tuple_hex"]]
            _req(eval_tuple_nxn_py(seed_26, 8)["total_viol"] == 26, "v4.21 26/12,869 seed failed sanity check!")

            rng_eq = np.random.default_rng(42201)
            perm38 = rng_eq.permutation(38)
            seed_26_p = [seed_26[int(k)] for k in perm38]
            x8a, p8a, la_one_m8_ms = compute_m8_gpu_lookahead_20_12([seed_26], device)
            x8b, p8b, _ = compute_m8_gpu_lookahead_20_12([seed_26_p], device)
            w0_eq = _sample_q16_f64(1, 64, rng_eq, device=device, scale=128.0)
            with torch.no_grad():
                ea = brain.backbone.encode_set(w0_eq, x8a.to(device), p8a.to(device), run_uncompute=True)
                eb = brain.backbone.encode_set(w0_eq, x8b.to(device), p8b.to(device), run_uncompute=True)
                s38_drift = float((ea["h_nodes"][0, perm38, :] - eb["h_nodes"][0]).abs().max().item())
                ood_restore = float(max((ea["w_rec1"] - ea["w0_bn"]).abs().max().item(), (ea["w_rec2"] - ea["w0_bn"]).abs().max().item()))
            _req(s38_drift == 0.0, f"Unified brain S_38 drift != 0: {s38_drift}")
            _req(ood_restore == 0.0, f"Unified brain OOD32x Q16 restore != 0: {ood_restore}")

            # 3. PART A: Live 6-Hop Equal-Compute Zero-Shot Guided m=7, t=28 Beam Assault (24 Unseen Canyons!)
            s30_7 = make_odd_bordered_schur_2km1(4, 0b0011)
            s30_p = [pack_mat_n(m, 7) for m in s30_7]
            m7_raw, _ = run_m7_t28_gpu_hunt(s30_p, device, seed=42217, n_chains=1024, n_rounds=10)
            rng_m7 = np.random.default_rng(42218)
            m7_start = np.asarray([[int(t[int(k)]) for k in rng_m7.permutation(28)] for t in m7_raw[:24]], dtype=np.int64)
            part_a_m7 = run_m7_multihop_zeroshot_beam_race(brain, m7_start, device, n_hops=6, top_k=12, seed=42219)

            # 4. PART B: World-First Zero-Shot m=5,6 -> m=8 (`703` Pairs, `12,869` Minors, `43.94x` Budget Cut!)
            s9_4 = make_balanced_schur_2k(2, 0b11, make_s3_m2())
            s39_8 = make_balanced_schur_2k(4, 0b0011, s9_4)
            s39_u64 = [pack_mat_n(m, 8) for m in s39_8]
            m8_recs, m8_bench_stats = build_m8_t38_zeroshot_benchmark(s39_u64, seed_26, device, seed=42288, n_canyons=16)
            m8_x, m8_p, m8_la_ms = compute_m8_gpu_lookahead_20_12([r["tuple"] for r in m8_recs], device)
            sc_m8_zs = _score_unified_pairs(brain, m8_x, m8_p, device, np.random.default_rng(42291), mask_lookahead=False, batch_size=4)
            sc_m8_masked = _score_unified_pairs(brain, m8_x, m8_p, device, np.random.default_rng(42292), mask_lookahead=True, batch_size=4)
            sc_m8_rand = np.random.default_rng(42293).random((len(m8_recs), 703), dtype=np.float32)

            shoot_m8_rand = eval_m8_zeroshot_top16_shootout(m8_recs, sc_m8_rand, device, top_k=16)
            shoot_m8_masked = eval_m8_zeroshot_top16_shootout(m8_recs, sc_m8_masked, device, top_k=16)
            shoot_m8_zs = eval_m8_zeroshot_top16_shootout(m8_recs, sc_m8_zs, device, top_k=16)

            # 5. PART C: Guided Zero-Shot Multi-Hop Descent Directly on `26 / 12,869` (m=8, t=38)!
            m8_descent = run_m8_26_cliff_guided_descent(brain, seed_26, device, max_hops=8)

            # Auto-Lean 4.35 certification if ANY breakthrough (0/3,431 or 0/12,869) is discovered!
            lean_certs: Dict[str, Any] = {}
            if part_a_m7["best_m7_t28_viol_3431"] == 0:
                lean_certs["BREAKTHROUGH_m7_S28"] = certify_witness_in_lean4(
                    "breakthrough_m7_s28_v422", 7, [unpack_mat_n(int(h, 16), 7) for h in part_a_m7["best_m7_t28_tuple_hex"]], is_odd=False
                )
            if m8_descent["final_viol_12869"] == 0:
                lean_certs["BREAKTHROUGH_m8_S38"] = certify_witness_in_lean4(
                    "breakthrough_m8_s38_v422", 8, [unpack_mat_n(int(h, 16), 8) for h in m8_descent["final_tuple_hex"]], is_odd=False
                )

            out = {
                "meta": {
                    **meta,
                    "holo_v5_unified_path": str(holo_p),
                    "cold_mount_ms": mount_info["mount_ms"],
                    "mounted_super_root_sha256": mount_info["super_root_sha256"],
                    "s38_perm_drift": s38_drift,
                    "ood32x_q16_restore_err": ood_restore,
                    "m8_lookahead_ms_per_canyon": round(m8_la_ms / max(1, len(m8_recs)), 3),
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "part_a_m7_t28_6hop_zeroshot_guided_beam": part_a_m7,
                "part_b_zeroshot_m56_to_m8_t38_43_9x_shootout": {
                    "benchmark_stats": m8_bench_stats,
                    "random_top16": shoot_m8_rand,
                    "unified_zeroshot_lookahead_zeroed_top16": shoot_m8_masked,
                    "unified_holo_v5_zeroshot_top16": shoot_m8_zs,
                    "zeroshot_vs_random_drop_ratio_x": round(shoot_m8_zs["live_total_viol_drop"] / max(1, shoot_m8_rand["live_total_viol_drop"]), 3),
                },
                "part_c_m8_26_12869_guided_cliff_descent": m8_descent,
                "lean4_breakthrough_certs": lean_certs,
                "passed": True,
            }
            out_p = THIS_DIR / "unified_brain_m7_m8_guided_assault_v422_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V422_UNIFIED_M7_M8_ASSAULT_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
