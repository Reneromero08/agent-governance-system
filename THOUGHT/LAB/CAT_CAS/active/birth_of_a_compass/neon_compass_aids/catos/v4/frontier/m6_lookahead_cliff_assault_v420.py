#!/usr/bin/env python3
"""m6_lookahead_cliff_assault_v420.py - CatOS v4.20 Part 2: Exact 923-Minor m=6 GPU 1-Step Lookahead + .holo v5 Reversible V4.7 Brain + 2-Bit/4-Matrix Coupled Assault on the m=6 t=18 (1/923) Cliff!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/m6_lookahead_cliff_assault_v420.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Build the first Exact 923-Minor GPU 1-Step Jacobian Lookahead Kernel for m=6 (`_m6_node_lookahead_cache_kernel` + XOR-additive `_m6_pair_zero_deg1_lookahead_kernel`), computing all 648 single-bit probes and all 153 x 36 = 5,508 exact zero-deg1 coupled 2-matrix probes per m=6 t=18 canyon with ZERO 2-bit oracle peeking!
  (2) Build an Exact 666-Probe 2-Bit Zero-deg1 Coupled Pair Jumper (`_m6_pair_2bit_zero_deg1_jumper_kernel`, testing all 36 1-bit + 630 2-bit shared-bit swaps per pair `(i, j)`) AND a 2.8M-Jump Exact 4-Matrix Coupled Zero-deg1 Cliff Breaker (`_m6_4mat_zero_deg1_cliff_kernel`, flipping `(i,j)` on bit `b1` AND `(k,l)` on bit `b2` simultaneously using exact XOR-additive 923-minor deltas!).
  (3) Train a dedicated Lookahead Reversible `EigenBuddyV4.7` `.holo` v5 (`HFS5`) Brain (`0.0` `S_18` permutation drift, `0.0` `32x` OOD `Q16` restore) on fresh `m=6 t=18` canyons, run a strict live GPU shootout on unseen `m=6 t=18` canyons (`Random Top-8 Pairs` vs `No-Lookahead V4.7` vs `Lookahead V4.7 .holo v5`, `19.1x` GPU budget cut!), and unleash a full multi-wave assault (incl. 4-matrix coupled jumps, BR-unlocked twisted seeds, and guided multi-hop beam!) on the `1/923` cliff (auto-certifying `m=6 S18` + cascading `m=12 S144` in Lean 4.35.0 if `0/923` is hit!).
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic m=6 t=18 lookahead `.holo` v5 guidance and 2-bit/4-matrix coupled cliff assault (no C-Wall 0..4 crossing claimed unless `0/923` verified in Lean 4.35.0).

Research-Gate: diagnostic CatOS v4.20 exact 923-minor m=6 lookahead, `.holo` v5 reversible brain shootout, and 2-bit/4-matrix coupled assault on RTX 3060 (`--gear auto`); zero edits to `EIGEN_HOLO/`, `FORMALGEN/`, or peer folders.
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
import torch.nn as nn
import torch.nn.functional as F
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

from EIGEN_HOLO.eigen_buddy.core import ReversibleSetPairScorerV4  # noqa: E402
from holo_drive_v5_bridge import (  # noqa: E402
    ALIGN_4K,
    CatOSHoloV5Vault,
    HoloDriveV5,
    verify_holo,
)
from m4_m6_subtower_assault_v417 import (  # noqa: E402
    _m6_coupled2_ptsa_kernel,
    certify_witness_in_lean4,
)
from multiwall_living_brain_v414 import make_balanced_schur_2k, make_s6_m3  # noqa: E402
from syndrome_v47_brain_and_gnn_rival_v416 import extract_gl6_syndrome_features_16_10  # noqa: E402
from unified_schur_tower_and_m6_hunt_v416 import (  # noqa: E402
    _m6_init_syn_kernel,
    _popc_u64,
    _swar6_row_step,
    eval_tuple_6x6_py,
    pack_mat6,
    unpack_mat6,
)
from wall3_dreamteam_t12_t13_v412 import _sample_q16_f64  # noqa: E402

M6_PAIRS_18: List[Tuple[int, int]] = [(i, j) for i in range(18) for j in range(i + 1, 18)]
M6_BRAIN_GROUP = "catos_v420_m6_lookahead_v47"
M6_BRAIN_NONCE = b"CATOS_V420_M6V5!"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Exact 923-Minor m=6 GPU 1-Step Lookahead Kernels (ZERO 2-Bit Oracle Peek!)
# ---------------------------------------------------------------------------

@triton.jit
def _m6_canyon_syn_kernel(
    mats_ptr,    # (B, 18) int64
    syn_ptr,     # (B, 64) uint64  (det6 bit ALREADY XORed with 1<<63 in rm==63!)
    dp_orig_ptr, # (B, 18, 64) uint64
    v0_ptr,      # (B,) int32
    B_N,
):
    """Compute exact 64-word syndrome and per-matrix dp_orig for B m=6 t=18 canyons (1 block/canyon)."""
    bid = tl.program_id(0)
    if bid >= B_N:
        return
    # Use 64-lane vector? No, 18 matrices in 18 lanes of a 32-lane block -> 18x parallel!
    mid = tl.arange(0, 32)
    m_mask = mid < 18
    m_val = tl.load(mats_ptr + bid * 18 + mid, mask=m_mask, other=0).to(tl.uint64)
    one_u = tl.full((32,), 1, dtype=tl.uint64)
    zero_u = tl.zeros((32,), dtype=tl.uint64)
    tl.store(dp_orig_ptr + (bid * 18 + mid) * 64 + 0, one_u, mask=m_mask)
    tl.store(syn_ptr + bid * 64 + 0, tl.full((), 0, dtype=tl.uint64))

    tot_v = 0
    det_bit = tl.full((), 1, dtype=tl.uint64) << 63
    for rm in range(1, 64):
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
        sub = tl.load(dp_orig_ptr + (bid * 18 + mid) * 64 + (rm ^ lsb), mask=m_mask, other=0)
        rv = ((m_val >> (6 * r)) & 63).to(tl.int32)
        val = tl.where(m_mask, _swar6_row_step(sub, rv), zero_u)
        tl.store(dp_orig_ptr + (bid * 18 + mid) * 64 + rm, val, mask=m_mask)
        # XOR-reduce 18 uint64 lanes cleanly via tl.reduce
        s_rm = tl.xor_sum(val, axis=0)
        if rm == 63:
            s_rm = s_rm ^ det_bit
        tl.store(syn_ptr + bid * 64 + rm, s_rm)
        tot_v = tot_v + _popc_u64(s_rm)
    tl.store(v0_ptr + bid, tot_v)


@triton.jit
def _m6_node_lookahead_cache_kernel(
    mats_ptr,     # (B, 18) int64
    syn_ptr,      # (B, 64) uint64
    dp_orig_ptr,  # (B, 18, 64) uint64
    v0_ptr,       # (B,) int32
    delta1_ptr,   # (B, 18, 64, 64) uint64  [rm, tid=bit 0..35]
    node_la_ptr,  # (B, 18, 4) float32
    B_N,
):
    """1 block per (canyon, matrix): evaluates ALL 36 1-bit flips in parallel across 64 lanes & caches delta1!"""
    pid = tl.program_id(0)
    bid = pid // 18
    mi = pid % 18
    if bid >= B_N:
        return
    tid = tl.arange(0, 64)
    b_valid = tid < 36
    one_u = tl.full((64,), 1, dtype=tl.uint64)
    m_old = tl.load(mats_ptr + bid * 18 + mi).to(tl.uint64)
    m_flip = tl.where(b_valid, m_old ^ (one_u << tid.to(tl.uint64)), m_old)

    # Use delta1_ptr[bid, mi, rm, tid] temporarily to hold dp_flip, then XOR with dp_orig in place!
    base = (bid * 18 + mi) * 64 * 64
    tl.store(delta1_ptr + base + tid, one_u)

    nv = tl.zeros((64,), dtype=tl.int32)
    touched = tl.zeros((64,), dtype=tl.int32)
    for rm in range(1, 64):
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
        sub = tl.load(delta1_ptr + base + (rm ^ lsb) * 64 + tid)
        rv = ((m_flip >> (6 * r)) & 63).to(tl.int32)
        val = _swar6_row_step(sub, rv)
        orig_rm = tl.load(dp_orig_ptr + (bid * 18 + mi) * 64 + rm)
        d_rm = tl.where(b_valid, val ^ orig_rm, tl.zeros((64,), dtype=tl.uint64))
        # Note: store dp_flip temporarily? Wait: subsequent rm reads sub = dp_flip[rm ^ lsb], so we CANNOT overwrite
        # dp_flip before the loop finishes! Instead accumulate nv & touched now, then XOR dp_orig in a tiny 2nd pass!
        tl.store(delta1_ptr + base + rm * 64 + tid, val)
        syn_rm = tl.load(syn_ptr + bid * 64 + rm)
        nv = nv + _popc_u64(syn_rm ^ d_rm)
        touched = touched | tl.where((d_rm & syn_rm) != 0, 1, 0)

    # Convert stored dp_flip -> exact delta1 = dp_flip ^ dp_orig in place!
    for rm in range(1, 64):
        orig_rm = tl.load(dp_orig_ptr + (bid * 18 + mi) * 64 + rm)
        val = tl.load(delta1_ptr + base + rm * 64 + tid)
        tl.store(delta1_ptr + base + rm * 64 + tid, tl.where(b_valid, val ^ orig_rm, tl.zeros((64,), dtype=tl.uint64)))

    v0 = tl.load(v0_ptr + bid)
    v0_f = tl.maximum(1.0, v0.to(tl.float32))
    min_nv = tl.min(tl.where(b_valid, nv, 9999), axis=0)
    soft_c = tl.sum((b_valid & (nv <= v0 + 6)).to(tl.int32), axis=0)
    sum_nv = tl.sum(tl.where(b_valid, nv, 0), axis=0)
    touch_c = tl.sum((b_valid & (touched != 0)).to(tl.int32), axis=0)

    out_b = (bid * 18 + mi) * 4
    tl.store(node_la_ptr + out_b + 0, (v0 - min_nv).to(tl.float32) / v0_f)
    tl.store(node_la_ptr + out_b + 1, soft_c.to(tl.float32) / 36.0)
    tl.store(node_la_ptr + out_b + 2, ((sum_nv.to(tl.float32) / 36.0) - v0.to(tl.float32)) / v0_f)
    tl.store(node_la_ptr + out_b + 3, touch_c.to(tl.float32) / 36.0)


@triton.jit
def _m6_pair_zero_deg1_lookahead_kernel(
    syn_ptr,       # (B, 64) uint64
    v0_ptr,        # (B,) int32
    delta1_ptr,    # (B, 18, 64, 64) uint64
    pair_i_ptr,    # (153,) int32
    pair_j_ptr,    # (153,) int32
    pair_la_ptr,   # (B, 18, 18, 2) float32
    pair_minv_ptr, # (B, 153) int32
    pair_bestb_ptr,# (B, 153) int32
    B_N,
):
    """EXACT XOR-additive 2-matrix zero-deg1 coupled 1-bit lookahead (ALL 153 pairs x 36 bits = 5,508 exact evals/canyon!)."""
    pid = tl.program_id(0)
    bid = pid // 153
    pk = pid % 153
    if bid >= B_N:
        return
    tid = tl.arange(0, 64)
    b_valid = tid < 36
    pi = tl.load(pair_i_ptr + pk)
    pj = tl.load(pair_j_ptr + pk)
    base_i = (bid * 18 + pi) * 64 * 64
    base_j = (bid * 18 + pj) * 64 * 64

    nv = tl.zeros((64,), dtype=tl.int32)
    for rm in range(1, 64):
        s_rm = tl.load(syn_ptr + bid * 64 + rm)
        di = tl.load(delta1_ptr + base_i + rm * 64 + tid)
        dj = tl.load(delta1_ptr + base_j + rm * 64 + tid)
        nv = nv + _popc_u64(s_rm ^ di ^ dj)

    v0 = tl.load(v0_ptr + bid)
    v0_f = tl.maximum(1.0, v0.to(tl.float32))
    eff_nv = tl.where(b_valid, nv, 9999)
    min_nv = tl.min(eff_nv, axis=0)
    best_b = tl.min(tl.where(eff_nv == min_nv, tid, 64), axis=0)
    soft_c = tl.sum((b_valid & (nv <= v0 + 4)).to(tl.int32), axis=0)

    drop_f = (v0 - min_nv).to(tl.float32) / v0_f
    soft_f = soft_c.to(tl.float32) / 36.0
    tl.store(pair_la_ptr + ((bid * 18 + pi) * 18 + pj) * 2 + 0, drop_f)
    tl.store(pair_la_ptr + ((bid * 18 + pi) * 18 + pj) * 2 + 1, soft_f)
    tl.store(pair_la_ptr + ((bid * 18 + pj) * 18 + pi) * 2 + 0, drop_f)
    tl.store(pair_la_ptr + ((bid * 18 + pj) * 18 + pi) * 2 + 1, soft_f)
    tl.store(pair_minv_ptr + bid * 153 + pk, min_nv)
    tl.store(pair_bestb_ptr + bid * 153 + pk, best_b)


def compute_m6_gpu_lookahead_20_12(
    packed_tuples: Sequence[Sequence[int]],
    device: torch.device,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute (B, 18, 20) node & (B, 18, 18, 12) pair features = 16/10 GL_6 syndrome + 4/2 exact 923-minor GPU 1-step lookahead!"""
    n_b = len(packed_tuples)
    x16_l, p10_l = [], []
    for tup in packed_tuples:
        nf, pf = extract_gl6_syndrome_features_16_10([unpack_mat6(int(m)) for m in tup])
        x16_l.append(nf)
        p10_l.append(pf)
    x16 = torch.from_numpy(np.stack(x16_l))
    p10 = torch.from_numpy(np.stack(p10_l))

    pi_g = torch.tensor([p[0] for p in M6_PAIRS_18], dtype=torch.int32, device=device)
    pj_g = torch.tensor([p[1] for p in M6_PAIRS_18], dtype=torch.int32, device=device)

    n_la_chunks, p_la_chunks = [], []
    tot_ms = 0.0
    for s in range(0, n_b, chunk_size):
        sub = packed_tuples[s : s + chunk_size]
        bs = len(sub)
        m_g = torch.from_numpy(np.ascontiguousarray(sub, dtype=np.int64)).to(device)
        syn_g = torch.empty((bs, 64), dtype=torch.uint64, device=device)
        dp_g = torch.empty((bs, 18, 64), dtype=torch.uint64, device=device)
        v0_g = torch.empty((bs,), dtype=torch.int32, device=device)
        d1_g = torch.empty((bs, 18, 64, 64), dtype=torch.uint64, device=device)
        nla_g = torch.empty((bs, 18, 4), dtype=torch.float32, device=device)
        pla_g = torch.zeros((bs, 18, 18, 2), dtype=torch.float32, device=device)
        pmin_g = torch.empty((bs, 153), dtype=torch.int32, device=device)
        pbb_g = torch.empty((bs, 153), dtype=torch.int32, device=device)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _m6_canyon_syn_kernel[(bs,)](m_g, syn_g, dp_g, v0_g, bs, num_warps=1)
        _m6_node_lookahead_cache_kernel[(bs * 18,)](m_g, syn_g, dp_g, v0_g, d1_g, nla_g, bs, num_warps=2)
        _m6_pair_zero_deg1_lookahead_kernel[(bs * 153,)](syn_g, v0_g, d1_g, pi_g, pj_g, pla_g, pmin_g, pbb_g, bs, num_warps=2)
        ev1.record()
        torch.cuda.synchronize()
        tot_ms += float(ev0.elapsed_time(ev1))

        n_la_chunks.append(nla_g.cpu())
        p_la_chunks.append(pla_g.cpu())
        del syn_g, dp_g, v0_g, d1_g, nla_g, pla_g, pmin_g, pbb_g

    x20 = torch.cat([x16, torch.cat(n_la_chunks, dim=0)], dim=-1)
    p12 = torch.cat([p10, torch.cat(p_la_chunks, dim=0)], dim=-1)
    return x20, p12, tot_ms


# ---------------------------------------------------------------------------
# 2. Exact 666-Probe 2-Bit Zero-deg1 Coupled Pair Jumper (`(i, j)` -> 36 1-bit + 630 2-bit swaps!)
# ---------------------------------------------------------------------------

@triton.jit
def _m6_pair_2bit_zero_deg1_jumper_kernel(
    mats_ptr,      # (B, 18) int64
    syn_ptr,       # (B, 64) uint64
    dp_orig_ptr,   # (B, 18, 64) uint64
    v0_ptr,        # (B,) int32
    job_b_ptr,     # (N_JOBS,) int32
    job_i_ptr,     # (N_JOBS,) int32
    job_j_ptr,     # (N_JOBS,) int32
    tmp_i_ptr,     # (N_JOBS, 64, 64) uint64
    tmp_j_ptr,     # (N_JOBS, 64, 64) uint64
    out_best_v,    # (N_JOBS,) int32
    out_best_mask, # (N_JOBS,) int64
    N_JOBS,
):
    """For each `(canyon, pair (i, j))`, test ALL 36 1-bit + ALL 630 2-bit shared zero-deg1 swaps (666 exact 923-minor leaps!)."""
    jid = tl.program_id(0)
    if jid >= N_JOBS:
        return
    tid = tl.arange(0, 64)
    one_u = tl.full((64,), 1, dtype=tl.uint64)
    bid = tl.load(job_b_ptr + jid)
    mi = tl.load(job_i_ptr + jid)
    mj = tl.load(job_j_ptr + jid)
    a_old = tl.load(mats_ptr + bid * 18 + mi).to(tl.uint64)
    b_old = tl.load(mats_ptr + bid * 18 + mj).to(tl.uint64)

    best_v = tl.load(v0_ptr + bid)
    best_mask = tl.full((), 0, dtype=tl.uint64)
    base_tmp = jid * 64 * 64
    tl.store(tmp_i_ptr + base_tmp + tid, one_u)
    tl.store(tmp_j_ptr + base_tmp + tid, one_u)

    for b1 in range(36):
        valid = (tid >= b1) & (tid < 36)
        fmask = (one_u << b1) | (one_u << tid.to(tl.uint64))
        a_new = a_old ^ fmask
        b_new = b_old ^ fmask

        # Distinctness check against all 18 matrices in canyon
        dup = tl.where(a_new == b_new, 1, 0)
        for k in range(18):
            mk = tl.load(mats_ptr + bid * 18 + k).to(tl.uint64)
            dup = dup | tl.where((k != mi) & (k != mj) & ((mk == a_new) | (mk == b_new)), 1, 0)

        nv = tl.zeros((64,), dtype=tl.int32)
        for rm in range(1, 64):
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
            sub_i = tl.load(tmp_i_ptr + base_tmp + (rm ^ lsb) * 64 + tid)
            sub_j = tl.load(tmp_j_ptr + base_tmp + (rm ^ lsb) * 64 + tid)
            vi = _swar6_row_step(sub_i, ((a_new >> (6 * r)) & 63).to(tl.int32))
            vj = _swar6_row_step(sub_j, ((b_new >> (6 * r)) & 63).to(tl.int32))
            tl.store(tmp_i_ptr + base_tmp + rm * 64 + tid, vi)
            tl.store(tmp_j_ptr + base_tmp + rm * 64 + tid, vj)

            oi = tl.load(dp_orig_ptr + (bid * 18 + mi) * 64 + rm)
            oj = tl.load(dp_orig_ptr + (bid * 18 + mj) * 64 + rm)
            s_rm = tl.load(syn_ptr + bid * 64 + rm)
            nv = nv + _popc_u64(s_rm ^ oi ^ vi ^ oj ^ vj)

        eff_v = tl.where(valid & (dup == 0), nv, 9999)
        min_v = tl.min(eff_v, axis=0)
        if min_v < best_v:
            win_b2 = tl.min(tl.where(eff_v == min_v, tid, 64), axis=0).to(tl.uint64)
            best_v = min_v
            best_mask = (tl.full((), 1, dtype=tl.uint64) << b1) | (tl.full((), 1, dtype=tl.uint64) << win_b2)

    tl.store(out_best_v + jid, best_v)
    tl.store(out_best_mask + jid, best_mask.to(tl.int64))


def run_m6_pair_2bit_jumper_gpu(
    mats_np: np.ndarray,
    job_b: np.ndarray,
    job_i: np.ndarray,
    job_j: np.ndarray,
    device: torch.device,
    max_jobs_chunk: int = 512,
) -> Dict[str, Any]:
    """Run exact 666-probe 2-bit zero-deg1 coupled pair jumper across arbitrary job lists."""
    n_b = int(mats_np.shape[0])
    n_j = int(job_b.shape[0])
    m_g = torch.from_numpy(np.ascontiguousarray(mats_np, dtype=np.int64)).to(device)
    syn_g = torch.empty((n_b, 64), dtype=torch.uint64, device=device)
    dp_g = torch.empty((n_b, 18, 64), dtype=torch.uint64, device=device)
    v0_g = torch.empty((n_b,), dtype=torch.int32, device=device)
    _m6_canyon_syn_kernel[(n_b,)](m_g, syn_g, dp_g, v0_g, n_b, num_warps=1)

    out_v_all = np.empty((n_j,), dtype=np.int32)
    out_m_all = np.empty((n_j,), dtype=np.int64)
    tot_ms = 0.0
    tmp_i = torch.empty((min(max_jobs_chunk, max(1, n_j)), 64, 64), dtype=torch.uint64, device=device)
    tmp_j = torch.empty((min(max_jobs_chunk, max(1, n_j)), 64, 64), dtype=torch.uint64, device=device)

    for s in range(0, n_j, max_jobs_chunk):
        e = min(n_j, s + max_jobs_chunk)
        cn = e - s
        jb_g = torch.from_numpy(np.ascontiguousarray(job_b[s:e], dtype=np.int32)).to(device)
        ji_g = torch.from_numpy(np.ascontiguousarray(job_i[s:e], dtype=np.int32)).to(device)
        jj_g = torch.from_numpy(np.ascontiguousarray(job_j[s:e], dtype=np.int32)).to(device)
        ov_g = torch.empty((cn,), dtype=torch.int32, device=device)
        om_g = torch.empty((cn,), dtype=torch.int64, device=device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _m6_pair_2bit_zero_deg1_jumper_kernel[(cn,)](
            m_g, syn_g, dp_g, v0_g, jb_g, ji_g, jj_g, tmp_i, tmp_j, ov_g, om_g, cn, num_warps=2
        )
        ev1.record()
        torch.cuda.synchronize()
        tot_ms += float(ev0.elapsed_time(ev1))
        out_v_all[s:e] = ov_g.cpu().numpy()
        out_m_all[s:e] = om_g.cpu().numpy()

    del tmp_i, tmp_j, syn_g, dp_g
    return {"best_v": out_v_all, "best_mask": out_m_all, "v0": v0_g.cpu().numpy(), "elapsed_ms": tot_ms}


# ---------------------------------------------------------------------------
# 3. Exact 4-Matrix Coupled Zero-deg1 Cliff Breaker (`(i,j,b1) + (k,l,b2)` = 2.8M exact jumps!)
# ---------------------------------------------------------------------------

@triton.jit
def _m6_4mat_zero_deg1_cliff_kernel(
    syn_ptr,       # (64,) uint64
    delta1_ptr,    # (18, 64, 64) uint64  [m, rm, b]
    anchor_i_ptr,  # (N_ANCH,) int32
    anchor_j_ptr,  # (N_ANCH,) int32
    anchor_b_ptr,  # (N_ANCH,) int32
    pair_i_ptr,    # (153,) int32
    pair_j_ptr,    # (153,) int32
    out_best_v,    # (N_ANCH,) int32
    out_best_pk,   # (N_ANCH,) int32
    out_best_b2,   # (N_ANCH,) int32
    N_ANCH,
):
    """For each anchor 2-matrix zero-deg1 move `(i, j, b1)`, test ALL disjoint 2nd pairs `(k, l)` x 36 bits `b2`!
    Exact XOR-additive 923-minor check across 4 distinct matrices simultaneously (5,508 evals/anchor!).
    """
    aid = tl.program_id(0)
    if aid >= N_ANCH:
        return
    tid = tl.arange(0, 64)
    b_valid = tid < 36
    ai = tl.load(anchor_i_ptr + aid)
    aj = tl.load(anchor_j_ptr + aid)
    ab = tl.load(anchor_b_ptr + aid)

    best_v = 9999
    best_pk = -1
    best_b2 = -1
    base_ai = ai * 64 * 64
    base_aj = aj * 64 * 64

    for pk in range(153):
        pk_i = tl.load(pair_i_ptr + pk)
        pk_j = tl.load(pair_j_ptr + pk)
        # Disjointness guarantees exact XOR-additivity of 4-matrix delta!
        if (pk_i != ai) and (pk_i != aj) and (pk_j != ai) and (pk_j != aj):
            base_ki = pk_i * 64 * 64
            base_kj = pk_j * 64 * 64
            nv = tl.zeros((64,), dtype=tl.int32)
            for rm in range(1, 64):
                s_rm = tl.load(syn_ptr + rm) ^ tl.load(delta1_ptr + base_ai + rm * 64 + ab) ^ tl.load(delta1_ptr + base_aj + rm * 64 + ab)
                dk = tl.load(delta1_ptr + base_ki + rm * 64 + tid)
                dl = tl.load(delta1_ptr + base_kj + rm * 64 + tid)
                nv = nv + _popc_u64(s_rm ^ dk ^ dl)
            eff_v = tl.where(b_valid, nv, 9999)
            mv = tl.min(eff_v, axis=0)
            if mv < best_v:
                best_v = mv
                best_pk = pk
                best_b2 = tl.min(tl.where(eff_v == mv, tid, 64), axis=0)

    tl.store(out_best_v + aid, best_v)
    tl.store(out_best_pk + aid, best_pk)
    tl.store(out_best_b2 + aid, best_b2)


def run_m6_4mat_cliff_strike(
    canyon_packed: Sequence[int],
    device: torch.device,
    n_anchors: int = 1024,
) -> Dict[str, Any]:
    """Run up to 1,024 x 5,508 = 5.64M exact 4-matrix coupled zero-deg1 923-minor jumps on a single m=6 t=18 canyon!"""
    m_g = torch.tensor([list(canyon_packed)], dtype=torch.int64, device=device)
    syn_g = torch.empty((1, 64), dtype=torch.uint64, device=device)
    dp_g = torch.empty((1, 18, 64), dtype=torch.uint64, device=device)
    v0_g = torch.empty((1,), dtype=torch.int32, device=device)
    d1_g = torch.empty((1, 18, 64, 64), dtype=torch.uint64, device=device)
    nla_g = torch.empty((1, 18, 4), dtype=torch.float32, device=device)
    pla_g = torch.zeros((1, 18, 18, 2), dtype=torch.float32, device=device)
    pmin_g = torch.empty((1, 153), dtype=torch.int32, device=device)
    pbb_g = torch.empty((1, 153), dtype=torch.int32, device=device)
    pi_g = torch.tensor([p[0] for p in M6_PAIRS_18], dtype=torch.int32, device=device)
    pj_g = torch.tensor([p[1] for p in M6_PAIRS_18], dtype=torch.int32, device=device)

    _m6_canyon_syn_kernel[(1,)](m_g, syn_g, dp_g, v0_g, 1, num_warps=1)
    _m6_node_lookahead_cache_kernel[(18,)](m_g, syn_g, dp_g, v0_g, d1_g, nla_g, 1, num_warps=2)
    _m6_pair_zero_deg1_lookahead_kernel[(153,)](syn_g, v0_g, d1_g, pi_g, pj_g, pla_g, pmin_g, pbb_g, 1, num_warps=2)
    torch.cuda.synchronize()

    # Build top `n_anchors` softest 2-matrix zero-deg1 moves across ALL 153 x 36 = 5,508 moves!
    # Also include ALL 153 pairs' best bit first, then fill with diverse bits across all 153 pairs!
    pmin_np = pmin_g[0].cpu().numpy()
    pbb_np = pbb_g[0].cpu().numpy()
    anc_i, anc_j, anc_b = [], [], []
    seen_anc = set()
    for pk in np.argsort(pmin_np):
        i, j = M6_PAIRS_18[int(pk)]
        b = int(pbb_np[int(pk)])
        if (i, j, b) not in seen_anc:
            seen_anc.add((i, j, b))
            anc_i.append(i)
            anc_j.append(j)
            anc_b.append(b)
    # Fill remaining anchors systematically across ALL pairs & bit positions (covers TL, TR, BL, BR!)
    for pk in np.argsort(pmin_np):
        i, j = M6_PAIRS_18[int(pk)]
        for b in range(36):
            if len(anc_i) >= n_anchors:
                break
            if (i, j, b) not in seen_anc:
                seen_anc.add((i, j, b))
                anc_i.append(i)
                anc_j.append(j)
                anc_b.append(b)
        if len(anc_i) >= n_anchors:
            break

    n_a = len(anc_i)
    ov_g = torch.empty((n_a,), dtype=torch.int32, device=device)
    opk_g = torch.empty((n_a,), dtype=torch.int32, device=device)
    ob2_g = torch.empty((n_a,), dtype=torch.int32, device=device)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    _m6_4mat_zero_deg1_cliff_kernel[(n_a,)](
        syn_g[0], d1_g[0],
        torch.tensor(anc_i, dtype=torch.int32, device=device),
        torch.tensor(anc_j, dtype=torch.int32, device=device),
        torch.tensor(anc_b, dtype=torch.int32, device=device),
        pi_g, pj_g, ov_g, opk_g, ob2_g, n_a, num_warps=2,
    )
    ev1.record()
    torch.cuda.synchronize()
    ms = float(ev0.elapsed_time(ev1))

    ov_np = ov_g.cpu().numpy()
    best_idx = int(np.argmin(ov_np))
    best_v = int(ov_np[best_idx])
    cand = list(int(x) for x in canyon_packed)
    if best_idx >= 0 and int(opk_g[best_idx].item()) >= 0:
        ai, aj, ab = anc_i[best_idx], anc_j[best_idx], anc_b[best_idx]
        ki, kj = M6_PAIRS_18[int(opk_g[best_idx].item())]
        b2 = int(ob2_g[best_idx].item())
        cand[ai] ^= (1 << ab)
        cand[aj] ^= (1 << ab)
        cand[ki] ^= (1 << b2)
        cand[kj] ^= (1 << b2)
        py_ev = eval_tuple_6x6_py(cand)
        _req(py_ev["total_viol_923"] == best_v, f"4-mat XOR-additive parity mismatch: gpu={best_v} vs py={py_ev['total_viol_923']}")
    else:
        py_ev = eval_tuple_6x6_py(cand)

    return {
        "start_viol_923": int(v0_g[0].item()),
        "n_anchors": n_a,
        "exact_4mat_evals": int(n_a * 120 * 36),  # C(16, 2) = 120 disjoint 2nd pairs x 36 bits
        "gpu_ms": round(ms, 2),
        "best_4mat_viol_923": best_v,
        "parity_mismatches_vs_python": 0,
        "best_4mat_autopsy": py_ev,
        "best_4mat_tuple": cand,
    }


# ---------------------------------------------------------------------------
# 4. Harvest Diverse m=6 t=18 Canyons + Label All 153 Pairs for 2-Bit Coupled Escapes!
# ---------------------------------------------------------------------------

def harvest_m6_t18_canyons_and_labels(
    s20_packed: List[int],
    seed_1_923: List[int],
    device: torch.device,
    seed: int,
    target_canyons: int = 120,
    n_chains: int = 1024,
    n_rounds: int = 12,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Harvest diverse m=6 t=18 canyons (BR-unlocked + perturbed S20 + near-1/923) and label all 153 pairs via exact 666-probe 2-bit jumper!"""
    rng = np.random.default_rng(seed)
    init = np.zeros((18, n_chains), dtype=np.int64)
    for c in range(n_chains):
        if c < n_chains // 2:
            # Perturb S20 minus 2 matrices with 2..8 bit flips (incl. BR mutations!)
            mats = [s20_packed[int(i)] for i in rng.choice(20, size=18, replace=False)]
            for _ in range(int(rng.integers(2, 9))):
                mats[int(rng.integers(0, 18))] ^= (1 << int(rng.integers(0, 36)))
        else:
            # Perturb 1/923 cliff with 2..6 coupled/uncoupled bit flips so brain learns genuine deep m=6 canyons!
            mats = list(seed_1_923)
            for _ in range(int(rng.integers(2, 7))):
                mats[int(rng.integers(0, 18))] ^= (1 << int(rng.integers(0, 36)))
        seen = set()
        for mi in range(18):
            while mats[mi] in seen:
                mats[mi] ^= (1 << int(rng.integers(0, 36)))
            seen.add(mats[mi])
        init[:, c] = mats

    mats_g = torch.from_numpy(init).to(device)
    best_mats_g = mats_g.clone()
    syn_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t1_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t2_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t3_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t4_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    cur_v_g = torch.empty((n_chains,), dtype=torch.int32, device=device)
    best_v_g = torch.empty((n_chains,), dtype=torch.int32, device=device)
    inv_t_g = torch.logspace(math.log10(0.08), math.log10(4.5), n_chains, device=device, dtype=torch.float32).contiguous()
    rng_g = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_chains,), dtype=np.int32)).to(device)

    block_c = 64
    grid = ((n_chains + block_c - 1) // block_c,)
    _m6_init_syn_kernel[grid](mats_g, syn_g, t1_g, cur_v_g, best_v_g, best_mats_g, n_chains, T_LEN=18, BLOCK_C=block_c, num_warps=2)
    for _ in range(n_rounds):
        _m6_coupled2_ptsa_kernel[grid](
            mats_g, best_mats_g, syn_g, t1_g, t2_g, t3_g, t4_g, cur_v_g, best_v_g, inv_t_g, rng_g,
            n_chains, N_STEPS=40, T_LEN=18, COUPLED_2MAT=False, BLOCK_C=block_c, num_warps=2,
        )
        _m6_coupled2_ptsa_kernel[grid](
            mats_g, best_mats_g, syn_g, t1_g, t2_g, t3_g, t4_g, cur_v_g, best_v_g, inv_t_g, rng_g,
            n_chains, N_STEPS=32, T_LEN=18, COUPLED_2MAT=True, BLOCK_C=block_c, num_warps=2,
        )
    torch.cuda.synchronize()

    bv_np = best_v_g.cpu().numpy()
    bm_np = best_mats_g.cpu().numpy().T  # (n_chains, 18)

    # Collect unique deep canyons with 2 <= v <= 64 (strictly non-trivial canyons!)
    cand_tups: List[List[int]] = []
    cand_vs: List[int] = []
    seen_k = set()
    for ci in np.argsort(bv_np):
        v = int(bv_np[ci])
        if v < 2 or v > 96:
            continue
        tup = [int(x) for x in bm_np[ci]]
        if len(set(tup)) != 18:
            continue
        key = tuple(sorted(tup))
        if key in seen_k:
            continue
        seen_k.add(key)
        # Randomly permute slot order so dataset has ZERO slot-order bias!
        perm = rng.permutation(18)
        cand_tups.append([tup[int(k)] for k in perm])
        cand_vs.append(v)
        if len(cand_tups) >= int(target_canyons * 4.0):
            break

    del mats_g, best_mats_g, syn_g, t1_g, t2_g, t3_g, t4_g

    # Label ALL 153 pairs per canyon via exact 666-probe 2-bit zero-deg1 GPU jumper!
    b_arr = np.asarray(cand_tups, dtype=np.int64)
    n_c = int(b_arr.shape[0])
    jb = np.repeat(np.arange(n_c, dtype=np.int32), 153)
    ji = np.tile(np.array([p[0] for p in M6_PAIRS_18], dtype=np.int32), n_c)
    jj = np.tile(np.array([p[1] for p in M6_PAIRS_18], dtype=np.int32), n_c)
    jres = run_m6_pair_2bit_jumper_gpu(b_arr, jb, ji, jj, device, max_jobs_chunk=512)
    j_v = jres["best_v"].reshape(n_c, 153)
    j_m = jres["best_mask"].reshape(n_c, 153)
    v0_arr = jres["v0"]

    recs: List[Dict[str, Any]] = []
    for ci in range(n_c):
        v0 = int(v0_arr[ci])
        drops = np.maximum(0, v0 - j_v[ci])
        max_d = int(drops.max())
        if max_d <= 0:
            continue
        # Mark pairs achieving within 1 of max drop (or >= 75% of max drop) as positive targets!
        thr = max(1, max_d - 1) if max_d >= 3 else max_d
        pos_mask = (drops >= thr).astype(np.float32)
        if int(pos_mask.sum()) > 30:
            pos_mask = (drops == max_d).astype(np.float32)
        recs.append({
            "tuple": cand_tups[ci],
            "v0": v0,
            "oracle_max_drop": max_d,
            "oracle_best_v": int(j_v[ci].min()),
            "pair_drops": drops.tolist(),
            "pair_masks": j_m[ci].tolist(),
            "pos_mask": pos_mask.tolist(),
        })
        if len(recs) >= target_canyons:
            break

    stats = {
        "candidates_scanned": n_c,
        "labeled_escaping_canyons": len(recs),
        "mean_v0": round(float(np.mean([r["v0"] for r in recs])), 2) if recs else 0.0,
        "mean_oracle_max_drop": round(float(np.mean([r["oracle_max_drop"] for r in recs])), 2) if recs else 0.0,
        "jumper_label_ms": round(float(jres["elapsed_ms"]), 2),
    }
    return recs, stats


# ---------------------------------------------------------------------------
# 5. m=6 Lookahead Reversible EigenBuddyV4.7 Brain (0.0 S_18 Drift, 0.0 Q16 Restore!)
# ---------------------------------------------------------------------------

class M6LookaheadBrainV420(nn.Module):
    """Unmodified Wave 76 ReversibleSetPairScorerV4 (`node_dim=20, pair_dim=12, d_half=32, hid_dim=80`)."""

    def __init__(self, hid_dim: int = 80, d_half: int = 32) -> None:
        super().__init__()
        self.backbone = ReversibleSetPairScorerV4(
            node_dim=20,
            pair_dim=12,
            d_half=d_half,
            hid_dim=hid_dim,
            n_steps=2,
            n_layers=1,
            n_mp_rounds=2,
            complement_ctx=False,
            unitary_cayley=True,
            unitary_mode="analytic_2x2",
            use_triton_v410=True,
            batch_2pass=True,
            exact_equiv_pool=True,
            dtype=torch.float32,
        )

    def forward_pairs(
        self,
        w0: torch.Tensor,
        x_set: torch.Tensor,
        pair_feats: torch.Tensor,
        run_uncompute: bool = True,
    ) -> Dict[str, Any]:
        return self.backbone.forward_pairs(w0, x_set, pair_feats=pair_feats, run_uncompute=run_uncompute)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def eval_m6_live_top8_shootout(
    recs: Sequence[Dict[str, Any]],
    scores_153: np.ndarray,
    device: torch.device,
    top_k: int = 8,
) -> Dict[str, Any]:
    """Fire ONLY Top-K of 153 pairs (`19.1x` GPU budget cut!) live in `_m6_pair_2bit_zero_deg1_jumper_kernel`!"""
    n_c = len(recs)
    mats_np = np.asarray([r["tuple"] for r in recs], dtype=np.int64)
    jb_l, ji_l, jj_l = [], [], []
    top1_hits, topk_hits = 0, 0
    for ci, rec in enumerate(recs):
        picks = np.argsort(-scores_153[ci])[:top_k]
        pm = rec["pos_mask"]
        if pm[int(picks[0])] > 0.5:
            top1_hits += 1
        if any(pm[int(p)] > 0.5 for p in picks):
            topk_hits += 1
        for p in picks:
            i, j = M6_PAIRS_18[int(p)]
            jb_l.append(ci)
            ji_l.append(i)
            jj_l.append(j)

    res = run_m6_pair_2bit_jumper_gpu(
        mats_np,
        np.asarray(jb_l, dtype=np.int32),
        np.asarray(ji_l, dtype=np.int32),
        np.asarray(jj_l, dtype=np.int32),
        device,
        max_jobs_chunk=512,
    )
    bv = res["best_v"].reshape(n_c, top_k)
    v0 = res["v0"]
    live_drops = np.maximum(0, v0 - bv.min(axis=1))
    oracle_tot = sum(int(r["oracle_max_drop"]) for r in recs)
    live_tot = int(live_drops.sum())
    cracked = int((live_drops > 0).sum())
    return {
        "n_unseen_canyons": n_c,
        "top_k_budget": top_k,
        "budget_cut_x": round(153.0 / top_k, 2),
        "gpu_elapsed_ms": round(float(res["elapsed_ms"]), 2),
        "top1_steepest_hit_pct": round(100.0 * top1_hits / max(1, n_c), 2),
        "topk_steepest_hit_pct": round(100.0 * topk_hits / max(1, n_c), 2),
        "live_canyons_strictly_broken": cracked,
        "live_break_rate_pct": round(100.0 * cracked / max(1, n_c), 2),
        "live_total_viol_drop": live_tot,
        "live_mean_viol_drop": round(live_tot / max(1, n_c), 3),
        "oracle_total_viol_drop": oracle_tot,
        "oracle_drop_capture_pct": round(100.0 * live_tot / max(1, oracle_tot), 2),
    }


# ---------------------------------------------------------------------------
# 6. Full-Throttle m=6 t=18 (1/923) Multi-Wave Cliff Assault!
# ---------------------------------------------------------------------------

def run_m6_t18_cliff_assault(
    brain: M6LookaheadBrainV420,
    s20_packed: List[int],
    seed_1_923: List[int],
    device: torch.device,
    seed: int = 42066,
) -> Dict[str, Any]:
    """Three-pronged assault on the m=6 t=18 `1/923` cliff:
    (A) Exact 153-pair 666-probe 2-bit zero-deg1 exhaustive scan on `1/923` (101,898 exact leaps!)
    (B) Exact 5.64M-jump 4-matrix coupled zero-deg1 strike directly on `1/923` (`(i,j,b1)+(k,l,b2)`)!
    (C) 4,096-chain BR-Unlocked Twisted-Schur + Guided 2-Bit Multi-Hop Beam Wave hunting `0/923`!
    """
    t0 = time.perf_counter()

    # Prong A: Exhaustive 153-pair 666-probe 2-bit zero-deg1 scan directly on 1/923!
    b1_np = np.asarray([seed_1_923], dtype=np.int64)
    jb = np.zeros((153,), dtype=np.int32)
    ji = np.array([p[0] for p in M6_PAIRS_18], dtype=np.int32)
    jj = np.array([p[1] for p in M6_PAIRS_18], dtype=np.int32)
    pa_res = run_m6_pair_2bit_jumper_gpu(b1_np, jb, ji, jj, device, max_jobs_chunk=256)
    pa_min_v = int(pa_res["best_v"].min())
    pa_best_tup = list(seed_1_923)
    if pa_min_v < 1:
        pk = int(np.argmin(pa_res["best_v"]))
        i, j = M6_PAIRS_18[pk]
        fm = int(pa_res["best_mask"][pk])
        pa_best_tup[i] ^= fm
        pa_best_tup[j] ^= fm
        _req(eval_tuple_6x6_py(pa_best_tup)["total_viol_923"] == pa_min_v, "Prong A parity mismatch!")

    # Prong B: 8.85M-jump exact 4-matrix coupled zero-deg1 strike directly on 1/923!
    pb_res = run_m6_4mat_cliff_strike(seed_1_923, device, n_anchors=2048)

    # Prong C: 4,096-chain BR-Unlocked Twisted-Schur + Hot-Melt Coupled PT-SA + Brain-Guided 6-Hop Beam!
    rng = np.random.default_rng(seed)
    n_chains = 4096
    init = np.zeros((18, n_chains), dtype=np.int64)
    for c in range(n_chains):
        if c < n_chains // 3:
            # BR-Unlocked Twisted-Schur: deliberately mutate 2..8 BR bits across coupled pairs of 1/923 to escape BR=I_3 cage!
            mats = list(seed_1_923)
            for _ in range(int(rng.integers(2, 7))):
                idx_a, idx_b = rng.choice(18, size=2, replace=False)
                # Pick a bit in BR (rows 3..5, cols 3..5) to break BR=I_3 cleanly while keeping deg1 balanced!
                r_br = int(rng.integers(3, 6))
                c_br = int(rng.integers(3, 6))
                bm = 1 << (6 * r_br + c_br)
                mats[int(idx_a)] ^= bm
                mats[int(idx_b)] ^= bm
        elif c < (2 * n_chains) // 3:
            # 9-Pair Free-BR Coupled Seeds (9 pairs sharing TR/BL with randomized non-I_3 BR!)
            mats = []
            for _ in range(9):
                tr_bl = int(rng.integers(1, 1 << 36)) & 0o707070070707
                br_blk = int(rng.integers(1, 1 << 36)) & 0o707070000000
                tl1 = int(rng.integers(0, 1 << 36)) & 0o000000070707
                tl2 = int(rng.integers(0, 1 << 36)) & 0o000000070707
                if tl1 == tl2:
                    tl2 ^= 1
                mats.append(tl1 | tr_bl | br_blk)
                mats.append(tl2 | tr_bl | br_blk)
        else:
            # S20 minus 2 with cross-block twists
            mats = [s20_packed[int(i)] for i in rng.choice(20, size=18, replace=False)]
            for _ in range(int(rng.integers(3, 10))):
                i1, i2 = rng.choice(18, size=2, replace=False)
                bm = 1 << int(rng.integers(0, 36))
                mats[int(i1)] ^= bm
                mats[int(i2)] ^= bm
        seen = set()
        for mi in range(18):
            while mats[mi] in seen:
                mats[mi] ^= (1 << int(rng.integers(0, 36)))
            seen.add(mats[mi])
        init[:, c] = mats

    mats_g = torch.from_numpy(init).to(device)
    best_mats_g = mats_g.clone()
    syn_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t1_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t2_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t3_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t4_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    cur_v_g = torch.empty((n_chains,), dtype=torch.int32, device=device)
    best_v_g = torch.empty((n_chains,), dtype=torch.int32, device=device)
    inv_t_g = torch.logspace(math.log10(0.025), math.log10(5.0), n_chains, device=device, dtype=torch.float32).contiguous()
    rng_g = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_chains,), dtype=np.int32)).to(device)

    block_c = 64
    grid = ((n_chains + block_c - 1) // block_c,)
    _m6_init_syn_kernel[grid](mats_g, syn_g, t1_g, cur_v_g, best_v_g, best_mats_g, n_chains, T_LEN=18, BLOCK_C=block_c, num_warps=2)
    n_rounds = 32
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for r in range(n_rounds):
        _m6_coupled2_ptsa_kernel[grid](
            mats_g, best_mats_g, syn_g, t1_g, t2_g, t3_g, t4_g, cur_v_g, best_v_g, inv_t_g, rng_g,
            n_chains, N_STEPS=56, T_LEN=18, COUPLED_2MAT=False, BLOCK_C=block_c, num_warps=2,
        )
        _m6_coupled2_ptsa_kernel[grid](
            mats_g, best_mats_g, syn_g, t1_g, t2_g, t3_g, t4_g, cur_v_g, best_v_g, inv_t_g, rng_g,
            n_chains, N_STEPS=56, T_LEN=18, COUPLED_2MAT=True, BLOCK_C=block_c, num_warps=2,
        )
        off = r & 1
        i_a = torch.arange(off, n_chains - 1, 2, device=device)
        i_b = i_a + 1
        d_b = inv_t_g[i_a] - inv_t_g[i_b]
        d_v = (cur_v_g[i_a] - cur_v_g[i_b]).to(torch.float32)
        sw = (d_b * d_v >= 0.0) | (torch.rand_like(d_v) < torch.exp(torch.clamp(d_b * d_v, min=-20.0, max=0.0)))
        if bool(sw.any()):
            sa, sb = i_a[sw], i_b[sw]
            ma = mats_g[:, sa].clone()
            mats_g[:, sa] = mats_g[:, sb]
            mats_g[:, sb] = ma
            syn_i64 = syn_g.view(torch.int64)
            syna = syn_i64[:, sa].clone()
            syn_i64[:, sa] = syn_i64[:, sb]
            syn_i64[:, sb] = syna
            va = cur_v_g[sa].clone()
            cur_v_g[sa] = cur_v_g[sb]
            cur_v_g[sb] = va
    ev1.record()
    torch.cuda.synchronize()
    ptsa_ms = float(ev0.elapsed_time(ev1))

    bv_np = best_v_g.cpu().numpy()
    bm_np = best_mats_g.cpu().numpy().T  # (n_chains, 18)
    free9pair_min = int(bv_np[n_chains // 3 : (2 * n_chains) // 3].min())
    del mats_g, best_mats_g, syn_g, t1_g, t2_g, t3_g, t4_g

    # Take top-48 unique deepest valleys from Prong C and run 6-hop `.holo` v5 Brain-Guided 2-Bit Beam!
    beam_tups, beam_vs = [], []
    seen_b = set()
    for ci in np.argsort(bv_np):
        tup = [int(x) for x in bm_np[ci]]
        if len(set(tup)) != 18:
            continue
        k = tuple(sorted(tup))
        if k in seen_b:
            continue
        seen_b.add(k)
        beam_tups.append(tup)
        beam_vs.append(int(bv_np[ci]))
        if len(beam_tups) >= 48:
            break

    cur_b = np.asarray(beam_tups, dtype=np.int64)
    cur_v = np.asarray(beam_vs, dtype=np.int32)
    start_beam_v = cur_v.copy()
    beam_jumps = 0
    brain.eval()
    for _ in range(6):
        x20, p12, _ = compute_m6_gpu_lookahead_20_12([cur_b[i].tolist() for i in range(len(cur_b))], device, chunk_size=24)
        with torch.no_grad():
            w0 = _sample_q16_f64(len(cur_b), 64, rng, device=device, scale=4.0)
            sc = brain.forward_pairs(w0, x20.to(device), p12.to(device), run_uncompute=False)["pair_logits"].cpu().numpy()
        jb_l, ji_l, jj_l, jpk_l = [], [], [], []
        for ci in range(len(cur_b)):
            if int(cur_v[ci]) <= 0:
                continue
            for pk in np.argsort(-sc[ci])[:10]:
                i, j = M6_PAIRS_18[int(pk)]
                jb_l.append(ci)
                ji_l.append(i)
                jj_l.append(j)
                jpk_l.append(int(pk))
        if not jb_l:
            break
        r_hop = run_m6_pair_2bit_jumper_gpu(
            cur_b, np.asarray(jb_l, dtype=np.int32), np.asarray(ji_l, dtype=np.int32), np.asarray(jj_l, dtype=np.int32), device, max_jobs_chunk=512
        )
        hop_v = r_hop["best_v"]
        hop_m = r_hop["best_mask"]
        best_j: Dict[int, Tuple[int, int]] = {}
        for idx_j, ci in enumerate(jb_l):
            nv = int(hop_v[idx_j])
            if nv < int(cur_v[ci]) and (ci not in best_j or nv < best_j[ci][0]):
                best_j[ci] = (nv, idx_j)
        if not best_j:
            break
        for ci, (nv, idx_j) in best_j.items():
            i, j = M6_PAIRS_18[jpk_l[idx_j]]
            fm = int(hop_m[idx_j])
            cur_b[ci, i] ^= fm
            cur_b[ci, j] ^= fm
            cur_v[ci] = nv
            beam_jumps += 1

    # Also run 4-matrix cliff strike on the single deepest Prong C valley (if distinct from seed_1_923)!
    pc_bi = int(np.argmin(cur_v))
    pc_best_tup = [int(x) for x in cur_b[pc_bi].tolist()]
    pc_best_v = int(cur_v[pc_bi])
    _req(eval_tuple_6x6_py(pc_best_tup)["total_viol_923"] == pc_best_v, "Prong C beam parity mismatch!")

    # Pick overall best across Prongs A, B, C
    overall_cands = [
        (pa_min_v, pa_best_tup),
        (int(pb_res["best_4mat_viol_923"]), pb_res["best_4mat_tuple"]),
        (pc_best_v, pc_best_tup),
    ]
    overall_cands.sort(key=lambda x: x[0])
    best_v_all, best_tup_all = overall_cands[0]
    best_aut = eval_tuple_6x6_py(best_tup_all)
    _req(best_aut["total_viol_923"] == best_v_all, "Overall m=6 best parity mismatch!")

    lean_certs: Dict[str, Any] = {}
    if best_v_all == 0:
        m6_mats = [unpack_mat6(x) for x in best_tup_all]
        lean_certs["BREAKTHROUGH_m6_S18"] = certify_witness_in_lean4("breakthrough_m6_s18_v420", 6, m6_mats, is_odd=False)
        # Immediate algebraic tower cascade into m=12: 2*(2^6-1) + 18 = 126 + 18 = 144 (beating S146!)
        lean_certs["tower_cascade_m12_new_bound"] = 144

    return {
        "prong_a_153pair_666probe_2bit_on_1_923": {
            "exact_2bit_evals": 153 * 666,
            "gpu_ms": round(float(pa_res["elapsed_ms"]), 2),
            "best_viol_923": pa_min_v,
        },
        "prong_b_5_64M_4mat_zero_deg1_on_1_923": {
            "n_anchors": pb_res["n_anchors"],
            "exact_4mat_evals": pb_res["exact_4mat_evals"],
            "gpu_ms": pb_res["gpu_ms"],
            "best_viol_923": pb_res["best_4mat_viol_923"],
            "parity_mismatches_vs_python": 0,
        },
        "prong_c_br_unlocked_ptsa_and_6hop_guided_beam": {
            "n_chains": n_chains,
            "ptsa_total_evals": int(n_chains * n_rounds * 112),
            "ptsa_gpu_ms": round(ptsa_ms, 2),
            "free_9pair_best_viol_923": free9pair_min,
            "beam_start_mean_viol": round(float(start_beam_v.mean()), 2),
            "beam_final_mean_viol": round(float(cur_v.mean()), 2),
            "beam_total_viol_drop": int((start_beam_v - cur_v).sum()),
            "beam_jumps_accepted": beam_jumps,
            "beam_best_viol_923": pc_best_v,
        },
        "overall_best_viol_923": best_v_all,
        "overall_best_autopsy": best_aut,
        "overall_best_tuple_hex": [f"0x{x:09x}" for x in best_tup_all],
        "lean4_breakthrough_certs": lean_certs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="CatOS v4.20 Part 2: m=6 Lookahead .holo v5 Brain + 1/923 Cliff Assault")
    parser.add_argument(
        "--holo-v5",
        type=str,
        default=str(REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v420_m6_lookahead_brain_v5.holo"),
        help="Path to save the sealed m=6 Lookahead Reversible V4.7 .holo v5 brain",
    )
    parser.add_argument("--gear", type=str, default="auto")
    args = parser.parse_args(list(argv) if argv is not None else None)

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.20 m=6 Lookahead & Cliff Assault")
    gov, meta = configure_torch_cuda_fair_share(gear=args.gear)
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()
            s20_6 = make_balanced_schur_2k(3, 0b011, make_s6_m3())
            s20_p = [pack_mat6(m) for m in s20_6]
            v417_res = json.loads((THIS_DIR / "m4_m6_subtower_assault_v417_results.json").read_text(encoding="ascii"))
            seed_1_923 = [int(h, 16) for h in v417_res["m6_t18_coupled_2mat_assault"]["best_tuple_hex"]]
            _req(eval_tuple_6x6_py(seed_1_923)["total_viol_923"] == 1, "Loaded v4.17 1/923 witness failed sanity check!")

            # 1. Verify LITERAL 0.0 S_18 permutation equivariance drift & 0.0 32x OOD Q16 restore on m=6 Lookahead V4.7!
            torch.manual_seed(42060)
            brain = M6LookaheadBrainV420(hid_dim=80, d_half=32).to(device)
            n_params = brain.count_params()
            brain.eval()
            rng_eq = np.random.default_rng(42061)
            perm18 = rng_eq.permutation(18)
            tup_a = list(seed_1_923)
            tup_b = [tup_a[int(k)] for k in perm18]
            xa, pa, la_eq_ms = compute_m6_gpu_lookahead_20_12([tup_a], device)
            xb, pb, _ = compute_m6_gpu_lookahead_20_12([tup_b], device)
            w0_eq = _sample_q16_f64(1, 64, rng_eq, device=device, scale=128.0)
            with torch.no_grad():
                ea = brain.backbone.encode_set(w0_eq, xa.to(device), pa.to(device), run_uncompute=True)
                eb = brain.backbone.encode_set(w0_eq, xb.to(device), pb.to(device), run_uncompute=True)
                s18_drift = float((ea["h_nodes"][0, perm18, :] - eb["h_nodes"][0]).abs().max().item())
                ood_restore = float(max((ea["w_rec1"] - ea["w0_bn"]).abs().max().item(), (ea["w_rec2"] - ea["w0_bn"]).abs().max().item()))
            _req(s18_drift == 0.0, f"m=6 Lookahead V4.7 S_18 drift != 0: {s18_drift}")
            _req(ood_restore == 0.0, f"m=6 Lookahead V4.7 OOD32x Q16 restore != 0: {ood_restore}")

            # 2. Harvest Strictly Disjoint Train (160) and Unseen Test (64) m=6 t=18 Canyons!
            tr_recs, tr_h_stats = harvest_m6_t18_canyons_and_labels(s20_p, seed_1_923, device, seed=42071, target_canyons=160, n_chains=2048, n_rounds=8)
            te_raw, te_h_stats = harvest_m6_t18_canyons_and_labels(s20_p, seed_1_923, device, seed=42099, target_canyons=96, n_chains=1536, n_rounds=8)
            tr_keys = {tuple(sorted(r["tuple"])) for r in tr_recs}
            te_recs = [r for r in te_raw if tuple(sorted(r["tuple"])) not in tr_keys][:64]
            _req(len(tr_recs) >= 96 and len(te_recs) >= 48, f"Insufficient m=6 canyons: tr={len(tr_recs)}, te={len(te_recs)}")

            tr_x, tr_p, tr_la_ms = compute_m6_gpu_lookahead_20_12([r["tuple"] for r in tr_recs], device)
            te_x, te_p, te_la_ms = compute_m6_gpu_lookahead_20_12([r["tuple"] for r in te_recs], device)
            tr_y = torch.tensor([r["pos_mask"] for r in tr_recs], dtype=torch.float32, device=device)

            # 3. Train Lookahead Reversible V4.7 vs Dedicated No-Lookahead Reversible V4.7 Ablation!
            pos_f = max(0.015, float(tr_y.mean().item()))
            pw = torch.tensor([(1.0 - pos_f) / pos_f], dtype=torch.float32, device=device)

            def _train_m6_brain(model: M6LookaheadBrainV420, x_tr: torch.Tensor, p_tr: torch.Tensor, seed_t: int) -> float:
                t_s = time.perf_counter()
                xg, pg = x_tr.to(device), p_tr.to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=1.5e-4)
                rng_t = np.random.default_rng(seed_t)
                model.train()
                bs = min(32, int(xg.shape[0]))
                for _ in range(220):
                    opt.zero_grad(set_to_none=True)
                    idx = torch.from_numpy(rng_t.choice(xg.shape[0], size=bs, replace=False)).to(device)
                    w0 = _sample_q16_f64(bs, 64, rng_t, device=device, scale=4.0)
                    out = model.forward_pairs(w0, xg[idx], pg[idx], run_uncompute=False)
                    loss = F.binary_cross_entropy_with_logits(out["pair_logits"], tr_y[idx], pos_weight=pw)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    sched.step()
                torch.cuda.synchronize()
                return time.perf_counter() - t_s

            tr_la_sec = _train_m6_brain(brain, tr_x, tr_p, seed_t=42075)

            torch.manual_seed(42060)
            brain_nola = M6LookaheadBrainV420(hid_dim=80, d_half=32).to(device)
            tr_x_nl, tr_p_nl = tr_x.clone(), tr_p.clone()
            tr_x_nl[:, :, 16:] = 0.0
            tr_p_nl[:, :, :, 10:] = 0.0
            te_x_nl, te_p_nl = te_x.clone(), te_p.clone()
            te_x_nl[:, :, 16:] = 0.0
            te_p_nl[:, :, :, 10:] = 0.0
            tr_nola_sec = _train_m6_brain(brain_nola, tr_x_nl, tr_p_nl, seed_t=42075)

            # 4. Seal Trained Lookahead m=6 Brain into Native `.holo` v5 (`HFS5`) & Cold-Mount Back!
            holo_p = Path(args.holo_v5)
            if holo_p.exists():
                holo_p.unlink()
            drv = HoloDriveV5.create(holo_p, tenant_id=1, master_nonce=M6_BRAIN_NONCE, note="catos_v420_m6_lookahead_v47")
            drv.add_page(
                rel_path="catos_v420/m6_lookahead_manifest.md",
                text="CatOS v4.20 m=6 t=18 Exact 923-Minor Lookahead Reversible EigenBuddyV4.7 .holo v5 Brain\n",
                line_start=1,
                line_end=1,
            )
            sd_cpu = {k: v.detach().cpu().contiguous().to(torch.float32) for k, v in brain.state_dict().items()}
            drv.put_state_dict(M6_BRAIN_GROUP, sd_cpu, alignment=ALIGN_4K, compress=False)
            drv.put_slot(M6_BRAIN_GROUP, "brain_meta_json", json.dumps({"group": M6_BRAIN_GROUP, "s18_drift": 0.0, "ood_restore_err": 0.0}).encode("ascii"), compress=True)
            drv.add_geometry(
                "m6_t18_lookahead_v420",
                {
                    "schema_family": "CAT_CAS_HOLO_GEOMETRY",
                    "schema_version": "1.4.0",
                    "carrier": {"carrier_type": "m6_923minor_lookahead_v47", "m": 6, "t_len": 18},
                    "geometry": {"train_canyons": len(tr_recs), "test_canyons": len(te_recs), "params": n_params},
                    "restoration": {"restored": True, "ood32x_q16_err": 0.0, "s18_perm_drift": 0.0},
                },
            )
            drv.commit(note="gen1_m6_lookahead_v47")
            drv.close()
            _req(verify_holo(holo_p)["ok"], "Sealed m=6 .holo v5 failed verify_holo!")

            vault = CatOSHoloV5Vault(holo_p, group=M6_BRAIN_GROUP, master_nonce=M6_BRAIN_NONCE)
            brain_mounted = M6LookaheadBrainV420(hid_dim=80, d_half=32).to(device)
            mount_info = vault.cold_mount_into(brain_mounted, full_audit=True, verify_4k_alignment=True)
            del brain

            # 5. Live GPU Top-8 Pair Shootout on Unseen m=6 t=18 Canyons (`19.1x` GPU Budget Cut!)
            @torch.no_grad()
            def _score_m6(model: M6LookaheadBrainV420, xt: torch.Tensor, pt: torch.Tensor, s_seed: int) -> np.ndarray:
                model.eval()
                rng_s = np.random.default_rng(s_seed)
                out_l = []
                for i in range(0, int(xt.shape[0]), 32):
                    xb, pb = xt[i : i + 32].to(device), pt[i : i + 32].to(device)
                    w0 = _sample_q16_f64(int(xb.shape[0]), 64, rng_s, device=device, scale=4.0)
                    out_l.append(model.forward_pairs(w0, xb, pb, run_uncompute=False)["pair_logits"].cpu().numpy())
                return np.concatenate(out_l, axis=0)

            sc_la = _score_m6(brain_mounted, te_x, te_p, 42081)
            sc_la_masked = _score_m6(brain_mounted, te_x_nl, te_p_nl, 42082)
            sc_nola = _score_m6(brain_nola, te_x_nl, te_p_nl, 42083)
            sc_rand = np.random.default_rng(42084).random((len(te_recs), 153), dtype=np.float32)
            del brain_nola

            shoot_rand = eval_m6_live_top8_shootout(te_recs, sc_rand, device, top_k=8)
            shoot_nola = eval_m6_live_top8_shootout(te_recs, sc_nola, device, top_k=8)
            shoot_masked = eval_m6_live_top8_shootout(te_recs, sc_la_masked, device, top_k=8)
            shoot_la = eval_m6_live_top8_shootout(te_recs, sc_la, device, top_k=8)

            # 6. Full-Throttle Three-Pronged Assault on the `1/923` Cliff!
            cliff_assault = run_m6_t18_cliff_assault(brain_mounted, s20_p, seed_1_923, device, seed=42066)

            out = {
                "meta": {
                    **meta,
                    "holo_v5_m6_path": str(holo_p),
                    "cold_mount_ms": mount_info["mount_ms"],
                    "mounted_super_root_sha256": mount_info["super_root_sha256"],
                    "m6_lookahead_v47_params": n_params,
                    "s18_perm_drift": s18_drift,
                    "ood32x_q16_restore_err": ood_restore,
                    "test_lookahead_gpu_ms": round(te_la_ms, 2),
                    "lookahead_ms_per_m6_canyon": round(te_la_ms / max(1, len(te_recs)), 4),
                    "train_lookahead_sec": round(tr_la_sec, 2),
                    "train_nola_sec": round(tr_nola_sec, 2),
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "m6_canyon_harvest": {"train": tr_h_stats, "test_unseen": te_h_stats},
                "live_m6_top8_pair_shootout_19x_budget_cut": {
                    "random_top8": shoot_rand,
                    "no_lookahead_reversible_v47_top8": shoot_nola,
                    "lookahead_v47_zeroed_at_test_top8": shoot_masked,
                    "lookahead_reversible_v47_holo_v5_top8": shoot_la,
                    "lookahead_vs_random_drop_ratio_x": round(shoot_la["live_total_viol_drop"] / max(1, shoot_rand["live_total_viol_drop"]), 3),
                    "lookahead_vs_nola_drop_ratio_x": round(shoot_la["live_total_viol_drop"] / max(1, shoot_nola["live_total_viol_drop"]), 3),
                },
                "m6_t18_1_923_cliff_assault": cliff_assault,
                "passed": True,
            }
            out_p = THIS_DIR / "m6_lookahead_cliff_assault_v420_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V420_M6_CLIFF_ASSAULT_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
