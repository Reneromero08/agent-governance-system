#!/usr/bin/env python3
"""wall3_canyon_breaker_v414.py - CatOS v4.14 Deep Canyon Breaker: 144-Probe 6-Matrix (3-Pair) + 8-Matrix 2-Hop Flat-Tunnel GPU Engine.

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/wall3_canyon_breaker_v414.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Upgrade the 6-matrix (3-pair) GPU jumper from 72 to 144 coupled probes (adding cross-block TR+BL AND zero-deg1 coupled TL+TL 6-matrix leaps!), replace v4.13's weak 1-pair second-hop with TRUE 2-pair second-hop flat-tunnel chaining (up to 8 matrices moved across 2 coordinated hops!), and unleash both + our 8.35B/s register-PTX engine + cold-mounted Gen-3 `.holo` brain against the deepest 5/251 t=12 and t=13 canyons!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic 6-matrix 3-pair and 8-matrix 2-hop flat-tunnel canyon escape study on C-Wall 3 t=12 and t=13 (no Wall-3 crossing claimed unless 0/33,554,432 verified).

Research-Gate: diagnostic C-Wall 3 deep canyon 6-matrix and 2-hop flat-tunnel GPU study on RTX 3060 (--gear auto); zero edits to EIGEN_HOLO or peer folders.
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
LAB_ROOT = THIS_DIR.parents[6]
REPO_ROOT = THIS_DIR.parents[8]

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from persistent_eigen_brain_v413 import (  # noqa: E402
    EigenProposerBrainV413,
    HoloBrainVaultV413,
    _featurize_tuples,
)
from wall3_det5_triton_hunter import evaluate_tuple_det5_py, make_s14_witness  # noqa: E402
from wall3_det5_turbo_v2 import (  # noqa: E402
    _minor5_words_swar,
    verify_all_33m_m5_f2_bilinear_gpu,
)
from wall3_dreamteam_t12_t13_v412 import (  # noqa: E402
    MASK_21,
    _is_clean_unique_nonborder,
    _make_paired_seeds,
    _pair_of_pairs_list,
    _sample_q16_f64,
    run_v412_gpu_2pair_leaps,
    run_v412_gpu_polish,
    run_v412_ptx_round,
)
from wall3_frontier_strike2_explorer import (  # noqa: E402
    _autopsy_basin,
    _replica_exchange_per_family,
)
from wall3_reg12_turbo_v413 import (  # noqa: E402
    MASK_TL,
    _make_paired12_seeds,
    run_move_typed_2pair_gpu,
    run_reg12_ptx_round,
)
from wall3_turbo_v411_ptx import _popc64_hw  # noqa: E402


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Upgraded 144-Probe 6-Matrix (3-Pair!) Atomic GPU Kernel
#    0..35: (TR, TR) | 36..71: (BL, BL) | 72..107: (TR, BL) cross-block!
#    108..143: Zero-deg1 coupled (TL bit (r,c) on p0, SAME TL bit (r,c) on p1)!
# ---------------------------------------------------------------------------

@triton.jit
def _det5_gpu_3pair_144_v414_kernel(
    basins_ptr,       # (N_BASINS, T_LEN) int32
    job_basin_ptr,    # (N_JOBS,) int32
    job_p0_ptr,       # (N_JOBS,) int32
    job_p1_ptr,       # (N_JOBS,) int32
    job_p2_ptr,       # (N_JOBS,) int32
    out_best_v_ptr,   # (N_JOBS,) int32
    out_hits_ptr,     # (N_JOBS,) int32
    out_win_mode_ptr, # (N_JOBS,) int32  (0=TR+TR, 1=BL+BL, 2=TR+BL, 3=TL+TL zero-deg1)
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
    """144 coupled 4-matrix probes on (p0, p1) x 64-lane exact (TR, BL) completion on p2 = 18,432 6-matrix leaps/job!"""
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
    win_mode = -1
    w0a, w0b, w1a, w1b, w2a, w2b = o0a, o0b, o1a, o1b, o2a, o2b
    total_hits = 0
    tl2_orig = o2a & 0x0001CE7

    for m_idx in range(144):
        mode = m_idx // 36  # 0=TR+TR, 1=BL+BL, 2=TR+BL, 3=TL+TL (same TL bit -> zero deg1 change!)
        loc = m_idx % 36
        b0 = loc // 6
        b1 = loc % 6
        bm_tr0 = 1 << (5 * (b0 // 2) + 3 + (b0 & 1))
        bm_tr1 = 1 << (5 * (b1 // 2) + 3 + (b1 & 1))
        bm_bl0 = 1 << (5 * (3 + (b0 // 3)) + (b0 % 3))
        bm_bl1 = 1 << (5 * (3 + (b1 // 3)) + (b1 % 3))

        # Mode 3: loc in 0..35 -> tl_pos = loc // 4 in 0..8, partner_sel = loc & 3 in 0..3
        tl_pos = loc // 4
        bm_tl = 1 << (5 * (tl_pos // 3) + (tl_pos % 3))
        sel_p0b = (loc & 1) == 1
        sel_p1b = ((loc >> 1) & 1) == 1

        x0a = tl.where(mode == 0, bm_tr0, tl.where(mode == 1, bm_bl0, tl.where(mode == 2, bm_tr0, tl.where(~sel_p0b, bm_tl, 0))))
        x0b = tl.where(mode == 0, bm_tr0, tl.where(mode == 1, bm_bl0, tl.where(mode == 2, bm_tr0, tl.where(sel_p0b, bm_tl, 0))))
        x1a = tl.where(mode == 0, bm_tr1, tl.where(mode == 1, bm_bl1, tl.where(mode == 2, bm_bl1, tl.where(~sel_p1b, bm_tl, 0))))
        x1b = tl.where(mode == 0, bm_tr1, tl.where(mode == 1, bm_bl1, tl.where(mode == 2, bm_bl1, tl.where(sel_p1b, bm_tl, 0))))

        c0a, c0b = o0a ^ x0a, o0b ^ x0b
        c1a, c1b = o1a ^ x1a, o1b ^ x1b

        if (c0a != c0b) and (c1a != c1b) and (c0a != c1a) and (c0a != c1b) and (c0b != c1a) and (c0b != c1b):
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
                        ok_lane = tr_ok & (vd == 0) & (m2a_c != m2b_c) & (m2a_c != c0a) & (m2a_c != c0b) & (m2a_c != c1a) & (m2a_c != c1b) & (m2b_c != c0a) & (m2b_c != c0b) & (m2b_c != c1a) & (m2b_c != c1b)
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
                            win_mode = mode
                            w0a, w0b, w1a, w1b, w2a, w2b = c0a, c0b, c1a, c1b, wm2a, wm2b

    tl.store(out_best_v_ptr + jid, best_v)
    tl.store(out_hits_ptr + jid, total_hits)
    tl.store(out_win_mode_ptr + jid, win_mode)
    tl.store(out_p0a_ptr + jid, w0a)
    tl.store(out_p0b_ptr + jid, w0b)
    tl.store(out_p1a_ptr + jid, w1a)
    tl.store(out_p1b_ptr + jid, w1b)
    tl.store(out_p2a_ptr + jid, w2a)
    tl.store(out_p2b_ptr + jid, w2b)


def run_3pair_144_gpu(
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
    out_m = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o0a = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o0b = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o1a = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o1b = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o2a = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    o2b = torch.empty((n_jobs,), dtype=torch.int32, device=dev)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    _det5_gpu_3pair_144_v414_kernel[(n_jobs,)](
        basins_gpu, job_basin, job_p0, job_p1, job_p2,
        out_v, out_h, out_m, o0a, o0b, o1a, o1b, o2a, o2b,
        n_jobs, T_LEN=t_len, ANTI_SUBDIM=bool(anti_subdim), num_warps=2,
    )
    ev1.record()
    torch.cuda.synchronize()
    return {
        "best_v": out_v, "hits": out_h, "win_mode": out_m,
        "p0a": o0a, "p0b": o0b, "p1a": o1a, "p1b": o1b, "p2a": o2a, "p2b": o2b,
        "elapsed_ms": float(ev0.elapsed_time(ev1)),
    }


# ---------------------------------------------------------------------------
# 2. TRUE 2-Pair Second-Hop Flat-Tunnel Engine (Up to 8 Matrices Across 2 Hops!)
# ---------------------------------------------------------------------------

def run_true_2pair_2hop_tunnels(
    basins_np: np.ndarray,
    viols_np: np.ndarray,
    device: torch.device,
    max_bridges_per_basin: int = 8,
) -> Dict[str, Any]:
    """Hop 1: find distinct equal-viol flat 2-pair bridges (4 matrices); Hop 2: full 30-pop 2-pair GPU leap from every bridge (8 matrices)!"""
    n_b, t_len = int(basins_np.shape[0]), int(basins_np.shape[1])
    pops = _pair_of_pairs_list(6)
    n_p = len(pops)

    # Hop 1: collect all flat bridges across all 30 pops x 3 move types
    jb = np.repeat(np.arange(n_b, dtype=np.int32), n_p * 3)
    jp1 = np.tile(np.repeat([p[0] for p in pops], 3).astype(np.int32), n_b)
    jp2 = np.tile(np.repeat([p[1] for p in pops], 3).astype(np.int32), n_b)
    jmt = np.tile(np.tile(np.array([0, 1, 2], dtype=np.int32), n_p), n_b)

    b_gpu = torch.from_numpy(np.ascontiguousarray(basins_np, dtype=np.int32)).to(device)
    r1 = run_move_typed_2pair_gpu(
        b_gpu,
        torch.from_numpy(jb).to(device),
        torch.from_numpy(jp1).to(device),
        torch.from_numpy(jp2).to(device),
        torch.from_numpy(jmt).to(device),
        anti_subdim=True,
    )
    bv = r1["best_v"].cpu().numpy().reshape(n_b, n_p, 3)
    brv = r1["bridge_v"].cpu().numpy().reshape(n_b, n_p, 3)
    p1a = r1["p1a"].cpu().numpy().reshape(n_b, n_p, 3)
    p1b = r1["p1b"].cpu().numpy().reshape(n_b, n_p, 3)
    p2a = r1["p2a"].cpu().numpy().reshape(n_b, n_p, 3)
    p2b = r1["p2b"].cpu().numpy().reshape(n_b, n_p, 3)

    bridges: List[np.ndarray] = []
    bridge_src: List[Tuple[int, int]] = []  # (orig_basin_idx, orig_v)
    for bi in range(n_b):
        v0 = int(viols_np[bi])
        seen_br = set()
        added = 0
        for pk in range(n_p):
            for mt in range(3):
                if brv[bi, pk, mt] <= v0 and bv[bi, pk, mt] == v0:
                    p1, p2 = pops[pk]
                    nr = basins_np[bi].copy()
                    nr[2 * p1], nr[2 * p1 + 1] = p1a[bi, pk, mt], p1b[bi, pk, mt]
                    nr[2 * p2], nr[2 * p2 + 1] = p2a[bi, pk, mt], p2b[bi, pk, mt]
                    if _is_clean_unique_nonborder(nr, t_len):
                        key = tuple(sorted(int(x) for x in nr))
                        if key not in seen_br:
                            seen_br.add(key)
                            bridges.append(nr)
                            bridge_src.append((bi, v0))
                            added += 1
                            if added >= max_bridges_per_basin:
                                break
            if added >= max_bridges_per_basin:
                break

    if not bridges:
        return {
            "n_basins": n_b, "bridges_found": 0, "hop2_leaps_evaluated": 0,
            "hop2_gpu_ms": 0.0, "tunnel_escapes_found": 0, "escaped_basins": 0,
            "best_escaped_viol": int(viols_np.min()), "best_escaped_tuple": None,
        }

    # Hop 2: Full 30-pop 2-pair GPU leap from EVERY flat bridge (moving up to 8 matrices across 2 hops!)
    br_np = np.stack(bridges)
    n_br = int(br_np.shape[0])
    br_gpu = torch.from_numpy(np.ascontiguousarray(br_np, dtype=np.int32)).to(device)
    jb2 = np.repeat(np.arange(n_br, dtype=np.int32), n_p)
    jp1_2 = np.tile(np.array([p[0] for p in pops], dtype=np.int32), n_br)
    jp2_2 = np.tile(np.array([p[1] for p in pops], dtype=np.int32), n_br)
    r2 = run_v412_gpu_2pair_leaps(
        br_gpu,
        torch.from_numpy(jb2).to(device),
        torch.from_numpy(jp1_2).to(device),
        torch.from_numpy(jp2_2).to(device),
        lone_full25=False, anti_subdim=True,
    )
    bv2 = r2["best_v"].cpu().numpy().reshape(n_br, n_p)
    q1a = r2["p1a"].cpu().numpy().reshape(n_br, n_p)
    q1b = r2["p1b"].cpu().numpy().reshape(n_br, n_p)
    q2a = r2["p2a"].cpu().numpy().reshape(n_br, n_p)
    q2b = r2["p2b"].cpu().numpy().reshape(n_br, n_p)

    escapes = 0
    escaped_set = set()
    best_esc_v = int(viols_np.min())
    best_esc_tup = None
    for bri, (orig_bi, v0) in enumerate(bridge_src):
        pk_best = int(np.argmin(bv2[bri]))
        nv = int(bv2[bri, pk_best])
        if nv < v0:
            p1, p2 = pops[pk_best]
            cand = br_np[bri].copy()
            cand[2 * p1], cand[2 * p1 + 1] = q1a[bri, pk_best], q1b[bri, pk_best]
            cand[2 * p2], cand[2 * p2 + 1] = q2a[bri, pk_best], q2b[bri, pk_best]
            if _is_clean_unique_nonborder(cand, t_len) or nv == 0:
                escapes += 1
                escaped_set.add(orig_bi)
                if nv < best_esc_v or (nv == best_esc_v and best_esc_tup is None):
                    best_esc_v = nv
                    best_esc_tup = [int(x) for x in cand]

    return {
        "n_basins": n_b,
        "bridges_found": n_br,
        "hop2_leaps_evaluated": int(n_br * n_p * 31 * 128),
        "hop2_gpu_ms": round(float(r2["elapsed_ms"]), 3),
        "tunnel_escapes_found": escapes,
        "escaped_basins": len(escaped_set),
        "best_escaped_viol": best_esc_v,
        "best_escaped_tuple": best_esc_tup,
    }


# ---------------------------------------------------------------------------
# 3. Positive Controls + Deep Canyon Breaker Strike on t=12 and t=13!
# ---------------------------------------------------------------------------

def verify_144_positive_controls(device: torch.device) -> Dict[str, Any]:
    s14 = [int(x) for x in make_s14_witness()]
    # Control A: Cross-block (TR on p0, BL on p1) + wiped p2 (mode=2!)
    # Control B: Zero-deg1 coupled (TL bit (0,0) on p0a, TL bit (0,0) on p1a) + wiped p2 (mode=3!)
    for tag, mode_exp in (("cross_TR_BL", 2), ("coupled_TL_TL", 3)):
        corr, p0s, p1s, p2s = [], [], [], []
        for k in range(7):
            p0, p1, p2 = k, (k + 1) % 7, (k + 2) % 7
            tup = list(s14)
            if mode_exp == 2:
                tup[2 * p0] ^= (1 << 3)
                tup[2 * p0 + 1] ^= (1 << 3)
                tup[2 * p1] ^= (1 << 15)
                tup[2 * p1 + 1] ^= (1 << 15)
            else:
                tup[2 * p0] ^= (1 << 0)
                tup[2 * p1] ^= (1 << 0)
            tup[2 * p2] = (tup[2 * p2] & MASK_TL) | (1 << 3) | (1 << 15)
            tup[2 * p2 + 1] = (tup[2 * p2 + 1] & MASK_TL) | (1 << 3) | (1 << 15)
            corr.append(tup)
            p0s.append(p0)
            p1s.append(p1)
            p2s.append(p2)
        b_g = torch.tensor(corr, dtype=torch.int32, device=device)
        jb = torch.arange(7, dtype=torch.int32, device=device)
        jp0 = torch.tensor(p0s, dtype=torch.int32, device=device)
        jp1 = torch.tensor(p1s, dtype=torch.int32, device=device)
        jp2 = torch.tensor(p2s, dtype=torch.int32, device=device)
        _ = run_3pair_144_gpu(b_g, jb, jp0, jp1, jp2, anti_subdim=False)
        res = run_3pair_144_gpu(b_g, jb, jp0, jp1, jp2, anti_subdim=False)
        rec = int((res["best_v"].cpu().numpy() == 0).sum())
        _req(rec == 7, f"144-probe 6-matrix {tag} positive control failed: {res['best_v'].cpu().tolist()}")
        if mode_exp == 3:
            rec0 = list(corr[0])
            rec0[0], rec0[1] = int(res["p0a"][0].item()), int(res["p0b"][0].item())
            rec0[2], rec0[3] = int(res["p1a"][0].item()), int(res["p1b"][0].item())
            rec0[4], rec0[5] = int(res["p2a"][0].item()), int(res["p2b"][0].item())
            ver = verify_all_33m_m5_f2_bilinear_gpu(rec0, device=device)
            _req(ver["fail_count"] == 0, f"144-probe coupled_TL_TL failed 33.5M check: {ver}")
            ms_tl = float(res["elapsed_ms"])
        else:
            ms_trbl = float(res["elapsed_ms"])
    return {
        "s14_144probe_cross_TR_BL_recovered": 7,
        "s14_144probe_coupled_TL_TL_recovered": 7,
        "s14_144probe_33m_fails": 0,
        "gpu_ms_7jobs_cross_TR_BL": round(ms_trbl, 3),
        "gpu_ms_7jobs_coupled_TL_TL": round(ms_tl, 3),
    }


def _harvest_deep_canyons(
    device: torch.device,
    t_len: int,
    seed_list: List[List[int]],
    seed: int,
    n_chains: int = 32768,
    n_outer: int = 24,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    init = _make_paired12_seeds(n_chains, rng) if t_len == 12 else _make_paired_seeds(n_chains, 13, rng, lone_full25=False)
    for idx, s in enumerate(seed_list):
        for rep in range(128):
            pos = idx * 128 + rep
            if pos < n_chains:
                init[pos] = s
    c_soa = torch.from_numpy(init.T.copy()).to(device)
    b_soa = c_soa.clone()
    b_v = torch.full((n_chains,), 255, dtype=torch.int32, device=device)
    cur_v = torch.empty((n_chains,), dtype=torch.int32, device=device)
    cur_syn = torch.empty((5, n_chains), dtype=torch.int64, device=device)
    n_sub = 4
    sub_n = n_chains // n_sub
    inv_t = torch.logspace(math.log10(0.05), math.log10(5.5), sub_n, device=device, dtype=torch.float32).repeat(n_sub).contiguous()
    r_st = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_chains,), dtype=np.int32)).to(device)

    total_evals = 0
    total_ms = 0.0
    for r in range(n_outer):
        if t_len == 12:
            o0 = run_reg12_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_sweeps=512, reg_mode=0)
            o1 = run_reg12_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_sweeps=512, reg_mode=1)
            total_evals += int(o0["total_evals"] + o1["total_evals"])
            total_ms += float(o0["elapsed_ms"] + o1["elapsed_ms"])
        else:
            for op, st in ((0, 1024), (1, 512), (2, 320), (3, 192), (4, 640)):
                total_ms += run_v412_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_steps=st, op_mode=op, lone_full25=False)
                total_evals += n_chains * st
        _replica_exchange_per_family(c_soa, cur_syn, cur_v, inv_t, n_sub, sub_n, r)
        if (r + 1) % 6 == 0:
            top1k = torch.topk(b_v, k=1024, largest=False).indices
            sub = b_soa[:, top1k].T.contiguous()
            pc, pv, _, _ = run_v412_gpu_polish(sub, lone_full25=False, anti_subdim=True)
            imp = pv < b_v[top1k]
            if bool(imp.any()):
                for ip in torch.where(imp)[0].cpu().tolist():
                    cand = [int(x) & MASK_21 for x in pc[ip].cpu().tolist()]
                    if _is_clean_unique_nonborder(cand, t_len) or int(pv[ip].item()) == 0:
                        ci = int(top1k[ip].item())
                        tr = torch.tensor(cand, dtype=torch.int32, device=device)
                        c_soa[:, ci] = tr
                        b_soa[:, ci] = tr
                        b_v[ci] = int(pv[ip].item())

    # Include original seed_list cleanly + top unique harvested canyons (viol <= 8)
    b_np = b_soa.T.cpu().numpy()
    bv_np = b_v.cpu().numpy()
    canyons: List[List[int]] = []
    viols: List[int] = []
    seen = set()
    for s in seed_list:
        sv = evaluate_tuple_det5_py(s)["total_viol"]
        if _is_clean_unique_nonborder(s, t_len):
            seen.add(tuple(sorted(s)))
            canyons.append(list(s))
            viols.append(sv)
    for idx in np.argsort(bv_np):
        v = int(bv_np[idx])
        if v >= 200:
            continue
        row = [int(x) & MASK_21 for x in b_np[idx]]
        if not _is_clean_unique_nonborder(row, t_len):
            continue
        key = tuple(sorted(row))
        if key in seen:
            continue
        seen.add(key)
        canyons.append(row)
        viols.append(v)
        if len(canyons) >= 64:
            break
    stats = {
        "ptx_evals": int(total_evals),
        "ptx_gpu_sec": round(total_ms / 1000.0, 3),
        "ptx_evals_per_sec": round(total_evals / max(1e-9, total_ms / 1000.0), 1),
        "n_deep_canyons": len(canyons),
        "min_viol": int(min(viols)),
        "median_viol": float(np.median(viols)),
    }
    return np.asarray(canyons, dtype=np.int32), np.asarray(viols, dtype=np.int32), stats


def strike_canyons_with_gen3_brain(
    brain: EigenProposerBrainV413,
    canyons_np: np.ndarray,
    viols_np: np.ndarray,
    device: torch.device,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Run BOTH (1) Gen-3 Brain-Guided 144-Probe 6-Matrix 3-Pair Leaps AND (2) True 8-Matrix 2-Hop Flat Tunnels!"""
    n_c, t_len = int(canyons_np.shape[0]), int(canyons_np.shape[1])
    x_t, p_t = _featurize_tuples(canyons_np, device)
    brain.eval()
    with torch.no_grad():
        w0 = _sample_q16_f64(n_c, 32, rng, device=device, scale=128.0)
        out = brain.forward_all(w0, x_t, p_t, n_pairs=6, run_uncompute=True)
        r_err = float(max((out["w_rec1"] - out["w0_bn"]).abs().max().item(), (out["w_rec2"] - out["w0_bn"]).abs().max().item()))
        _req(r_err == 0.0, f"Gen-3 brain Q16 restore failed during canyon strike: {r_err}")
        esc = out["pop_escape_val"].cpu().numpy()

    pops = _pair_of_pairs_list(6)
    # 1) Brain-guided Top-20 3-pair (6-matrix) triples per canyon x 144 coupled probes!
    triples_per_c = 20
    jb, jp0, jp1, jp2 = [], [], [], []
    for bi in range(n_c):
        p_sc = np.zeros(6, dtype=np.float32)
        for pk, (a, b) in enumerate(pops):
            p_sc[a] += esc[bi, pk]
            p_sc[b] += esc[bi, pk]
        cands = []
        for a in range(6):
            for b in range(a + 1, 6):
                for c in range(6):
                    if c != a and c != b:
                        cands.append((float(p_sc[a] + p_sc[b] + p_sc[c]), a, b, c))
        cands.sort(reverse=True)
        for _, a, b, c in cands[:triples_per_c]:
            jb.append(bi)
            jp0.append(a)
            jp1.append(b)
            jp2.append(c)

    b_gpu = torch.from_numpy(np.ascontiguousarray(canyons_np, dtype=np.int32)).to(device)
    r6 = run_3pair_144_gpu(
        b_gpu,
        torch.tensor(jb, dtype=torch.int32, device=device),
        torch.tensor(jp0, dtype=torch.int32, device=device),
        torch.tensor(jp1, dtype=torch.int32, device=device),
        torch.tensor(jp2, dtype=torch.int32, device=device),
        anti_subdim=True,
    )
    bv6 = r6["best_v"].cpu().numpy().reshape(n_c, triples_per_c)
    wm6 = r6["win_mode"].cpu().numpy().reshape(n_c, triples_per_c)
    mode_counts = {"TR+TR": 0, "BL+BL": 0, "TR+BL": 0, "TL+TL_zero_deg1": 0}
    mode_names = ["TR+TR", "BL+BL", "TR+BL", "TL+TL_zero_deg1"]

    imp6 = 0
    best6_v = int(viols_np.min())
    best6_tup = [int(x) for x in canyons_np[int(np.argmin(viols_np))]]
    for bi in range(n_c):
        kb = int(np.argmin(bv6[bi]))
        nv = int(bv6[bi, kb])
        if nv < int(viols_np[bi]):
            j_idx = bi * triples_per_c + kb
            nr = canyons_np[bi].copy()
            a, b, c = jp0[j_idx], jp1[j_idx], jp2[j_idx]
            nr[2 * a], nr[2 * a + 1] = int(r6["p0a"][j_idx].item()), int(r6["p0b"][j_idx].item())
            nr[2 * b], nr[2 * b + 1] = int(r6["p1a"][j_idx].item()), int(r6["p1b"][j_idx].item())
            nr[2 * c], nr[2 * c + 1] = int(r6["p2a"][j_idx].item()), int(r6["p2b"][j_idx].item())
            if _is_clean_unique_nonborder(nr, t_len) or nv == 0:
                imp6 += 1
                m_id = int(wm6[bi, kb])
                if 0 <= m_id < 4:
                    mode_counts[mode_names[m_id]] += 1
                if nv < best6_v:
                    best6_v = nv
                    best6_tup = [int(x) for x in nr]

    # 2) True 8-Matrix 2-Hop Flat-Tunnel Search on ALL 64 canyons!
    tun = run_true_2pair_2hop_tunnels(canyons_np, viols_np, device, max_bridges_per_basin=8)
    best_overall_v = best6_v
    best_overall_tup = best6_tup
    if tun["best_escaped_tuple"] is not None and tun["best_escaped_viol"] < best_overall_v:
        best_overall_v = int(tun["best_escaped_viol"])
        best_overall_tup = tun["best_escaped_tuple"]

    ver0 = verify_all_33m_m5_f2_bilinear_gpu(best_overall_tup, device=device) if best_overall_v == 0 else None
    return {
        "n_canyons_attacked": n_c,
        "min_viol_before": int(viols_np.min()),
        "gen3_ood32x_restore_err": r_err,
        "probe144_6matrix_3pair": {
            "total_6matrix_leaps_evaluated": int(len(jb) * 144 * 128),
            "gpu_elapsed_ms": round(float(r6["elapsed_ms"]), 3),
            "exact_sat_hits": int(r6["hits"].sum().item()),
            "canyons_strictly_improved": imp6,
            "winning_mode_breakdown": mode_counts,
            "best_viol": best6_v,
        },
        "true_8matrix_2hop_flat_tunnels": {
            "flat_bridges_discovered": int(tun["bridges_found"]),
            "hop2_leaps_evaluated": int(tun["hop2_leaps_evaluated"]),
            "hop2_gpu_ms": tun["hop2_gpu_ms"],
            "tunnel_escapes_found": int(tun["tunnel_escapes_found"]),
            "canyons_escaped_via_2hop": int(tun["escaped_basins"]),
            "best_viol": int(tun["best_escaped_viol"]),
        },
        "best_overall_viol": best_overall_v,
        "exact_0_33m_verify": ver0,
        "best_autopsy": _autopsy_basin(best_overall_tup),
    }


def main() -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.14 Deep Canyon Breaker")
    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()
            ctrl = verify_144_positive_controls(device)

            # Cold-mount our persistent Gen-3 `.holo` v4 living brain from disk!
            holo_path = REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v413_living_brain.holo"
            _req(holo_path.exists(), f"Expected persistent Gen-3 .holo brain at {holo_path}")
            vault = HoloBrainVaultV413(holo_path)
            brain = EigenProposerBrainV413().to(device)
            mounted = vault.cold_mount_into(brain, full_audit=True)

            # Load exact crystalline 5/251 t=12 and t=13 canyons from v4.12!
            v412_res = json.loads((THIS_DIR / "wall3_dreamteam_t12_t13_v412_results.json").read_text(encoding="ascii"))
            canyon_t12_5 = [int(h, 16) for h in v412_res["part_a_dream_team_t12"]["closed_loop_3round_hunt"]["best_unique12_autopsy"]["tuple_hex"]]
            canyon_t13_5a = [int(h, 16) for h in v412_res["part_b_open_t13_strike"]["track_b1_6pair_plus_1lone"]["t13_6pair_1lone_21bit"]["autopsy"]["tuple_hex"]]
            canyon_t13_5b = [int(h, 16) for h in v412_res["part_b_open_t13_strike"]["track_b1_6pair_plus_1lone"]["t13_6pair_1lone_full25"]["autopsy"]["tuple_hex"]]

            # Harvest 64 deepest unique canyons on t=12 (~4.7B evals @ 5-8B/s) and t=13 (~2.1B evals @ 3.5B/s)
            c12_np, v12_np, st12 = _harvest_deep_canyons(device, 12, [canyon_t12_5], seed=41410, n_chains=32768, n_outer=24)
            c13_np, v13_np, st13 = _harvest_deep_canyons(device, 13, [canyon_t13_5a, canyon_t13_5b], seed=41420, n_chains=32768, n_outer=24)

            rng = np.random.default_rng(41499)
            strike_t12 = strike_canyons_with_gen3_brain(brain, c12_np, v12_np, device, rng)
            strike_t13 = strike_canyons_with_gen3_brain(brain, c13_np, v13_np, device, rng)

            out = {
                "meta": {
                    **meta,
                    "mounted_brain_gen": mounted["generation"],
                    "mounted_brain_sha256": mounted["weights_sha256"][:16],
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "positive_controls_144probe": ctrl,
                "t12_deep_canyon_breaker": {"harvest": st12, "strike": strike_t12},
                "t13_deep_canyon_breaker": {"harvest": st13, "strike": strike_t13},
                "passed": True,
            }
            out_p = THIS_DIR / "wall3_canyon_breaker_v414_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V414_CANYON_BREAKER_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
