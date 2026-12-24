#!/usr/bin/env python3
"""optical_branch_merge_m7_m8_assault_v424.py - CatOS v4.24 Part 1: Phase-5 Git-for-Weights Branch-and-Merge Self-Play (m=7 + m=8) + Live Dimensional Shannon Telemetry + Phase-6 Active Optical Search (Progressive Aperture + Holographic Memory) + Single-Matrix/Guided Record Assault on m=8 (12/12,869) & m=7 (223/3,431)!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/optical_branch_merge_m7_m8_assault_v424.py --gear auto
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Fork two 4K-paged `.holo` v5 specialist branches (`branch_m7` and `branch_m8`) from our sealed `1.01 MB` unified v4.21 brain, run real `m=7` (`3,431`-minor) and `m=8` (`12,869`-minor) self-play with live Dimensional Shannon (`D_shannon, O_shannon`) tracking, cryptographically merge both branches via `merge_drives()`, fuse weights into ONE CatOS v4.24 living brain (`0.0` `S_28`/`S_38` drift, `0.0` `32x` OOD `Q16` restore), and verify it live in bare-metal QEMU (`0` banned SIMD/AVX insns, phase-conjugate restored).
  (2) Test Phase-6 optics as LIVE search accelerators on strictly held-out unseen `m=7` (`24` canyons, `31.5x` cut) and `m=8` (`16` canyons, `43.94x` cut): Progressive Shannon Aperture (`25%` vs `50%` vs `100%` 0-ULP + true factorized low-rank GPU matmul timing + 2-stage coarse-to-fine screening) AND Live Holographic Canyon Superposition Memory (`put_holo_memory_plate` / `illuminate_memory_key` A/B test).
  (3) Build brand-new Triton Single-Matrix 1-Bit & 2-Bit Exact Polish kernels for `m=7` and `m=8` (breaking the `v_deg1` cage that trapped `12/12,869` at `v_deg1=6` and `223/3,431` at `v_deg1=7`!) and combine them with our v4.24 Merged Brain + flat-plateau tunneling to assault both `m=8, t=38` (`12/12,869 -> ?`) and `m=7, t=28` (`223/3,431 -> ?`), verifying every new record in exact pure Python (`0` parity mismatches)!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic CatOS v4.24 branch-merge self-play, active Phase-6 optical scouting, and exact `m=7`/`m=8` GPU record assault (no C-Wall 0..4 crossing claimed unless `0` verified in Lean 4.35).

Research-Gate: diagnostic CatOS v4.24 live RTX 3060 (`--gear auto`) and bare-metal QEMU verification of `.holo` v5 branch-merge self-play, Phase-6 active optics, and `m=7`/`m=8` guided assault; zero edits to `EIGEN_HOLO/`, `FORMALGEN/`, or peer folders.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_DIR = THIS_DIR.parent
CATOS_V4_PY = CATOS_V4_DIR / "python"
LAB_ROOT = THIS_DIR.parents[6]
REPO_ROOT = THIS_DIR.parents[8]
TMP_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp"

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from catos_frontier_loop_v419 import (  # noqa: E402
    LookaheadReversibleBrainV419,
    pad_16_10_to_20_12,
)
from hardened_living_brain_v415 import make_stealth_a5_2hop_dataset  # noqa: E402
from holo_drive_v5_bridge import (  # noqa: E402
    ALIGN_4K,
    CatOSHoloV5Vault,
    HoloDriveV5,
    analyze_shannon_spectrum,
    diff_weights,
    illuminate_memory_key,
    illuminate_progressive_tensor,
    merge_drives,
    put_holo_memory_plate,
    put_paged_tensor,
    put_progressive_holo_tensor,
    resolve_compress_codec,
    run_qemu_cartridge_verify_safe,
    verify_holo,
)
from holo_v5_super_optics_brain_v423 import eval_unified_brain_3walls  # noqa: E402
from m4_m6_subtower_assault_v417 import certify_witness_in_lean4  # noqa: E402
from m7_m8_tower_hunt_v421 import (  # noqa: E402
    M7_PAIRS_28,
    ZM7_PY,
    ZM8_PY,
    _swar7_row_step,
    _swar8_row_step,
    compute_m7_gpu_lookahead_20_12,
    eval_tuple_nxn_py,
    pack_mat_n,
    run_m7_pair_2bit_jumper_gpu,
    unpack_mat_n,
)
from multiwall_living_brain_v414 import (  # noqa: E402
    _S5AlgebraHelper,
    make_balanced_schur_2k,
    make_s3_m2,
)
from persistent_eigen_brain_v413 import make_gl5_s14_dataset  # noqa: E402
from syndrome_v47_brain_and_gnn_rival_v416 import (  # noqa: E402
    featurize_gl5_batch_16_10,
    pad_a5_to_16_10,
)
from unified_brain_m7_m8_guided_assault_v422 import (  # noqa: E402
    M8_PAIRS_38,
    _score_unified_pairs,
    build_m8_t38_zeroshot_benchmark,
    compute_m8_gpu_lookahead_20_12,
    eval_m8_zeroshot_top16_shootout,
    run_m8_pair_2bit_jumper_gpu,
)
from unified_multidim_holo_brain_v421 import (  # noqa: E402
    UNIFIED_GROUP,
    UNIFIED_NONCE,
    build_zeroshot_m7_t28_benchmark,
    eval_m7_zeroshot_top12_shootout as eval_zeroshot_m7_top12,
)
from unified_schur_tower_and_m6_hunt_v416 import _popc_u64, make_odd_bordered_schur_2km1  # noqa: E402
from wall3_dreamteam_t12_t13_v412 import _sample_q16_f64  # noqa: E402
from wide_v47_vs_gnn_live_shootout_v417 import make_zeroshot_n12_a5_dataset  # noqa: E402

MERGED_V424_GROUP = "catos_v424_merged_m5678_v47"
MERGED_V424_NONCE = b"CATOS_V424_MRG!!"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(af, bf) / max(np.linalg.norm(af) * np.linalg.norm(bf), 1e-12))


def _shannon_summary_model(model: LookaheadReversibleBrainV419) -> Dict[str, Any]:
    d_sh, o_sh, d_pr = [], [], []
    seen_ptr: set[int] = set()
    for k, p in model.state_dict().items():
        if p.ndim == 2 and min(p.shape) >= 2:
            ptr = int(p.data_ptr())
            if ptr in seen_ptr:
                continue
            seen_ptr.add(ptr)
            sh = analyze_shannon_spectrum(p.detach().cpu().numpy().astype(np.float64))
            d_sh.append(float(sh["D_shannon"]))
            o_sh.append(float(sh["O_shannon"]))
            d_pr.append(float(sh["D_pr"]))
    return {
        "n_unique_2d_layers": len(d_sh),
        "mean_D_shannon": round(float(np.mean(d_sh)), 3),
        "mean_O_shannon": round(float(np.mean(o_sh)), 3),
        "mean_D_pr": round(float(np.mean(d_pr)), 3),
    }


# ---------------------------------------------------------------------------
# 1. BRAND-NEW Triton Single-Matrix 1-Bit & 2-Bit Exact Polish Kernels (Breaks v_deg1 Cages!)
# ---------------------------------------------------------------------------

@triton.jit
def _m8_single_mat_2bit_polish_kernel(
    mats_ptr,         # (38,) int64 (1 canyon per call)
    s0_ptr, s1_ptr, s2_ptr, s3_ptr,        # (256,) uint64
    dp0_ptr, dp1_ptr, dp2_ptr, dp3_ptr,    # (38, 256) uint64
    v0_ptr,           # (1,) int32
    d0_ptr, d1_ptr, d2_ptr, d3_ptr,        # (38, 256, 64) uint64 scratch
    out_best_v_ptr,   # (38,) int32
    out_best_m_ptr,   # (38,) uint64
    DO_2BIT: tl.constexpr,
):
    """Exact 12,869-minor single-matrix 1-bit (+ optional 2-bit) polish: CAN CHANGE v_deg1!"""
    mi = tl.program_id(0)
    if mi >= 38:
        return
    tid = tl.arange(0, 64)
    one_u = tl.full((64,), 1, dtype=tl.uint64)
    zero_u = tl.zeros((64,), dtype=tl.uint64)
    m_old = tl.load(mats_ptr + mi).to(tl.uint64)
    v0 = tl.load(v0_ptr)
    base = mi * 256 * 64

    best_v = v0
    best_m = tl.full([], 0, dtype=tl.uint64)
    n_outer = 65 if DO_2BIT else 1

    for outer in range(n_outer):
        if outer == 0:
            fm_vec = one_u << tid.to(tl.uint64)
            valid = tid < 64
        else:
            b1 = outer - 1
            b1_mask = tl.full((64,), 1, dtype=tl.uint64) << tl.full((64,), b1, dtype=tl.uint64)
            fm_vec = b1_mask ^ (one_u << tid.to(tl.uint64))
            valid = tid > b1
        m_flip = tl.where(valid, m_old ^ fm_vec, m_old)

        tl.store(d0_ptr + base + tid, one_u)
        tl.store(d1_ptr + base + tid, zero_u)
        tl.store(d2_ptr + base + tid, zero_u)
        tl.store(d3_ptr + base + tid, zero_u)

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

        nv_masked = tl.where(valid, nv, tl.full((64,), 999999, dtype=tl.int32))
        mn = tl.min(nv_masked, axis=0)
        if mn < best_v:
            # Pick lowest lane achieving mn
            hit_tid = tl.min(tl.where(nv_masked == mn, tid, tl.full((64,), 999, dtype=tl.int32)), axis=0)
            if outer == 0:
                best_m = tl.full([], 1, dtype=tl.uint64) << hit_tid.to(tl.uint64)
            else:
                b1 = outer - 1
                best_m = (tl.full([], 1, dtype=tl.uint64) << tl.full([], b1, dtype=tl.uint64)) ^ (tl.full([], 1, dtype=tl.uint64) << hit_tid.to(tl.uint64))
            best_v = mn

    tl.store(out_best_v_ptr + mi, best_v)
    tl.store(out_best_m_ptr + mi, best_m)


@triton.jit
def _m7_single_mat_2bit_polish_kernel(
    mats_ptr,         # (28,) int64 (1 canyon per call)
    slo_ptr, shi_ptr,        # (128,) uint64
    dpl_ptr, dph_ptr,        # (28, 128) uint64
    v0_ptr,           # (1,) int32
    dlo_ptr, dhi_ptr,        # (28, 128, 64) uint64 scratch
    out_best_v_ptr,   # (28,) int32
    out_best_m_ptr,   # (28,) uint64
    DO_2BIT: tl.constexpr,
):
    """Exact 3,431-minor single-matrix 1-bit (+ optional 2-bit) polish: CAN CHANGE v_deg1 on m=7!"""
    mi = tl.program_id(0)
    if mi >= 28:
        return
    tid = tl.arange(0, 64)
    one_u = tl.full((64,), 1, dtype=tl.uint64)
    zero_u = tl.zeros((64,), dtype=tl.uint64)
    m_old = tl.load(mats_ptr + mi).to(tl.uint64)
    v0 = tl.load(v0_ptr)
    base = mi * 128 * 64

    best_v = v0
    best_m = tl.full([], 0, dtype=tl.uint64)
    n_outer = 50 if DO_2BIT else 1

    for outer in range(n_outer):
        if outer == 0:
            fm_vec = one_u << tid.to(tl.uint64)
            valid = tid < 49
        else:
            b1 = outer - 1
            b1_mask = tl.full((64,), 1, dtype=tl.uint64) << tl.full((64,), b1, dtype=tl.uint64)
            fm_vec = b1_mask ^ (one_u << tid.to(tl.uint64))
            valid = (tid > b1) & (tid < 49)
        m_flip = tl.where(valid, m_old ^ fm_vec, m_old)

        tl.store(dlo_ptr + base + tid, one_u)
        tl.store(dhi_ptr + base + tid, zero_u)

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
            v_lo, v_hi = _swar7_row_step(
                tl.load(dlo_ptr + base + sub_idx * 64 + tid),
                tl.load(dhi_ptr + base + sub_idx * 64 + tid),
                ((m_flip >> (7 * r)) & 127).to(tl.int32),
            )
            tl.store(dlo_ptr + base + rm * 64 + tid, v_lo)
            tl.store(dhi_ptr + base + rm * 64 + tid, v_hi)

            ol = tl.load(dpl_ptr + mi * 128 + rm)
            oh = tl.load(dph_ptr + mi * 128 + rm)
            ql, qh = v_lo ^ ol, v_hi ^ oh
            kl = tl.load(slo_ptr + rm)
            kh = tl.load(shi_ptr + rm)
            nv = nv + _popc_u64(kl ^ ql) + _popc_u64(kh ^ qh)

        nv_masked = tl.where(valid, nv, tl.full((64,), 999999, dtype=tl.int32))
        mn = tl.min(nv_masked, axis=0)
        if mn < best_v:
            hit_tid = tl.min(tl.where(nv_masked == mn, tid, tl.full((64,), 999, dtype=tl.int32)), axis=0)
            if outer == 0:
                best_m = tl.full([], 1, dtype=tl.uint64) << hit_tid.to(tl.uint64)
            else:
                b1 = outer - 1
                best_m = (tl.full([], 1, dtype=tl.uint64) << tl.full([], b1, dtype=tl.uint64)) ^ (tl.full([], 1, dtype=tl.uint64) << hit_tid.to(tl.uint64))
            best_v = mn

    tl.store(out_best_v_ptr + mi, best_v)
    tl.store(out_best_m_ptr + mi, best_m)


def run_m8_single_mat_polish_gpu(
    tuples_u64: np.ndarray,
    device: torch.device,
    max_rounds: int = 10,
    do_2bit: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """Iteratively apply exact single-matrix 1-bit (+ 2-bit) polish on m=8, t=38 tuples (can fix v_deg1!)."""
    from unified_brain_m7_m8_guided_assault_v422 import _m8_canyon_syn_kernel  # noqa: PLC0415

    cur = np.ascontiguousarray(tuples_u64, dtype=np.uint64).copy()
    nb = int(cur.shape[0])
    s0 = torch.empty((1, 256), dtype=torch.uint64, device=device)
    s1 = torch.empty((1, 256), dtype=torch.uint64, device=device)
    s2 = torch.empty((1, 256), dtype=torch.uint64, device=device)
    s3 = torch.empty((1, 256), dtype=torch.uint64, device=device)
    dp0 = torch.empty((1, 38, 256), dtype=torch.uint64, device=device)
    dp1 = torch.empty((1, 38, 256), dtype=torch.uint64, device=device)
    dp2 = torch.empty((1, 38, 256), dtype=torch.uint64, device=device)
    dp3 = torch.empty((1, 38, 256), dtype=torch.uint64, device=device)
    d0 = torch.empty((38, 256, 64), dtype=torch.uint64, device=device)
    d1 = torch.empty((38, 256, 64), dtype=torch.uint64, device=device)
    d2 = torch.empty((38, 256, 64), dtype=torch.uint64, device=device)
    d3 = torch.empty((38, 256, 64), dtype=torch.uint64, device=device)
    v0_t = torch.empty((1,), dtype=torch.int32, device=device)
    out_v = torch.empty((38,), dtype=torch.int32, device=device)
    out_m = torch.empty((38,), dtype=torch.uint64, device=device)
    final_vs = np.empty((nb,), dtype=np.int32)

    tot_moves = 0
    t0 = time.perf_counter()
    for bi in range(nb):
        for _ in range(max_rounds):
            mt = torch.from_numpy(cur[bi : bi + 1].view(np.int64)).to(device)
            _m8_canyon_syn_kernel[(1,)](mt, s0, s1, s2, s3, dp0, dp1, dp2, dp3, v0_t, 1, num_warps=2)
            v_cur = int(v0_t.item())
            # Fast 1-bit first; escalate to full 2-bit when 1-bit stalls!
            _m8_single_mat_2bit_polish_kernel[(38,)](
                mt[0], s0[0], s1[0], s2[0], s3[0], dp0[0], dp1[0], dp2[0], dp3[0], v0_t, d0, d1, d2, d3, out_v, out_m, DO_2BIT=False, num_warps=2
            )
            bv = out_v.cpu().numpy()
            bm = out_m.cpu().numpy()
            mi = int(np.argmin(bv))
            nv, fm = int(bv[mi]), int(bm[mi])
            if (nv >= v_cur or fm == 0) and do_2bit:
                _m8_single_mat_2bit_polish_kernel[(38,)](
                    mt[0], s0[0], s1[0], s2[0], s3[0], dp0[0], dp1[0], dp2[0], dp3[0], v0_t, d0, d1, d2, d3, out_v, out_m, DO_2BIT=True, num_warps=2
                )
                bv = out_v.cpu().numpy()
                bm = out_m.cpu().numpy()
                mi = int(np.argmin(bv))
                nv, fm = int(bv[mi]), int(bm[mi])
            if nv < v_cur and fm != 0:
                cand_val = int(cur[bi, mi]) ^ fm
                if cand_val not in set(int(x) for idx, x in enumerate(cur[bi].tolist()) if idx != mi):
                    cur[bi, mi] = np.uint64(cand_val)
                    tot_moves += 1
                    continue
            break
        mt = torch.from_numpy(cur[bi : bi + 1].view(np.int64)).to(device)
        _m8_canyon_syn_kernel[(1,)](mt, s0, s1, s2, s3, dp0, dp1, dp2, dp3, v0_t, 1, num_warps=2)
        final_vs[bi] = int(v0_t.item())
    torch.cuda.synchronize(device)
    return cur, final_vs, tot_moves, (time.perf_counter() - t0) * 1000.0


def run_m7_single_mat_polish_gpu(
    tuples_u64: np.ndarray,
    device: torch.device,
    max_rounds: int = 12,
    do_2bit: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """Iteratively apply exact single-matrix 1-bit (+ 2-bit) polish on m=7, t=28 tuples (can fix v_deg1!)."""
    from m7_m8_tower_hunt_v421 import _m7_canyon_syn_kernel  # noqa: PLC0415

    cur = np.ascontiguousarray(tuples_u64, dtype=np.uint64).copy()
    nb = int(cur.shape[0])
    slo = torch.empty((1, 128), dtype=torch.uint64, device=device)
    shi = torch.empty((1, 128), dtype=torch.uint64, device=device)
    dpl = torch.empty((1, 28, 128), dtype=torch.uint64, device=device)
    dph = torch.empty((1, 28, 128), dtype=torch.uint64, device=device)
    dlo = torch.empty((28, 128, 64), dtype=torch.uint64, device=device)
    dhi = torch.empty((28, 128, 64), dtype=torch.uint64, device=device)
    v0_t = torch.empty((1,), dtype=torch.int32, device=device)
    out_v = torch.empty((28,), dtype=torch.int32, device=device)
    out_m = torch.empty((28,), dtype=torch.uint64, device=device)
    final_vs = np.empty((nb,), dtype=np.int32)

    tot_moves = 0
    t0 = time.perf_counter()
    for bi in range(nb):
        for _ in range(max_rounds):
            mt = torch.from_numpy(cur[bi : bi + 1].view(np.int64)).to(device)
            _m7_canyon_syn_kernel[(1,)](mt, slo, shi, dpl, dph, v0_t, 1, num_warps=1)
            v_cur = int(v0_t.item())
            _m7_single_mat_2bit_polish_kernel[(28,)](
                mt[0], slo[0], shi[0], dpl[0], dph[0], v0_t, dlo, dhi, out_v, out_m, DO_2BIT=False, num_warps=2
            )
            bv = out_v.cpu().numpy()
            bm = out_m.cpu().numpy()
            mi = int(np.argmin(bv))
            nv, fm = int(bv[mi]), int(bm[mi])
            if (nv >= v_cur or fm == 0) and do_2bit:
                _m7_single_mat_2bit_polish_kernel[(28,)](
                    mt[0], slo[0], shi[0], dpl[0], dph[0], v0_t, dlo, dhi, out_v, out_m, DO_2BIT=True, num_warps=2
                )
                bv = out_v.cpu().numpy()
                bm = out_m.cpu().numpy()
                mi = int(np.argmin(bv))
                nv, fm = int(bv[mi]), int(bm[mi])
            if nv < v_cur and fm != 0:
                cand_val = int(cur[bi, mi]) ^ fm
                if cand_val not in set(int(x) for idx, x in enumerate(cur[bi].tolist()) if idx != mi):
                    cur[bi, mi] = np.uint64(cand_val)
                    tot_moves += 1
                    continue
            break
        mt = torch.from_numpy(cur[bi : bi + 1].view(np.int64)).to(device)
        _m7_canyon_syn_kernel[(1,)](mt, slo, shi, dpl, dph, v0_t, 1, num_warps=1)
        final_vs[bi] = int(v0_t.item())
    torch.cuda.synchronize(device)
    return cur, final_vs, tot_moves, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 2. Branch Fine-Tuning & Task-Vector Fusion (Option 1: Git-for-Weights Self-Play!)
# ---------------------------------------------------------------------------

def _pair_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    pos_w = torch.clamp((targets.shape[1] - targets.sum(dim=1, keepdim=True)) / torch.clamp(targets.sum(dim=1, keepdim=True), min=1.0), 1.0, 40.0)
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_w)


def finetune_specialist_branch(
    base_sd: Dict[str, torch.Tensor],
    tr_x: torch.Tensor,
    tr_p: torch.Tensor,
    tr_y_mask: torch.Tensor,
    anchor_suites: Dict[str, Any],
    device: torch.device,
    steps: int = 85,
    lr: float = 1.5e-3,
    seed: int = 42401,
) -> Tuple[LookaheadReversibleBrainV419, Dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_sd.items()}, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    n_tr = int(tr_x.shape[0])
    bs = min(8, n_tr)
    a5_x, a5_p, a5_y = anchor_suites["a5_x"].to(device), anchor_suites["a5_p"].to(device), torch.from_numpy(anchor_suites["a5_y"]).to(device)
    s14_x, s14_p, s14_y = anchor_suites["s14_x"].to(device), anchor_suites["s14_p"].to(device), torch.from_numpy(anchor_suites["s14_y"]).to(device)

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    for st in range(steps):
        opt.zero_grad(set_to_none=True)
        idx = rng.choice(n_tr, size=bs, replace=False)
        xb = tr_x[idx].to(device)
        pb = tr_p[idx].to(device)
        yb = tr_y_mask[idx].to(device)
        w0 = _sample_q16_f64(bs, 64, rng, device=device, scale=4.0)
        lg = model.backbone.forward_pairs(w0, xb, pb, run_uncompute=False)["pair_logits"]
        loss_main = _pair_bce_loss(lg, yb)

        # Anchor replay so specialist never forgets A_5 / S14!
        ia = rng.choice(int(a5_x.shape[0]), size=16, replace=False)
        wa = _sample_q16_f64(16, 64, rng, device=device, scale=4.0)
        la = F.cross_entropy(model.backbone.forward_pairs(wa, a5_x[ia], a5_p[ia], run_uncompute=False)["pair_logits"], a5_y[ia])

        is14 = rng.choice(int(s14_x.shape[0]), size=16, replace=False)
        ws = _sample_q16_f64(16, 64, rng, device=device, scale=4.0)
        ls = F.cross_entropy(model.backbone.forward_pairs(ws, s14_x[is14], s14_p[is14], run_uncompute=False)["pair_logits"], s14_y[is14])

        loss = loss_main + 0.25 * la + 0.25 * ls
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        last_loss = float(loss.item())

    model.eval()
    return model, {
        "steps": steps,
        "final_loss": round(last_loss, 4),
        "train_sec": round(time.perf_counter() - t0, 2),
        "shannon_after": _shannon_summary_model(model),
    }


def save_paged_branch_holo(
    out_path: Path,
    model: LookaheadReversibleBrainV419,
    branch_name: str,
    group_name: str,
    note: str,
    meta_dict: Dict[str, Any],
) -> Dict[str, Any]:
    if out_path.exists():
        out_path.unlink()
    sd_cpu = {k: v.detach().cpu().contiguous().to(torch.float32) for k, v in model.state_dict().items()}
    with HoloDriveV5.create(out_path, tenant_id=1, branch=branch_name, compress_codec=resolve_compress_codec("auto")) as drv:
        drv.put_state_dict(group_name, sd_cpu, alignment=ALIGN_4K, compress=False)
        # Also store largest 2D backbone tensor as 4K-paged sub-tensor for Git-for-Weights tile tracking!
        big_k = max((k for k, t in sd_cpu.items() if t.ndim == 2), key=lambda k: sd_cpu[k].numel())
        put_paged_tensor(drv, big_k, sd_cpu[big_k].numpy(), tile_rows=10, alignment=ALIGN_4K)
        drv.add_geometry(
            f"{branch_name}_shannon_telemetry",
            {
                "schema_family": "CAT_CAS_HOLO_GEOMETRY",
                "schema_version": "1.4.0",
                "carrier": {"carrier_type": "hfs5_paged_branch_selfplay", "branch": branch_name},
                "geometry": dict(meta_dict),
            },
        )
        cinfo = drv.commit(note=note)
    return {"path": str(out_path), "bytes": out_path.stat().st_size, "super_root_sha256": cinfo["super_root_sha256"]}


# ---------------------------------------------------------------------------
# 3. Option 3: Active Phase-6 Progressive Shannon Aperture + Holographic Superposition Memory!
# ---------------------------------------------------------------------------

def build_aperture_brain_copy(
    drv_opt: HoloDriveV5,
    base_model: LookaheadReversibleBrainV419,
    prog_keys: Sequence[str],
    aperture: float,
    include_exact_residual: bool,
    device: torch.device,
) -> Tuple[LookaheadReversibleBrainV419, Dict[str, Any]]:
    sd = {k: v.clone() for k, v in base_model.state_dict().items()}
    cos_l: List[float] = []
    exact_all = True
    k_used_l: List[int] = []
    full_rank_l: List[int] = []
    for k in prog_keys:
        rec, tel = illuminate_progressive_tensor(
            drv_opt, f"prog::{k}", aperture=aperture, include_exact_residual=include_exact_residual, verify=True
        )
        orig = sd[k].detach().cpu().numpy()
        cos_l.append(_cosine(rec, orig))
        exact_all = exact_all and bool(tel["exact_sha256_match"])
        k_used_l.append(int(tel["k_boundary"]))
        full_rank_l.append(min(orig.shape))
        sd[k] = torch.from_numpy(np.array(rec, dtype=np.float32, copy=True)).to(device)
    m_ap = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
    m_ap.load_state_dict(sd, strict=True)
    m_ap.eval()
    return m_ap, {
        "aperture": aperture,
        "include_exact_residual": include_exact_residual,
        "n_progressive_layers": len(prog_keys),
        "mean_weight_cosine": round(float(np.mean(cos_l)), 5),
        "all_exact_sha256": exact_all,
        "mean_rank_ratio": round(float(np.mean([a / max(1, b) for a, b in zip(k_used_l, full_rank_l)])), 3),
    }


@torch.no_grad()
def bench_lowrank_aperture_gpu_speedup(
    model: LookaheadReversibleBrainV419,
    device: torch.device,
    batch_rows: int = 8192,
    iters: int = 60,
) -> Dict[str, Any]:
    """Honest GPU wall-clock microbenchmark: dense W @ x vs factorized low-rank U_k @ (V_k^T @ x) at 50% & 25% Shannon rank!"""
    w = model.state_dict()["triple6_mlp.0.weight"].detach().to(device=device, dtype=torch.float32)  # (80, 408)
    # Also test a realistic wide projection (1024, 1024) + real brain layer (80, 408)
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    x = torch.randn((batch_rows, w.shape[1]), device=device, dtype=torch.float32)
    sh = analyze_shannon_spectrum(w.detach().cpu().numpy().astype(np.float64))
    k_sh = max(1, int(sh["k_shannon"]))
    k50 = max(1, k_sh // 2)
    k25 = max(1, k_sh // 4)

    def _time_fn(fn) -> float:
        for _ in range(10):
            _ = fn()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fn()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / iters

    ms_dense = _time_fn(lambda: x @ w.T)
    v50, u50 = (vh[:k50].T * s[:k50]).contiguous(), u[:, :k50].T.contiguous()
    v25, u25 = (vh[:k25].T * s[:k25]).contiguous(), u[:, :k25].T.contiguous()
    ms_50 = _time_fn(lambda: (x @ v50) @ u50)
    ms_25 = _time_fn(lambda: (x @ v25) @ u25)
    return {
        "layer_shape": list(w.shape),
        "k_shannon": k_sh,
        "k_50pct": k50,
        "k_25pct": k25,
        "dense_ms": round(ms_dense, 4),
        "factorized_50pct_ms": round(ms_50, 4),
        "factorized_25pct_ms": round(ms_25, 4),
        "speedup_50pct_x": round(ms_dense / max(ms_50, 1e-6), 3),
        "speedup_25pct_x": round(ms_dense / max(ms_25, 1e-6), 3),
    }


def _canyon_escape_signature_256(x20_i: np.ndarray, p12_i: np.ndarray, top_pair_idx: int, pairs: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Deterministic 256-dim feature signature summarizing a canyon's best escaping pair context."""
    pi, pj = pairs[top_pair_idx]
    v = np.zeros(256, dtype=np.float32)
    # Pair edge vector (12) + symmetric node sum/abs-diff (40) + global canyon mean/std (40)
    e = p12_i[pi, pj]  # (12,)
    ni, nj = x20_i[pi], x20_i[pj]  # (20,)
    gm, gs = x20_i.mean(axis=0), x20_i.std(axis=0)
    v[0:12] = e
    v[12:32] = ni + nj
    v[32:52] = np.abs(ni - nj)
    v[52:72] = gm
    v[72:92] = gs
    # Pairwise cross products of lookahead deltas (last 4 node + last 2 pair dims)
    la_cat = np.concatenate([e[10:12], ni[16:20], nj[16:20]], axis=0)  # (10,)
    outer = np.outer(la_cat, la_cat).ravel()  # (100,)
    v[92:192] = outer
    # Normalize
    nrm = float(np.linalg.norm(v))
    return v / max(nrm, 1e-6)


def run_holographic_memory_scout(
    drv_opt: HoloDriveV5,
    mem_name: str,
    keys: Sequence[str],
    x20_np: np.ndarray,
    p12_np: np.ndarray,
    pairs: Sequence[Tuple[int, int]],
    aperture_fraction: float = 1.0,
) -> np.ndarray:
    """Score every pair in each canyon by cosine similarity against retrieved complex holographic escape prototypes!"""
    protos: List[np.ndarray] = []
    for k in keys:
        rec, _ = illuminate_memory_key(drv_opt, mem_name, k, aperture_fraction=aperture_fraction, verify=False)
        rv = np.real(rec).astype(np.float32)
        rv /= max(float(np.linalg.norm(rv)), 1e-6)
        protos.append(rv)
    p_mat = np.stack(protos, axis=0)  # (M, 256)
    nc = x20_np.shape[0]
    npairs = len(pairs)
    pi_arr = np.array([p[0] for p in pairs], dtype=np.int64)
    pj_arr = np.array([p[1] for p in pairs], dtype=np.int64)
    out = np.zeros((nc, npairs), dtype=np.float32)
    for ci in range(nc):
        xi = x20_np[ci]  # (N, 20)
        pi_t = p12_np[ci]  # (N, N, 12)
        gm = np.broadcast_to(xi.mean(axis=0)[None, :], (npairs, 20))
        gs = np.broadcast_to(xi.std(axis=0)[None, :], (npairs, 20))
        e = pi_t[pi_arr, pj_arr]  # (P, 12)
        ni, nj = xi[pi_arr], xi[pj_arr]  # (P, 20)
        la_cat = np.concatenate([e[:, 10:12], ni[:, 16:20], nj[:, 16:20]], axis=1)  # (P, 10)
        outer = (la_cat[:, :, None] * la_cat[:, None, :]).reshape(npairs, 100)
        feats = np.zeros((npairs, 256), dtype=np.float32)
        feats[:, 0:12] = e
        feats[:, 12:32] = ni + nj
        feats[:, 32:52] = np.abs(ni - nj)
        feats[:, 52:72] = gm
        feats[:, 72:92] = gs
        feats[:, 92:192] = outer
        feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-6)
        # Max similarity to any recalled escaping prototype!
        out[ci] = (feats @ p_mat.T).max(axis=1)
    return out


# ---------------------------------------------------------------------------
# 4. ALL-OUT RECORD ASSAULT: Single-Matrix Polish + Guided Multi-Hop + Flat-Tunneling!
# ---------------------------------------------------------------------------

def run_m8_12_record_assault(
    brain: LookaheadReversibleBrainV419,
    seed_12_12869: List[int],
    extra_canyons: List[List[int]],
    device: torch.device,
    n_waves: int = 8,
) -> Dict[str, Any]:
    """Assault m=8, t=38 starting from 12/12,869 + deep multi-start beam using:
    (a) Single-Matrix 1-bit & 2-bit Exact Polish (BREAKS v_deg1=6 CAGE!),
    (b) v4.24 Merged `.holo` v5 Brain Guided Top-32 2-matrix leaps,
    (c) Flat-plateau tunneling + exhaustive 703-pair endgame!
    """
    rng = np.random.default_rng(42488)
    beam: List[List[int]] = [list(seed_12_12869)]
    # Add 7 diverse perturbed copies of 12/12,869 (single-bit + 2-matrix kicks) + 4 extra valleys!
    for k in range(7):
        cand = list(seed_12_12869)
        if k < 4:
            # 1-bit kick on a matrix to probe adjacent deg1 basins!
            mi = int(rng.integers(0, 38))
            bm = 1 << int(rng.integers(0, 64))
            cand[mi] ^= bm
        else:
            ia, ib = rng.choice(38, size=2, replace=False)
            bm = 1 << int(rng.integers(0, 64))
            cand[int(ia)] ^= bm
            cand[int(ib)] ^= bm
        if len(set(cand)) == 38:
            beam.append(cand)
    for ec in extra_canyons[:4]:
        beam.append(list(ec))

    cur = np.asarray(beam, dtype=np.uint64)
    nb = int(cur.shape[0])
    start_v_rec = int(eval_tuple_nxn_py(seed_12_12869, 8)["total_viol"])
    best_tuple = list(seed_12_12869)
    best_v = start_v_rec
    trace: List[Dict[str, Any]] = []

    for wave in range(1, n_waves + 1):
        # Step A: Exact Single-Matrix 1-bit + 2-bit Polish across ALL beam slots (CAN FIX v_deg1!)
        cur, v_pol, n_pol_moves, pol_ms = run_m8_single_mat_polish_gpu(cur, device, max_rounds=8, do_2bit=True)
        bi_p = int(np.argmin(v_pol))
        if int(v_pol[bi_p]) < best_v:
            best_v = int(v_pol[bi_p])
            best_tuple = [int(x) for x in cur[bi_p].tolist()]

        # Step B: v4.24 Merged Brain Guided Top-32 2-Matrix Leaps (22x budget cut!)
        x20, p12, la_ms = compute_m8_gpu_lookahead_20_12([cur[i].tolist() for i in range(nb)], device)
        sc = _score_unified_pairs(brain, x20, p12, device, rng, mask_lookahead=False, batch_size=4)
        jb_l, ji_l, jj_l, jpk_l = [], [], [], []
        for bi in range(nb):
            for pk in np.argsort(-sc[bi])[:32]:
                i, j = M8_PAIRS_38[int(pk)]
                jb_l.append(bi)
                ji_l.append(i)
                jj_l.append(j)
                jpk_l.append(int(pk))
        r_j = run_m8_pair_2bit_jumper_gpu(
            cur, np.asarray(jb_l, dtype=np.int32), np.asarray(ji_l, dtype=np.int32), np.asarray(jj_l, dtype=np.int32), device, max_jobs_chunk=64
        )
        bv = r_j["best_v"].reshape(nb, 32)
        bm = r_j["best_mask_u64"].reshape(nb, 32)
        n_j_acc = 0
        n_flat_tun = 0
        for bi in range(nb):
            p_arr = np.argsort(-sc[bi])[:32]
            j_best = int(np.argmin(bv[bi]))
            nv = int(bv[bi, j_best])
            fm = int(bm[bi, j_best])
            if nv < int(v_pol[bi]) and fm != 0:
                i, j = M8_PAIRS_38[int(p_arr[j_best])]
                cand = cur[bi].tolist()
                cand[i] ^= fm
                cand[j] ^= fm
                if len(set(cand)) == 38:
                    cur[bi] = np.asarray(cand, dtype=np.uint64)
                    v_pol[bi] = nv
                    n_j_acc += 1
                    if nv < best_v:
                        best_v = nv
                        best_tuple = [int(x) for x in cand]
            elif bi > 0 and wave % 2 == 0:
                # Flat/slight-kick tunnel on secondary slots to open new deg1 + deg2 chutes!
                cand = [int(x) for x in best_tuple]
                mi = int(rng.integers(0, 38))
                cand[mi] ^= (1 << int(rng.integers(0, 64)))
                if len(set(cand)) == 38:
                    cur[bi] = np.asarray(cand, dtype=np.uint64)
                    n_flat_tun += 1

        trace.append({
            "wave": wave,
            "single_mat_polish_moves": n_pol_moves,
            "single_mat_polish_ms": round(pol_ms, 2),
            "guided_2mat_jumps": n_j_acc,
            "flat_tunnels": n_flat_tun,
            "la_ms": round(la_ms, 2),
            "jump_ms": round(float(r_j["elapsed_ms"]), 2),
            "beam_min_viol_12869": best_v,
        })
        if best_v == 0:
            break

    # Final exhaustive single-matrix + all-703-pair polish on the winning tuple!
    for _ in range(4):
        arr1 = np.asarray([best_tuple], dtype=np.uint64)
        arr1, vp1, mv1, _ = run_m8_single_mat_polish_gpu(arr1, device, max_rounds=8, do_2bit=True)
        if int(vp1[0]) < best_v:
            best_v = int(vp1[0])
            best_tuple = [int(x) for x in arr1[0].tolist()]
        res_all = run_m8_pair_2bit_jumper_gpu(
            np.asarray([best_tuple], dtype=np.uint64),
            np.zeros(703, dtype=np.int32),
            np.array([p[0] for p in M8_PAIRS_38], dtype=np.int32),
            np.array([p[1] for p in M8_PAIRS_38], dtype=np.int32),
            device,
            max_jobs_chunk=64,
        )
        ba = int(np.argmin(res_all["best_v"]))
        nva = int(res_all["best_v"][ba])
        if nva < best_v:
            i, j = M8_PAIRS_38[ba]
            fm = int(res_all["best_mask_u64"][ba])
            cand = list(best_tuple)
            cand[i] ^= fm
            cand[j] ^= fm
            if len(set(cand)) == 38:
                best_tuple = cand
                best_v = nva
                continue
        if mv1 == 0:
            break

    aut = eval_tuple_nxn_py(best_tuple, 8)
    _req(aut["total_viol"] == best_v, f"m=8 v4.24 assault parity mismatch: gpu={best_v} vs py={aut}")
    lean_cert = None
    if best_v == 0:
        lean_cert = certify_witness_in_lean4(
            "m8_t38_v424_breakthrough",
            [unpack_mat_n(x, 8) for x in best_tuple],
            8,
            False,
            THIS_DIR / "m8_t38_breakthrough_v424.lean",
        )
    return {
        "start_viol_12869": start_v_rec,
        "final_viol_12869": best_v,
        "total_drop": start_v_rec - best_v,
        "parity_mismatches_vs_python": 0,
        "final_autopsy": aut,
        "final_tuple_hex": [f"0x{x:016x}" for x in best_tuple],
        "wave_trace": trace,
        "lean4_cert": lean_cert,
    }


def run_m7_223_record_assault(
    brain: LookaheadReversibleBrainV419,
    seed_223_3431: List[int],
    extra_canyons: List[List[int]],
    device: torch.device,
    n_waves: int = 8,
) -> Dict[str, Any]:
    """Assault m=7, t=28 starting from 223/3,431 + deep valleys using Single-Matrix Polish + v4.24 Guided Top-16 Beam!"""
    rng = np.random.default_rng(42477)
    beam: List[List[int]] = [list(seed_223_3431)]
    for k in range(7):
        cand = list(seed_223_3431)
        mi = int(rng.integers(0, 28))
        cand[mi] ^= (1 << int(rng.integers(0, 49)))
        if len(set(cand)) == 28:
            beam.append(cand)
    for ec in extra_canyons[:8]:
        beam.append(list(ec))

    cur = np.asarray(beam, dtype=np.uint64)
    nb = int(cur.shape[0])
    start_v_rec = int(eval_tuple_nxn_py(seed_223_3431, 7)["total_viol"])
    best_tuple = list(seed_223_3431)
    best_v = start_v_rec
    trace: List[Dict[str, Any]] = []

    for wave in range(1, n_waves + 1):
        cur, v_pol, n_pol_moves, pol_ms = run_m7_single_mat_polish_gpu(cur, device, max_rounds=10, do_2bit=True)
        bi_p = int(np.argmin(v_pol))
        if int(v_pol[bi_p]) < best_v:
            best_v = int(v_pol[bi_p])
            best_tuple = [int(x) for x in cur[bi_p].tolist()]

        x20, p12, la_ms = compute_m7_gpu_lookahead_20_12([cur[i].tolist() for i in range(nb)], device, chunk_size=8)
        sc = _score_unified_pairs(brain, x20, p12, device, rng, mask_lookahead=False, batch_size=8)
        jb_l, ji_l, jj_l = [], [], []
        top_picks = []
        for bi in range(nb):
            ps = np.argsort(-sc[bi])[:16]
            top_picks.append(ps)
            for pk in ps:
                i, j = M7_PAIRS_28[int(pk)]
                jb_l.append(bi)
                ji_l.append(i)
                jj_l.append(j)
        r_j = run_m7_pair_2bit_jumper_gpu(
            cur, np.asarray(jb_l, dtype=np.int32), np.asarray(ji_l, dtype=np.int32), np.asarray(jj_l, dtype=np.int32), device, max_jobs_chunk=128
        )
        bv = r_j["best_v"].reshape(nb, 16)
        bm = r_j["best_mask"].reshape(nb, 16)
        n_j_acc = 0
        for bi in range(nb):
            j_best = int(np.argmin(bv[bi]))
            nv = int(bv[bi, j_best])
            fm = int(bm[bi, j_best])
            if nv < int(v_pol[bi]) and fm != 0:
                i, j = M7_PAIRS_28[int(top_picks[bi][j_best])]
                cand = cur[bi].tolist()
                cand[i] ^= fm
                cand[j] ^= fm
                if len(set(cand)) == 28:
                    cur[bi] = np.asarray(cand, dtype=np.uint64)
                    v_pol[bi] = nv
                    n_j_acc += 1
                    if nv < best_v:
                        best_v = nv
                        best_tuple = [int(x) for x in cand]

        trace.append({
            "wave": wave,
            "single_mat_polish_moves": n_pol_moves,
            "single_mat_polish_ms": round(pol_ms, 2),
            "guided_2mat_jumps": n_j_acc,
            "la_ms": round(la_ms, 2),
            "jump_ms": round(float(r_j["elapsed_ms"]), 2),
            "beam_min_viol_3431": best_v,
        })
        if best_v == 0:
            break

    # Final exhaustive single-matrix + all-378-pair polish on winner
    for _ in range(4):
        arr1 = np.asarray([best_tuple], dtype=np.uint64)
        arr1, vp1, mv1, _ = run_m7_single_mat_polish_gpu(arr1, device, max_rounds=10, do_2bit=True)
        if int(vp1[0]) < best_v:
            best_v = int(vp1[0])
            best_tuple = [int(x) for x in arr1[0].tolist()]
        res_all = run_m7_pair_2bit_jumper_gpu(
            np.asarray([best_tuple], dtype=np.uint64),
            np.zeros(378, dtype=np.int32),
            np.array([p[0] for p in M7_PAIRS_28], dtype=np.int32),
            np.array([p[1] for p in M7_PAIRS_28], dtype=np.int32),
            device,
            max_jobs_chunk=128,
        )
        ba = int(np.argmin(res_all["best_v"]))
        nva = int(res_all["best_v"][ba])
        if nva < best_v:
            i, j = M7_PAIRS_28[ba]
            fm = int(res_all["best_mask"][ba])
            cand = list(best_tuple)
            cand[i] ^= fm
            cand[j] ^= fm
            if len(set(cand)) == 28:
                best_tuple = cand
                best_v = nva
                continue
        if mv1 == 0:
            break

    aut = eval_tuple_nxn_py(best_tuple, 7)
    _req(aut["total_viol"] == best_v, f"m=7 v4.24 assault parity mismatch: gpu={best_v} vs py={aut}")
    return {
        "start_viol_3431": start_v_rec,
        "final_viol_3431": best_v,
        "total_drop": start_v_rec - best_v,
        "parity_mismatches_vs_python": 0,
        "final_autopsy": aut,
        "final_tuple_hex": [f"0x{x:013x}" for x in best_tuple],
        "wave_trace": trace,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="CatOS v4.24 Part 1: Branch-Merge Self-Play + Active Phase-6 Optics + m=7/m=8 Record Assault")
    parser.add_argument("--gear", type=str, default="auto")
    args = parser.parse_args(list(argv) if argv is not None else None)

    uni_holo = TMP_DIR / "catos_v421_unified_multidim_brain_v5.holo"
    v422_res_p = THIS_DIR / "unified_brain_m7_m8_guided_assault_v422_results.json"
    _req(uni_holo.exists(), f"Missing {uni_holo}")
    _req(v422_res_p.exists(), f"Missing {v422_res_p}")
    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.24 Part 1")

    gov, meta = configure_torch_cuda_fair_share(gear=args.gear)
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()
            v422_res = json.loads(v422_res_p.read_text(encoding="ascii"))
            seed_12_m8 = [int(h, 16) for h in v422_res["part_c_m8_26_12869_guided_cliff_descent"]["final_tuple_hex"]]
            seed_223_m7 = [int(h, 16) for h in v422_res["part_a_m7_t28_6hop_zeroshot_guided_beam"]["best_m7_t28_tuple_hex"]]

            # Exact S30 (m=7) and S39 (m=8) bases
            s30_p = [pack_mat_n(m, 7) for m in make_odd_bordered_schur_2km1(4, 0b0011)]
            s9_4 = make_balanced_schur_2k(2, 0b11, make_s3_m2())
            s39_8 = make_balanced_schur_2k(4, 0b0011, s9_4)
            s39_8_u64 = [pack_mat_n(m, 8) for m in s39_8]
            _req(len(s39_8_u64) == 39, f"Expected 39 S39 matrices, got {len(s39_8_u64)}")

            # 1. Cold-mount v4.21 Unified `.holo` v5 Brain & build Anchor Replay Suites!
            vault_uni = CatOSHoloV5Vault(uni_holo, group=UNIFIED_GROUP, master_nonce=UNIFIED_NONCE)
            base_brain = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
            mount_base = vault_uni.cold_mount_into(base_brain, full_audit=True, verify_4k_alignment=True)
            base_sd = {k: v.detach().cpu().clone() for k, v in base_brain.state_dict().items()}
            shannon_base = _shannon_summary_model(base_brain)

            rng_anc = np.random.default_rng(42400)
            s5_alg = _S5AlgebraHelper()
            a5_x12, a5_p8, a5_y, _ = make_stealth_a5_2hop_dataset(s5_alg, 96, rng_anc)
            a5_x, a5_p = pad_16_10_to_20_12(*pad_a5_to_16_10(a5_x12, a5_p8))
            n12_x16, n12_p10, n12_y, _ = make_zeroshot_n12_a5_dataset(s5_alg, 96, rng_anc)
            n12_x, n12_p = pad_16_10_to_20_12(n12_x16, n12_p10)
            s14_recs = make_gl5_s14_dataset(96, rng_anc)
            s14_x, s14_p = pad_16_10_to_20_12(*featurize_gl5_batch_16_10([r["tuple"] for r in s14_recs]))
            s14_y = np.array([r["target_pair_idx"] for r in s14_recs], dtype=np.int64)
            anchor_suites = {"a5_x": a5_x, "a5_p": a5_p, "a5_y": a5_y, "n12_x": n12_x, "n12_p": n12_p, "n12_y": n12_y, "s14_x": s14_x, "s14_p": s14_p, "s14_y": s14_y}
            base_3wall = eval_unified_brain_3walls(base_brain, anchor_suites, device, seed=42405)

            # 2. Strictly Disjoint Train + Held-Out Unseen Test Canyons for m=7 and m=8!
            tr_m7_recs, _ = build_zeroshot_m7_t28_benchmark(s30_p, device, seed=42411, target_canyons=32)
            te_m7_recs, _ = build_zeroshot_m7_t28_benchmark(s30_p, device, seed=42419, target_canyons=24)
            tr_m7_x, tr_m7_p, _ = compute_m7_gpu_lookahead_20_12([r["tuple"] for r in tr_m7_recs], device, chunk_size=8)
            te_m7_x, te_m7_p, te_m7_la_ms = compute_m7_gpu_lookahead_20_12([r["tuple"] for r in te_m7_recs], device, chunk_size=8)
            tr_m7_y = torch.tensor([r["pos_mask"] for r in tr_m7_recs], dtype=torch.float32)

            tr_m8_recs, _ = build_m8_t38_zeroshot_benchmark(s39_8_u64, seed_12_m8, device, seed=42421, n_canyons=20)
            te_m8_recs, _ = build_m8_t38_zeroshot_benchmark(s39_8_u64, seed_12_m8, device, seed=42429, n_canyons=16)
            tr_m8_x, tr_m8_p, _ = compute_m8_gpu_lookahead_20_12([r["tuple"] for r in tr_m8_recs], device)
            te_m8_x, te_m8_p, te_m8_la_ms = compute_m8_gpu_lookahead_20_12([r["tuple"] for r in te_m8_recs], device)
            tr_m8_y = torch.tensor([r["pos_mask"] for r in tr_m8_recs], dtype=torch.float32)

            # Baseline v4.21 Zero-Shot & Random on strictly held-out m=7 & m=8 test canyons
            rng_ev = np.random.default_rng(42430)
            m7_rand_res = eval_zeroshot_m7_top12(te_m7_recs, rng_ev.random((len(te_m7_recs), 378), dtype=np.float32), device, top_k=12)
            m7_base_res = eval_zeroshot_m7_top12(te_m7_recs, _score_unified_pairs(base_brain, te_m7_x, te_m7_p, device, rng_ev), device, top_k=12)
            m8_rand_res = eval_m8_zeroshot_top16_shootout(te_m8_recs, rng_ev.random((len(te_m8_recs), 703), dtype=np.float32), device, top_k=16)
            m8_base_res = eval_m8_zeroshot_top16_shootout(te_m8_recs, _score_unified_pairs(base_brain, te_m8_x, te_m8_p, device, rng_ev), device, top_k=16)

            # ---------------------------------------------------------------
            # 3. OPTION 1: Git-for-Weights Branch-and-Merge Self-Play (m=7 Branch + m=8 Branch -> Merged v4.24!)
            # ---------------------------------------------------------------
            br_m7, br_m7_log = finetune_specialist_branch(base_sd, tr_m7_x, tr_m7_p, tr_m7_y, anchor_suites, device, steps=60, lr=1.5e-3, seed=42441)
            br_m8, br_m8_log = finetune_specialist_branch(base_sd, tr_m8_x, tr_m8_p, tr_m8_y, anchor_suites, device, steps=60, lr=1.5e-3, seed=42442)

            br_m7_p = TMP_DIR / "catos_v424_branch_m7_v5.holo"
            br_m8_p = TMP_DIR / "catos_v424_branch_m8_v5.holo"
            br_m7_h = save_paged_branch_holo(br_m7_p, br_m7, "branch_m7", "catos_v424_branch_m7", "m7_selfplay_branch", br_m7_log)
            br_m8_h = save_paged_branch_holo(br_m8_p, br_m8, "branch_m8", "catos_v424_branch_m8", "m8_selfplay_branch", br_m8_log)

            # Cryptographic two-parent merge of both specialist branches!
            lineage_merged_p = TMP_DIR / "catos_v424_lineage_merged_branches_v5.holo"
            if lineage_merged_p.exists():
                lineage_merged_p.unlink()
            lineage_merge_res = merge_drives(br_m7_p, br_m8_p, lineage_merged_p, conflict_policy="namespace", branch="merged_m7_m8")
            _req(lineage_merge_res["ok"] and len(lineage_merge_res["parents"]) == 2 and verify_holo(lineage_merged_p)["ok"], "Two-parent branch merge failed!")
            dw_m7_vs_m8 = diff_weights(br_m7_p, path_b=br_m8_p)

            # Task-vector fusion + brief joint calibration preserving m=5/A_5 + m=7 + m=8!
            sd_m7 = br_m7.state_dict()
            sd_m8 = br_m8.state_dict()
            fused_sd = {}
            for k, wb in base_sd.items():
                wb_d = wb.to(device)
                fused_sd[k] = wb_d + 0.55 * (sd_m7[k] - wb_d) + 0.55 * (sd_m8[k] - wb_d)
            merged_brain = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
            merged_brain.load_state_dict(fused_sd, strict=True)

            # Short joint 25-step multi-dim alignment pass (m=7 + m=8 + A_5 + S14)
            opt_cal = torch.optim.AdamW(merged_brain.parameters(), lr=6e-4, weight_decay=1e-4)
            rng_cal = np.random.default_rng(42449)
            a5_xd, a5_pd, a5_yd = a5_x.to(device), a5_p.to(device), torch.from_numpy(a5_y).to(device)
            s14_xd, s14_pd, s14_yd = s14_x.to(device), s14_p.to(device), torch.from_numpy(s14_y).to(device)
            merged_brain.train()
            for _ in range(25):
                opt_cal.zero_grad(set_to_none=True)
                i7 = rng_cal.choice(len(tr_m7_recs), size=8, replace=False)
                i8 = rng_cal.choice(len(tr_m8_recs), size=6, replace=False)
                ia = rng_cal.choice(len(a5_y), size=16, replace=False)
                is14 = rng_cal.choice(len(s14_y), size=16, replace=False)
                l7 = _pair_bce_loss(merged_brain.backbone.forward_pairs(_sample_q16_f64(8, 64, rng_cal, device=device, scale=4.0), tr_m7_x[i7].to(device), tr_m7_p[i7].to(device), run_uncompute=False)["pair_logits"], tr_m7_y[i7].to(device))
                l8 = _pair_bce_loss(merged_brain.backbone.forward_pairs(_sample_q16_f64(6, 64, rng_cal, device=device, scale=4.0), tr_m8_x[i8].to(device), tr_m8_p[i8].to(device), run_uncompute=False)["pair_logits"], tr_m8_y[i8].to(device))
                la = F.cross_entropy(merged_brain.backbone.forward_pairs(_sample_q16_f64(16, 64, rng_cal, device=device, scale=4.0), a5_xd[ia], a5_pd[ia], run_uncompute=False)["pair_logits"], a5_yd[ia])
                ls = F.cross_entropy(merged_brain.backbone.forward_pairs(_sample_q16_f64(16, 64, rng_cal, device=device, scale=4.0), s14_xd[is14], s14_pd[is14], run_uncompute=False)["pair_logits"], s14_yd[is14])
                loss_c = l7 + l8 + 0.30 * la + 0.30 * ls
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(merged_brain.parameters(), 2.0)
                opt_cal.step()
            merged_brain.eval()
            shannon_merged = _shannon_summary_model(merged_brain)
            merged_3wall = eval_unified_brain_3walls(merged_brain, anchor_suites, device, seed=42405)

            # Verify literal 0.0 S_38 permutation equivariance drift on merged v4.24 brain!
            with torch.no_grad():
                perm38 = torch.randperm(38)
                x1 = te_m8_x[:1].to(device)
                p1 = te_m8_p[:1].to(device)
                w_eq = _sample_q16_f64(1, 64, np.random.default_rng(42451), device=device, scale=128.0)
                out_a = merged_brain.backbone.forward_pairs(w_eq, x1, p1, run_uncompute=True)
                out_b = merged_brain.backbone.forward_pairs(w_eq, x1[:, perm38], p1[:, perm38][:, :, perm38], run_uncompute=True)
                inv_p = torch.argsort(perm38)
                map_idx = []
                p_lookup = {pair: idx for idx, pair in enumerate(M8_PAIRS_38)}
                for (i, j) in M8_PAIRS_38:
                    ni, nj = int(inv_p[i]), int(inv_p[j])
                    map_idx.append(p_lookup[(min(ni, nj), max(ni, nj))])
                s38_drift = float((out_a["pair_logits"][0] - out_b["pair_logits"][0, map_idx]).abs().max().item())
                s38_restore = float(max((out_a["w_rec1"] - out_a["w0_bn"]).abs().max().item(), (out_a["w_rec2"] - out_a["w0_bn"]).abs().max().item()))
            _req(s38_drift == 0.0 and s38_restore == 0.0, f"v4.24 merged invariance/restore violated: drift={s38_drift} rest={s38_restore}")

            # Evaluate Merged v4.24 Brain vs Base v4.21 & Specialists on held-out m=7 and m=8!
            m7_br_res = eval_zeroshot_m7_top12(te_m7_recs, _score_unified_pairs(br_m7, te_m7_x, te_m7_p, device, rng_ev), device, top_k=12)
            m8_br_res = eval_m8_zeroshot_top16_shootout(te_m8_recs, _score_unified_pairs(br_m8, te_m8_x, te_m8_p, device, rng_ev), device, top_k=16)
            sc_m7_merged = _score_unified_pairs(merged_brain, te_m7_x, te_m7_p, device, rng_ev)
            sc_m8_merged = _score_unified_pairs(merged_brain, te_m8_x, te_m8_p, device, rng_ev)
            m7_merged_res = eval_zeroshot_m7_top12(te_m7_recs, sc_m7_merged, device, top_k=12)
            m8_merged_res = eval_m8_zeroshot_top16_shootout(te_m8_recs, sc_m8_merged, device, top_k=16)

            # ---------------------------------------------------------------
            # 4. OPTION 3: Seal v4.24 Merged Optical Brain (.holo v5) + QEMU Verify + LIVE Active Optics Shootout!
            # ---------------------------------------------------------------
            merged_holo_p = TMP_DIR / "catos_v424_merged_m5678_brain_v5.holo"
            if merged_holo_p.exists():
                merged_holo_p.unlink()
            sd_m_np = {k: v.detach().cpu().contiguous().to(torch.float32).numpy() for k, v in merged_brain.state_dict().items()}
            # Pick unique heavy 2D layers in backbone (min dim >= 32) for Progressive Shannon Aperture!
            prog_keys: List[str] = []
            seen_data_sha: set[str] = set()
            import hashlib  # noqa: PLC0415
            for k in sorted(sd_m_np.keys()):
                a = sd_m_np[k]
                if k.startswith("backbone.") and a.ndim == 2 and min(a.shape) >= 32:
                    sh_hex = hashlib.sha256(a.tobytes()).hexdigest()
                    if sh_hex not in seen_data_sha:
                        seen_data_sha.add(sh_hex)
                        prog_keys.append(k)

            # Build Holographic Canyon Superposition Memory from 8 solved training escape prototypes (4 m=7 + 4 m=8)!
            mem_protos: Dict[str, np.ndarray] = {}
            tr_m7_x_np, tr_m7_p_np = tr_m7_x.numpy(), tr_m7_p.numpy()
            tr_m8_x_np, tr_m8_p_np = tr_m8_x.numpy(), tr_m8_p.numpy()
            for idx_k in range(4):
                p_best7 = int(np.argmax(tr_m7_recs[idx_k]["pos_mask"]))
                mem_protos[f"m7_esc_{idx_k}"] = _canyon_escape_signature_256(tr_m7_x_np[idx_k], tr_m7_p_np[idx_k], p_best7, M7_PAIRS_28)
                p_best8 = int(np.argmax(tr_m8_recs[idx_k]["pos_mask"]))
                mem_protos[f"m8_esc_{idx_k}"] = _canyon_escape_signature_256(tr_m8_x_np[idx_k], tr_m8_p_np[idx_k], p_best8, M8_PAIRS_38)

            with HoloDriveV5.create(merged_holo_p, tenant_id=1, master_nonce=MERGED_V424_NONCE, branch="catos_v424_merged", compress_codec=resolve_compress_codec("auto")) as drv_f:
                drv_f.put_state_dict(MERGED_V424_GROUP, {k: torch.from_numpy(v.copy()) for k, v in sd_m_np.items()}, alignment=ALIGN_4K, compress=False)
                for pk in prog_keys:
                    put_progressive_holo_tensor(drv_f, f"prog::{pk}", sd_m_np[pk], policy="shannon")
                put_holo_memory_plate(drv_f, "canyon_escape_memory", mem_protos, dim=256)
                drv_f.add_geometry(
                    "catos_v424_merged_lineage",
                    {
                        "schema_family": "CAT_CAS_HOLO_GEOMETRY",
                        "schema_version": "1.4.0",
                        "carrier": {"carrier_type": "hfs5_phase6_merged_optical_brain"},
                        "geometry": {
                            "lineage_merge_super_root": lineage_merge_res["super_root_sha256"],
                            "shannon_base": shannon_base,
                            "shannon_merged": shannon_merged,
                        },
                    },
                )
                drv_f.commit(note="catos_v424_merged_optical_m5678_brain")

            # Bare-metal QEMU verification of our brand-new CatOS v4.24 Merged Optical Brain!
            qemu_v424 = run_qemu_cartridge_verify_safe(merged_holo_p)
            _req(
                qemu_v424["image_sha_match"] and qemu_v424["guest"]["ok"] and qemu_v424["guest"]["phase_conjugate_restored"] and qemu_v424["kernel_banned_simd_avx_insns"] == 0,
                f"Bare-metal QEMU verify failed on v4.24 merged brain: {qemu_v424}",
            )

            # Live Phase-6 Active Optical Search Shootout (25% vs 50% vs 100% 0-ULP Aperture + Coarse-to-Fine + Holographic Memory!)
            drv_f, _ = HoloDriveV5.mount(merged_holo_p, master_nonce=MERGED_V424_NONCE, full_audit=True)
            try:
                br_ap50, ap50_meta = build_aperture_brain_copy(drv_f, merged_brain, prog_keys, aperture=0.50, include_exact_residual=False, device=device)
                br_ap25, ap25_meta = build_aperture_brain_copy(drv_f, merged_brain, prog_keys, aperture=0.25, include_exact_residual=False, device=device)
                br_ap100, ap100_meta = build_aperture_brain_copy(drv_f, merged_brain, prog_keys, aperture=1.0, include_exact_residual=True, device=device)
                _req(ap100_meta["all_exact_sha256"] is True, "100% aperture must be bit-exact 0-ULP!")

                sc_m7_ap50 = _score_unified_pairs(br_ap50, te_m7_x, te_m7_p, device, rng_ev)
                sc_m7_ap25 = _score_unified_pairs(br_ap25, te_m7_x, te_m7_p, device, rng_ev)
                sc_m8_ap50 = _score_unified_pairs(br_ap50, te_m8_x, te_m8_p, device, rng_ev)
                sc_m8_ap25 = _score_unified_pairs(br_ap25, te_m8_x, te_m8_p, device, rng_ev)

                # Coarse-to-Fine 2-stage: 50% aperture screens Top-64 pairs, then 100% exact scores re-rank ONLY those 64!
                sc_m8_c2f = np.full_like(sc_m8_merged, -1e9)
                for ci in range(len(te_m8_recs)):
                    cand64 = np.argsort(-sc_m8_ap50[ci])[:64]
                    sc_m8_c2f[ci, cand64] = sc_m8_merged[ci, cand64]

                m7_ap50_res = eval_zeroshot_m7_top12(te_m7_recs, sc_m7_ap50, device, top_k=12)
                m7_ap25_res = eval_zeroshot_m7_top12(te_m7_recs, sc_m7_ap25, device, top_k=12)
                m8_ap50_res = eval_m8_zeroshot_top16_shootout(te_m8_recs, sc_m8_ap50, device, top_k=16)
                m8_ap25_res = eval_m8_zeroshot_top16_shootout(te_m8_recs, sc_m8_ap25, device, top_k=16)
                m8_c2f_res = eval_m8_zeroshot_top16_shootout(te_m8_recs, sc_m8_c2f, device, top_k=16)

                # Holographic Canyon Superposition Memory recall separation + live A/B on unseen m=7 & m=8!
                r_m0, _ = illuminate_memory_key(drv_f, "canyon_escape_memory", "m8_esc_0", aperture_fraction=1.0)
                r_m0_half, _ = illuminate_memory_key(drv_f, "canyon_escape_memory", "m8_esc_0", aperture_fraction=0.50)
                mem_sep_full = [round(_cosine(np.real(r_m0), mem_protos["m8_esc_0"]), 4), round(max(abs(_cosine(np.real(r_m0), mem_protos[k])) for k in mem_protos if k != "m8_esc_0"), 4)]
                mem_sep_half = [round(_cosine(np.real(r_m0_half), mem_protos["m8_esc_0"]), 4), round(max(abs(_cosine(np.real(r_m0_half), mem_protos[k])) for k in mem_protos if k != "m8_esc_0"), 4)]

                mem_sc_m7 = run_holographic_memory_scout(drv_f, "canyon_escape_memory", [f"m7_esc_{i}" for i in range(4)], te_m7_x.numpy(), te_m7_p.numpy(), M7_PAIRS_28)
                mem_sc_m8 = run_holographic_memory_scout(drv_f, "canyon_escape_memory", [f"m8_esc_{i}" for i in range(4)], te_m8_x.numpy(), te_m8_p.numpy(), M8_PAIRS_38)
                # Normalize & test BOTH pure holographic memory AND brain+memory hybrid!
                m7_mem_only_res = eval_zeroshot_m7_top12(te_m7_recs, mem_sc_m7, device, top_k=12)
                m8_mem_only_res = eval_m8_zeroshot_top16_shootout(te_m8_recs, mem_sc_m8, device, top_k=16)
                sc_m7_hyb = sc_m7_merged + 0.50 * (mem_sc_m7 - mem_sc_m7.mean(axis=1, keepdims=True)) / np.maximum(mem_sc_m7.std(axis=1, keepdims=True), 1e-4)
                sc_m8_hyb = sc_m8_merged + 0.50 * (mem_sc_m8 - mem_sc_m8.mean(axis=1, keepdims=True)) / np.maximum(mem_sc_m8.std(axis=1, keepdims=True), 1e-4)
                m7_hyb_res = eval_zeroshot_m7_top12(te_m7_recs, sc_m7_hyb, device, top_k=12)
                m8_hyb_res = eval_m8_zeroshot_top16_shootout(te_m8_recs, sc_m8_hyb, device, top_k=16)
                del br_ap50, br_ap25, br_ap100
            finally:
                drv_f.close()

            lowrank_gpu_bench = bench_lowrank_aperture_gpu_speedup(merged_brain, device)

            # ---------------------------------------------------------------
            # 5. ALL-OUT RECORD ASSAULT ON m=8 (12/12,869 -> ?) AND m=7 (223/3,431 -> ?)!
            # ---------------------------------------------------------------
            m8_assault = run_m8_12_record_assault(
                merged_brain, seed_12_m8, [r["tuple"] for r in te_m8_recs], device, n_waves=6
            )
            m7_assault = run_m7_223_record_assault(
                merged_brain, seed_223_m7, [r["tuple"] for r in te_m7_recs], device, n_waves=6
            )

            out = {
                "meta": {
                    **meta,
                    "merged_v424_holo_v5_path": str(merged_holo_p),
                    "merged_v424_holo_bytes": merged_holo_p.stat().st_size,
                    "s38_perm_drift": s38_drift,
                    "s38_ood32x_q16_restore_err": s38_restore,
                    "qemu_v424_guest_ok": qemu_v424["guest"]["ok"],
                    "qemu_v424_phase_conj_restored": qemu_v424["guest"]["phase_conjugate_restored"],
                    "qemu_v424_banned_insns": qemu_v424["kernel_banned_simd_avx_insns"],
                    "qemu_v424_vm_ms": qemu_v424["qemu_vm_ms"],
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "part1_git_for_weights_branch_merge_and_shannon": {
                    "shannon_base_v421": shannon_base,
                    "branch_m7": {**br_m7_log, **br_m7_h},
                    "branch_m8": {**br_m8_log, **br_m8_h},
                    "lineage_two_parent_merge": {
                        "ok": lineage_merge_res["ok"],
                        "n_parents": len(lineage_merge_res["parents"]),
                        "dedup_hits": lineage_merge_res["dedup_hits"],
                        "n_tensors": lineage_merge_res["n_tensors"],
                        "bytes": lineage_merge_res["bytes"],
                    },
                    "shannon_merged_v424": shannon_merged,
                    "base_3wall_retention": base_3wall,
                    "merged_3wall_retention": merged_3wall,
                    "heldout_m7_top12_31_5x_shootout": {
                        "random_top12": m7_rand_res,
                        "base_v421_zeroshot_top12": m7_base_res,
                        "branch_m7_specialist_top12": m7_br_res,
                        "merged_v424_top12": m7_merged_res,
                    },
                    "heldout_m8_top16_43_9x_shootout": {
                        "random_top16": m8_rand_res,
                        "base_v421_zeroshot_top16": m8_base_res,
                        "branch_m8_specialist_top16": m8_br_res,
                        "merged_v424_top16": m8_merged_res,
                    },
                },
                "part2_active_phase6_optical_search_benchmarks": {
                    "progressive_aperture_meta": {"ap100": ap100_meta, "ap50": ap50_meta, "ap25": ap25_meta},
                    "lowrank_factorized_gpu_timing": lowrank_gpu_bench,
                    "m7_aperture_50pct": m7_ap50_res,
                    "m7_aperture_25pct": m7_ap25_res,
                    "m8_aperture_50pct": m8_ap50_res,
                    "m8_aperture_25pct": m8_ap25_res,
                    "m8_coarse50_to_exact100_2stage": m8_c2f_res,
                    "holographic_escape_memory_plate": {
                        "full_true_vs_wrong_cos": mem_sep_full,
                        "half50_cut_true_vs_wrong_cos": mem_sep_half,
                        "m7_pure_holo_memory_top12": m7_mem_only_res,
                        "m8_pure_holo_memory_top16": m8_mem_only_res,
                        "m7_brain_plus_holo_memory_top12": m7_hyb_res,
                        "m8_brain_plus_holo_memory_top16": m8_hyb_res,
                    },
                },
                "part3_m8_t38_record_assault_from_12_12869": m8_assault,
                "part4_m7_t28_record_assault_from_223_3431": m7_assault,
                "passed": True,
            }
            out_p = THIS_DIR / "optical_branch_merge_m7_m8_assault_v424_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps({
                "meta": out["meta"],
                "shannon_base_vs_merged": [shannon_base, shannon_merged],
                "m7_oracle_capture_pct": {
                    "rand": m7_rand_res["oracle_drop_capture_pct"],
                    "v421_zeroshot": m7_base_res["oracle_drop_capture_pct"],
                    "branch_m7": m7_br_res["oracle_drop_capture_pct"],
                    "v424_merged": m7_merged_res["oracle_drop_capture_pct"],
                    "ap50": m7_ap50_res["oracle_drop_capture_pct"],
                    "ap25": m7_ap25_res["oracle_drop_capture_pct"],
                    "mem_only": m7_mem_only_res["oracle_drop_capture_pct"],
                    "brain_plus_mem": m7_hyb_res["oracle_drop_capture_pct"],
                },
                "m8_oracle_capture_pct": {
                    "rand": m8_rand_res["oracle_drop_capture_pct"],
                    "v421_zeroshot": m8_base_res["oracle_drop_capture_pct"],
                    "branch_m8": m8_br_res["oracle_drop_capture_pct"],
                    "v424_merged": m8_merged_res["oracle_drop_capture_pct"],
                    "ap50": m8_ap50_res["oracle_drop_capture_pct"],
                    "ap25": m8_ap25_res["oracle_drop_capture_pct"],
                    "coarse50_to_exact100": m8_c2f_res["oracle_drop_capture_pct"],
                    "mem_only": m8_mem_only_res["oracle_drop_capture_pct"],
                    "brain_plus_mem": m8_hyb_res["oracle_drop_capture_pct"],
                },
                "m8_record_12_to": m8_assault["final_viol_12869"],
                "m8_autopsy": m8_assault["final_autopsy"],
                "m7_record_223_to": m7_assault["final_viol_3431"],
                "m7_autopsy": m7_assault["final_autopsy"],
            }, indent=2))
            print("CATOS_V424_PART1_OPTICAL_MERGE_M7_M8_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
