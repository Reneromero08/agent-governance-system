#!/usr/bin/env python3
"""syndrome_v47_brain_and_gnn_rival_v416.py - CatOS v4.16: Blindfold-Off Syndrome-Aware EigenBuddyV4.7 Living .holo Brain + True 3-Pair Triple Scorer + Matched Irreversible 2-Round GNN Rival!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/syndrome_v47_brain_and_gnn_rival_v416.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Adopt Neon's unmodified Wave 76 `EigenBuddyV4.7` (`unitary_cayley=True, unitary_mode="analytic_2x2", exact_equiv_pool=True, n_mp_rounds=2, use_triton_v410=True, batch_2pass=True`), verifying literal `0.0` `S_N` permutation drift AND literal `0.0` `32x` OOD `Q16` dirty-tape restore!
  (2) Take the blindfold off on live deep `t=12` canyons by adding 6 strictly `S_N`-equivariant Broken-Minor Syndrome-Sensitivity channels (`node_dim=16, pair_dim=10`) + a True 3-Pair Triple Scorer Head (all `60` triples `(p0 < p1, p2)` for our 144-probe 6-matrix GPU jumper!) and scaling the live harvested canyon bank from `96` to `400+` polished canyons!
  (3) Fix `m=6` `S20` stealth to Zero-Sum Paired 1-Bit Corruption (`M_i ^ bm, M_j ^ bm` so `S' == S` and `M'_i ^ M'_j == M_i ^ M_j`, removing the v4.15 Node-Only leak!).
  (4) Grow the persistent `.holo` v4 living brain (`Gen 0 -> Gen 1 -> Gen 2 -> Gen 3`, cold-remounted from disk every gen) across ALL 4 frozen unseen suites, and pit it head-to-head against:
      - Dedicated `Node-Only MLP` & `1-Hop Direct-Edge MLP`
      - A **Blindfolded V4.7 Ablation** (identical model with syndrome channels masked to 0 -> measures exact live-canyon gain from syndrome vision!)
      - A **Capacity-Matched IRREVERSIBLE 2-Round Edge-Gated GNN / MPNN Rival** (answers whether `0.0`-error reversibility costs any multi-hop intelligence!)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic EigenBuddyV4.7 syndrome-vision ablation, irreversible 2-round GNN comparison, and live deep-canyon triple-scorer scaling (no C-Wall 0..4 crossing claimed).

Research-Gate: diagnostic CatOS v4.16 EigenBuddyV4.7 syndrome-aware `.holo` v4 living brain vs matched irreversible 2-round GNN benchmark on RTX 3060 (--gear auto); zero edits to EIGEN_HOLO, FORMALGEN, or peer folders.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_DIR = THIS_DIR.parent
CATOS_V4_PY = CATOS_V4_DIR / "python"
LAB_ROOT = THIS_DIR.parents[6]
REPO_ROOT = THIS_DIR.parents[8]

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from EIGEN_HOLO.eigen_buddy.core import ReversibleSetPairScorerV4  # noqa: E402
from hardened_living_brain_v415 import (  # noqa: E402
    NodeOnlyPairMLP,
    OneHopDirectEdgeMLP,
    make_stealth_a5_2hop_dataset,
    train_and_eval_baseline,
)
from holo_drive_v4 import HoloDriveV4, PageRecord, TorusV4Plugin, build_torus_v4_plugin  # noqa: E402
from multiwall_living_brain_v414 import (  # noqa: E402
    _S5AlgebraHelper,
    _conjugate_gl6,
    _rank_n_f2,
    _sample_gl6,
    extract_gl6_invariant_features_12_8,
    make_balanced_schur_2k,
    make_s6_m3,
)
from persistent_eigen_brain_v413 import make_gl5_s14_dataset  # noqa: E402
from unified_schur_tower_and_m6_hunt_v416 import swar_all_minors_6_py  # noqa: E402
from wall3_canyon_breaker_v414 import run_3pair_144_gpu  # noqa: E402
from wall3_det5_triton_hunter import make_s14_witness  # noqa: E402
from wall3_dreamteam_t12_t13_v412 import (  # noqa: E402
    MASK_21,
    _is_clean_unique_nonborder,
    _pair_of_pairs_list,
    _sample_q16_f64,
    extract_gl5_invariant_features,
    run_v412_gpu_2pair_leaps,
    run_v412_gpu_polish,
)
from wall3_frontier_strike2_explorer import _replica_exchange_per_family  # noqa: E402
from wall3_reg12_turbo_v413 import (  # noqa: E402
    _make_paired12_seeds,
    run_move_typed_2pair_gpu,
    run_reg12_ptx_round,
)

BRAIN_V416_MODEL_ID = "eigen_syndrome_v416"
BRAIN_V416_NONCE = b"CATOS_V416_V47_S"
TRIPLES_6 = [(p0, p1, p2) for p0 in range(6) for p1 in range(p0 + 1, 6) for p2 in range(6) if p2 != p0 and p2 != p1]
ZM5_PY = [0x55555555, 0x33333333, 0x0F0F0F0F, 0x00FF00FF, 0x0000FFFF]
DEG5_MASKS = [rm for rm in range(1, 32)]
DEG5_12 = [rm for rm in range(1, 32) if rm.bit_count() in (1, 2)]
DEG5_3 = [rm for rm in range(1, 32) if rm.bit_count() == 3]
DEG5_45 = [rm for rm in range(1, 32) if rm.bit_count() in (4, 5)]


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Symmetry-Invariant Broken-Minor Syndrome-Vision Featurizers (16 / 10)
# ---------------------------------------------------------------------------

def _swar_all_minors_5(mat25: int) -> List[int]:
    rows = [(mat25 >> (5 * r)) & 31 for r in range(5)]
    d = [0] * 32
    d[0] = 1
    for rm in range(1, 32):
        lsb = rm & -rm
        r = lsb.bit_length() - 1
        sub = d[rm ^ lsb]
        rv = rows[r]
        val = 0
        for c in range(5):
            if (rv >> c) & 1:
                val ^= (sub & ZM5_PY[c]) << (1 << c)
        d[rm] = val
    return d


def extract_gl5_syndrome_features_16_10(tup: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """12 original GL_5 invariants + 4 broken-minor syndrome-vision node channels;
    8 original pair invariants + 2 broken-minor syndrome-overlap pair channels!
    100% S_N-equivariant (zero slot-index dependence!).
    """
    nf12, pf8 = extract_gl5_invariant_features(tup)
    n = len(tup)
    ds = [_swar_all_minors_5(int(m)) for m in tup]
    syn = [0] * 32
    for d in ds:
        for rm in range(1, 32):
            syn[rm] ^= d[rm]
    syn[31] ^= (1 << 31)  # det_5 must be 1 -> bit 31 set iff broken!

    tot_12 = max(1, sum(syn[rm].bit_count() for rm in DEG5_12))
    tot_3 = max(1, sum(syn[rm].bit_count() for rm in DEG5_3))
    tot_45 = max(1, sum(syn[rm].bit_count() for rm in DEG5_45))
    tot_all = max(1, sum(syn[rm].bit_count() for rm in DEG5_MASKS))

    # Active-syndrome masked signatures per matrix (only bits where syn[rm] == 1!)
    act_d = [[d[rm] & syn[rm] for rm in range(32)] for d in ds]

    nf16 = np.zeros((n, 16), dtype=np.float32)
    nf16[:, :12] = nf12
    for i in range(n):
        ai = act_d[i]
        nf16[i, 12] = sum(ai[rm].bit_count() for rm in DEG5_12) / float(tot_12)
        nf16[i, 13] = sum(ai[rm].bit_count() for rm in DEG5_3) / float(tot_3)
        nf16[i, 14] = sum(ai[rm].bit_count() for rm in DEG5_45) / float(tot_45)
        nf16[i, 15] = sum(ai[rm].bit_count() for rm in DEG5_MASKS) / float(tot_all)

    pf10 = np.zeros((n, n, 10), dtype=np.float32)
    pf10[:, :, :8] = pf8
    inv_all = 1.0 / float(tot_all)
    for i in range(n):
        ai = act_d[i]
        for j in range(i + 1, n):
            aj = act_d[j]
            both_c = 0
            xor_c = 0
            for rm in DEG5_MASKS:
                if syn[rm]:
                    both_c += (ai[rm] & aj[rm]).bit_count()
                    xor_c += (ai[rm] ^ aj[rm]).bit_count()
            pf10[i, j, 8] = both_c * inv_all
            pf10[j, i, 8] = both_c * inv_all
            pf10[i, j, 9] = xor_c * inv_all
            pf10[j, i, 9] = xor_c * inv_all
    return nf16, pf10


def featurize_gl5_batch_16_10(tuples: Sequence[Sequence[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ps = [], []
    for t in tuples:
        nf, pf = extract_gl5_syndrome_features_16_10(t)
        xs.append(nf)
        ps.append(pf)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ps))


def extract_gl6_syndrome_features_16_10(mats: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """12 original GL_6 invariants + 4 exact 6x6 broken-minor syndrome channels; 8 pair + 2 syndrome overlap!"""
    nf12, pf8 = extract_gl6_invariant_features_12_8(mats)
    n = len(mats)
    ds = [swar_all_minors_6_py(m) for m in mats]
    syn = [0] * 64
    for d in ds:
        for rm in range(1, 64):
            syn[rm] ^= d[rm]
    syn[63] ^= (1 << 63)

    nz_rms = [rm for rm in range(1, 64) if syn[rm]]
    rms_12 = [rm for rm in nz_rms if rm.bit_count() in (1, 2)]
    rms_34 = [rm for rm in nz_rms if rm.bit_count() in (3, 4)]
    rms_56 = [rm for rm in nz_rms if rm.bit_count() in (5, 6)]
    t12 = max(1, sum(syn[rm].bit_count() for rm in rms_12))
    t34 = max(1, sum(syn[rm].bit_count() for rm in rms_34))
    t56 = max(1, sum(syn[rm].bit_count() for rm in rms_56))
    tall = max(1, sum(syn[rm].bit_count() for rm in nz_rms))
    inv_all = 1.0 / float(tall)

    act_d = [[d[rm] & syn[rm] for rm in nz_rms] for d in ds]
    nf16 = np.zeros((n, 16), dtype=np.float32)
    nf16[:, :12] = nf12
    idx_12 = [k for k, rm in enumerate(nz_rms) if rm.bit_count() in (1, 2)]
    idx_34 = [k for k, rm in enumerate(nz_rms) if rm.bit_count() in (3, 4)]
    idx_56 = [k for k, rm in enumerate(nz_rms) if rm.bit_count() in (5, 6)]
    for i in range(n):
        ai = act_d[i]
        nf16[i, 12] = sum(ai[k].bit_count() for k in idx_12) / float(t12)
        nf16[i, 13] = sum(ai[k].bit_count() for k in idx_34) / float(t34)
        nf16[i, 14] = sum(ai[k].bit_count() for k in idx_56) / float(t56)
        nf16[i, 15] = sum(x.bit_count() for x in ai) * inv_all

    pf10 = np.zeros((n, n, 10), dtype=np.float32)
    pf10[:, :, :8] = pf8
    for i in range(n):
        ai = act_d[i]
        for j in range(i + 1, n):
            aj = act_d[j]
            bc = sum((a & b).bit_count() for a, b in zip(ai, aj))
            xc = sum((a ^ b).bit_count() for a, b in zip(ai, aj))
            pf10[i, j, 8] = bc * inv_all
            pf10[j, i, 8] = bc * inv_all
            pf10[i, j, 9] = xc * inv_all
            pf10[j, i, 9] = xc * inv_all
    return nf16, pf10


def pad_a5_to_16_10(x12: torch.Tensor, p8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, n, _ = x12.shape
    x16 = torch.zeros((bsz, n, 16), dtype=x12.dtype)
    x16[:, :, :12] = x12
    p10 = torch.zeros((bsz, n, n, 10), dtype=p8.dtype)
    p10[:, :, :, :8] = p8
    return x16, p10


def make_zerosum_1bit_stealth_s20_dataset(
    s20: Sequence[Sequence[int]],
    n_samples: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """HARDENED Zero-Sum Paired 1-Bit Stealth m=6 S20 (N=20, 190 pairs)!

    Applies the EXACT SAME rank-1 single-bit flip `bm` to BOTH corrupted matrices `M_i` and `M_j`
    (choosing a bit that preserves BOTH individual ranks whenever available!):
      - Global sum `S' == S` bit-for-bit (ZERO global-sum leak!)
      - Direct difference `M'_i ^ M'_j == M_i ^ M_j` bit-for-bit (ZERO 1-hop direct-edge leak!)
    """
    pairs20 = [(i, j) for i in range(20) for j in range(i + 1, 20)]
    p20_map = {p: k for k, p in enumerate(pairs20)}
    xs, ps, ys = [], [], []
    for _ in range(n_samples):
        gl, gr = _sample_gl6(rng), _sample_gl6(rng)
        conj = _conjugate_gl6(s20, gl, gr)
        perm = rng.permutation(20)
        conj = [conj[int(k)] for k in perm]
        ci, cj = sorted(rng.choice(20, size=2, replace=False).tolist())
        ri, rj = _rank_n_f2(conj[ci], 6), _rank_n_f2(conj[cj], 6)
        s_before = [0] * 6
        for m in conj:
            for r in range(6):
                s_before[r] ^= m[r]
        diff_before = [conj[ci][r] ^ conj[cj][r] for r in range(6)]

        # Try to find a single bit (r, col) preserving BOTH ranks; fallback to any single bit (still S'==S & diff preserved!)
        chosen_rc = None
        for _ in range(36):
            r, col = int(rng.integers(0, 6)), int(rng.integers(0, 6))
            ci_c = list(conj[ci])
            cj_c = list(conj[cj])
            ci_c[r] ^= (1 << col)
            cj_c[r] ^= (1 << col)
            if _rank_n_f2(ci_c, 6) == ri and _rank_n_f2(cj_c, 6) == rj:
                chosen_rc = (r, col)
                break
        if chosen_rc is None:
            chosen_rc = (int(rng.integers(0, 6)), int(rng.integers(0, 6)))
        r_f, c_f = chosen_rc
        conj[ci][r_f] ^= (1 << c_f)
        conj[cj][r_f] ^= (1 << c_f)

        # Fail-closed verification: S' == S AND M'_i ^ M'_j == M_i ^ M_j!
        s_after = [0] * 6
        for m in conj:
            for r in range(6):
                s_after[r] ^= m[r]
        _req(s_after == s_before, "Zero-sum stealth S20 violated S' == S!")
        _req([conj[ci][r] ^ conj[cj][r] for r in range(6)] == diff_before, "Zero-sum stealth S20 violated M'_i^M'_j!")

        nf, pf = extract_gl6_syndrome_features_16_10(conj)
        xs.append(nf)
        ps.append(pf)
        ys.append(p20_map[(ci, cj)])
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ps)), np.asarray(ys, dtype=np.int64)


# ---------------------------------------------------------------------------
# 2. Scaled Live Deep t=12 Canyon Harvester (60-Triple 6-Matrix + 30-Portal 2-Hop!)
# ---------------------------------------------------------------------------

def harvest_t12_triples_and_2hop(
    device: torch.device,
    seed: int,
    target_labeled: int = 160,
    n_chains: int = 16384,
    n_outer: int = 16,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Harvest polished deep t=12 canyons at 6-8B/s and label BOTH:
      - `triple6_mask` (60,): steepest 6-matrix 144-probe escaping triples (p0 < p1, p2)
      - `hop2_mask`    (30,): steepest 8-matrix 2-hop flat-tunnel escape portals (p1, p2)
    """
    rng = np.random.default_rng(seed)
    init = _make_paired12_seeds(n_chains, rng)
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
        o0 = run_reg12_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_sweeps=512, reg_mode=0)
        o1 = run_reg12_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_sweeps=512, reg_mode=1)
        total_evals += int(o0["total_evals"] + o1["total_evals"])
        total_ms += float(o0["elapsed_ms"] + o1["elapsed_ms"])
        _replica_exchange_per_family(c_soa, cur_syn, cur_v, inv_t, n_sub, sub_n, r)
        if (r + 1) % 4 == 0 or (r + 1) == n_outer:
            top_k = torch.topk(b_v, k=1024, largest=False).indices
            sub = b_soa[:, top_k].T.contiguous()
            pc, pv, _, _ = run_v412_gpu_polish(sub, lone_full25=False, anti_subdim=True)
            imp = pv < b_v[top_k]
            if bool(imp.any()):
                for ip in torch.where(imp)[0].cpu().tolist():
                    cand = [int(x) & MASK_21 for x in pc[ip].cpu().tolist()]
                    if _is_clean_unique_nonborder(cand, 12):
                        ci = int(top_k[ip].item())
                        tr = torch.tensor(cand, dtype=torch.int32, device=device)
                        c_soa[:, ci] = tr
                        b_soa[:, ci] = tr
                        b_v[ci] = int(pv[ip].item())

    top_k = torch.topk(b_v, k=1024, largest=False).indices
    sub = b_soa[:, top_k].T.contiguous()
    pc, pv, _, _ = run_v412_gpu_polish(sub, lone_full25=False, anti_subdim=True)
    b_np = pc.cpu().numpy()
    bv_np = pv.cpu().numpy()

    canyons: List[List[int]] = []
    viols: List[int] = []
    seen = set()
    for idx in np.argsort(bv_np):
        v = int(bv_np[idx])
        if v <= 0 or v > 40:
            continue
        row = [int(x) & MASK_21 for x in b_np[idx]]
        if not _is_clean_unique_nonborder(row, 12):
            continue
        key = tuple(sorted(row))
        if key in seen:
            continue
        seen.add(key)
        canyons.append(row)
        viols.append(v)
        if len(canyons) >= max(240, int(target_labeled * 2.2)):
            break

    basins_np = np.asarray(canyons, dtype=np.int32)
    viols_np = np.asarray(viols, dtype=np.int32)
    n_b = int(basins_np.shape[0])
    pops = _pair_of_pairs_list(6)
    n_p = len(pops)
    n_tr = len(TRIPLES_6)

    # Label A: ALL 60 3-pair triples (6-matrix 144-probe GPU jumper!)
    b_gpu = torch.from_numpy(np.ascontiguousarray(basins_np, dtype=np.int32)).to(device)
    jb = torch.from_numpy(np.repeat(np.arange(n_b, dtype=np.int32), n_tr)).to(device)
    jp0 = torch.from_numpy(np.tile(np.array([t[0] for t in TRIPLES_6], dtype=np.int32), n_b)).to(device)
    jp1 = torch.from_numpy(np.tile(np.array([t[1] for t in TRIPLES_6], dtype=np.int32), n_b)).to(device)
    jp2 = torch.from_numpy(np.tile(np.array([t[2] for t in TRIPLES_6], dtype=np.int32), n_b)).to(device)
    r6 = run_3pair_144_gpu(b_gpu, jb, jp0, jp1, jp2, anti_subdim=True)
    r6_v = r6["best_v"].cpu().numpy().reshape(n_b, n_tr)
    r6_0a = r6["p0a"].cpu().numpy().reshape(n_b, n_tr)
    r6_0b = r6["p0b"].cpu().numpy().reshape(n_b, n_tr)
    r6_1a = r6["p1a"].cpu().numpy().reshape(n_b, n_tr)
    r6_1b = r6["p1b"].cpu().numpy().reshape(n_b, n_tr)
    r6_2a = r6["p2a"].cpu().numpy().reshape(n_b, n_tr)
    r6_2b = r6["p2b"].cpu().numpy().reshape(n_b, n_tr)

    # Label B: 8-Matrix 2-Hop Flat-Tunnel Escapes!
    jb1 = np.repeat(np.arange(n_b, dtype=np.int32), n_p * 3)
    jp1_1 = np.tile(np.repeat([p[0] for p in pops], 3).astype(np.int32), n_b)
    jp2_1 = np.tile(np.repeat([p[1] for p in pops], 3).astype(np.int32), n_b)
    jmt_1 = np.tile(np.tile(np.array([0, 1, 2], dtype=np.int32), n_p), n_b)
    r1 = run_move_typed_2pair_gpu(
        b_gpu,
        torch.from_numpy(jb1).to(device),
        torch.from_numpy(jp1_1).to(device),
        torch.from_numpy(jp2_1).to(device),
        torch.from_numpy(jmt_1).to(device),
        anti_subdim=True,
    )
    bv1 = r1["best_v"].cpu().numpy().reshape(n_b, n_p, 3)
    brv1 = r1["bridge_v"].cpu().numpy().reshape(n_b, n_p, 3)
    p1a1 = r1["p1a"].cpu().numpy().reshape(n_b, n_p, 3)
    p1b1 = r1["p1b"].cpu().numpy().reshape(n_b, n_p, 3)
    p2a1 = r1["p2a"].cpu().numpy().reshape(n_b, n_p, 3)
    p2b1 = r1["p2b"].cpu().numpy().reshape(n_b, n_p, 3)

    bridges: List[np.ndarray] = []
    bridge_meta: List[Tuple[int, int, int]] = []
    for bi in range(n_b):
        v0 = int(viols_np[bi])
        seen_br = set()
        added = 0
        for pk in range(n_p):
            for mt in range(3):
                if brv1[bi, pk, mt] <= v0 and bv1[bi, pk, mt] == v0:
                    p1, p2 = pops[pk]
                    nr = basins_np[bi].copy()
                    nr[2 * p1], nr[2 * p1 + 1] = p1a1[bi, pk, mt], p1b1[bi, pk, mt]
                    nr[2 * p2], nr[2 * p2 + 1] = p2a1[bi, pk, mt], p2b1[bi, pk, mt]
                    if _is_clean_unique_nonborder(nr, 12):
                        key = tuple(sorted(int(x) for x in nr))
                        if key not in seen_br:
                            seen_br.add(key)
                            bridges.append(nr)
                            bridge_meta.append((bi, pk, v0))
                            added += 1
                            if added >= 6:
                                break
            if added >= 6:
                break

    hop2_portals: Dict[int, Dict[int, int]] = {bi: {} for bi in range(n_b)}
    if bridges:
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
            lone_full25=False,
            anti_subdim=True,
        )
        bv2 = r2["best_v"].cpu().numpy().reshape(n_br, n_p)
        q1a = r2["p1a"].cpu().numpy().reshape(n_br, n_p)
        q1b = r2["p1b"].cpu().numpy().reshape(n_br, n_p)
        q2a = r2["p2a"].cpu().numpy().reshape(n_br, n_p)
        q2b = r2["p2b"].cpu().numpy().reshape(n_br, n_p)
        for bri, (bi, pk1, v0) in enumerate(bridge_meta):
            pk2_best = int(np.argmin(bv2[bri]))
            nv = int(bv2[bri, pk2_best])
            if nv < v0:
                p1, p2 = pops[pk2_best]
                cand = br_np[bri].copy()
                cand[2 * p1], cand[2 * p1 + 1] = q1a[bri, pk2_best], q1b[bri, pk2_best]
                cand[2 * p2], cand[2 * p2 + 1] = q2a[bri, pk2_best], q2b[bri, pk2_best]
                if _is_clean_unique_nonborder(cand, 12) or nv == 0:
                    prev = hop2_portals[bi].get(pk1, v0)
                    if nv < prev:
                        hop2_portals[bi][pk1] = nv

    records: List[Dict[str, Any]] = []
    for bi in range(n_b):
        v0 = int(viols_np[bi])
        tr_nv = [v0] * n_tr
        for tk, (p0, p1, p2) in enumerate(TRIPLES_6):
            nv = int(r6_v[bi, tk])
            if nv < v0:
                cand = basins_np[bi].copy()
                cand[2 * p0], cand[2 * p0 + 1] = r6_0a[bi, tk], r6_0b[bi, tk]
                cand[2 * p1], cand[2 * p1 + 1] = r6_1a[bi, tk], r6_1b[bi, tk]
                cand[2 * p2], cand[2 * p2 + 1] = r6_2a[bi, tk], r6_2b[bi, tk]
                if _is_clean_unique_nonborder(cand, 12) or nv == 0:
                    tr_nv[tk] = nv
        min_tr = min(tr_nv)
        if min_tr >= v0:
            continue
        strict_t = [1 if tr_nv[tk] == min_tr else 0 for tk in range(n_tr)]
        near_t = [1 if tr_nv[tk] <= min_tr + 1 and tr_nv[tk] < v0 else 0 for tk in range(n_tr)]
        tr_mask = near_t if sum(near_t) <= 12 else strict_t
        n_pos_tr = sum(tr_mask)
        if not (1 <= n_pos_tr <= 18):
            continue

        hop2_mask = [1 if pk in hop2_portals[bi] else 0 for pk in range(n_p)]
        records.append({
            "tuple": [int(x) for x in basins_np[bi].tolist()],
            "viol": v0,
            "best_triple_viol": min_tr,
            "triple6_mask": tr_mask,
            "n_pos_tr": n_pos_tr,
            "hop2_mask": hop2_mask,
            "has_hop2": 1 if sum(hop2_mask) > 0 else 0,
        })
        if len(records) >= target_labeled:
            break

    stats = {
        "ptx_evals": int(total_evals),
        "ptx_evals_per_sec": round(total_evals / max(1e-9, total_ms / 1000.0), 1),
        "canyons_scanned": n_b,
        "labeled_canyons": len(records),
        "mean_pos_triples_out_of_60": round(float(np.mean([r["n_pos_tr"] for r in records])), 2) if records else 0.0,
        "canyons_with_2hop_tunnel": sum(r["has_hop2"] for r in records),
    }
    return records, stats


# ---------------------------------------------------------------------------
# 3. Reversible V4.7 Syndrome-Aware Living Brain vs Matched Irreversible 2-Round GNN Rival!
# ---------------------------------------------------------------------------

class EigenSyndromeBrainV416(nn.Module):
    """Wraps Neon's unmodified Wave 76 EigenBuddyV4.7 (unitary_cayley=True, unitary_mode='analytic_2x2',
    exact_equiv_pool=True -> literal 0.0 S_N drift & 0.0 32x OOD Q16 restore!) + True 60-Triple Scorer + 2-Hop Portal Scorer!
    """

    def __init__(self, hid_dim: int = 48, d_half: int = 16) -> None:
        super().__init__()
        self.backbone = ReversibleSetPairScorerV4(
            node_dim=16,
            pair_dim=10,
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
        d_tot = 2 * d_half
        # True 3-Pair Triple Scorer for all 60 triples (p0 < p1 kicked anchor, p2 completed target)
        self.triple6_mlp = nn.Sequential(
            nn.Linear(6 * d_tot, hid_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )
        # 2-Hop Flat-Tunnel Portal Scorer for 30 ordered pair-of-pairs (p1, p2)
        self.hop2_mlp = nn.Sequential(
            nn.Linear(5 * d_tot, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )

    def forward_canyon(
        self,
        w0: torch.Tensor,
        x_set: torch.Tensor,
        pair_feats: torch.Tensor,
        run_uncompute: bool = True,
    ) -> Dict[str, Any]:
        enc = self.backbone.encode_set(w0, x_set, pair_feats=pair_feats, run_uncompute=run_uncompute)
        h = enc["h_nodes"]  # (B, 12, D)
        bsz, _, d_tot = h.shape
        hp = 0.5 * (h[:, 0:12:2, :] + h[:, 1:12:2, :])  # (B, 6, D)
        g_mean = h.to(torch.float64).mean(dim=1, keepdim=True).to(h.dtype)

        # 60 triples (p0 < p1, p2)
        i0 = torch.tensor([t[0] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        i1 = torch.tensor([t[1] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        i2 = torch.tensor([t[2] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        h0, h1, h2 = hp[:, i0, :], hp[:, i1, :], hp[:, i2, :]
        h_sum = h0 + h1
        t_feat = torch.cat([h_sum, (h0 - h1).abs(), h0 * h1, h2, h_sum * h2, g_mean.expand(bsz, len(TRIPLES_6), d_tot)], dim=-1)
        triple_logits = self.triple6_mlp(t_feat).squeeze(-1)  # (B, 60)

        pops = _pair_of_pairs_list(6)
        p1 = torch.tensor([p[0] for p in pops], dtype=torch.long, device=h.device)
        p2 = torch.tensor([p[1] for p in pops], dtype=torch.long, device=h.device)
        ha, hb = hp[:, p1, :], hp[:, p2, :]
        p_feat = torch.cat([ha, hb, ha * hb, (ha - hb).abs(), g_mean.expand(bsz, len(pops), d_tot)], dim=-1)
        hop2_logits = self.hop2_mlp(p_feat).squeeze(-1)  # (B, 30)
        return {**enc, "triple_logits": triple_logits, "hop2_logits": hop2_logits}

    def serialize_weights_bytes(self) -> Tuple[bytes, str]:
        sd = self.state_dict()
        chunks, manifest = [], []
        for k in sorted(sd.keys()):
            t = sd[k].detach().cpu().contiguous().to(torch.float32)
            raw = t.numpy().tobytes(order="C")
            manifest.append({"k": k, "shape": list(t.shape), "nbytes": len(raw)})
            chunks.append(raw)
        hdr_b = json.dumps(manifest, sort_keys=True).encode("ascii")
        blob = struct.pack("<I", len(hdr_b)) + hdr_b + b"".join(chunks)
        return blob, hashlib.sha256(blob).hexdigest()

    def load_weights_bytes(self, blob: bytes) -> str:
        hdr_len = struct.unpack("<I", blob[:4])[0]
        manifest = json.loads(blob[4 : 4 + hdr_len].decode("ascii"))
        cur = 4 + hdr_len
        sd = self.state_dict()
        new_sd = {}
        for item in manifest:
            k = item["k"]
            nb = int(item["nbytes"])
            arr = np.frombuffer(blob[cur : cur + nb], dtype=np.float32).reshape(item["shape"]).copy()
            cur += nb
            new_sd[k] = torch.from_numpy(arr).to(device=sd[k].device, dtype=sd[k].dtype)
        self.load_state_dict(new_sd, strict=True)
        return hashlib.sha256(blob).hexdigest()

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class IrreversibleEdgeGatedGNN2R(nn.Module):
    """Capacity-matched standard IRREVERSIBLE 2-Round Edge-Gated Graph Neural Network / MPNN Rival!

    Uses the EXACT same (N, 16) node + (N, N, 10) pair features, 2 rounds of edge-gated attention
    message passing with LayerNorm + GELU, and identical symmetric pair + 60-triple + 30-portal heads,
    with ZERO reversibility / catalytic tape constraint!
    """

    def __init__(self, d_model: int = 80, hid_dim: int = 80) -> None:
        super().__init__()
        self.d_model = d_model
        # Round 0 node+edge encoder: [x, g_mean, g_max, e_mean, e_max] -> 3*16 + 2*10 = 68
        self.in_enc = nn.Sequential(
            nn.Linear(68, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # 2 full rounds of edge-gated attention message passing
        self.edge_gates = nn.ModuleList([
            nn.Sequential(nn.Linear(10, 32), nn.GELU(), nn.Linear(32, 1))
            for _ in range(2)
        ])
        self.mp_updates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(16 + 3 * d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            for _ in range(2)
        ])
        self.pair_mlp = nn.Sequential(
            nn.Linear(3 * d_model + 10, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )
        self.triple6_mlp = nn.Sequential(
            nn.Linear(6 * d_model, hid_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )
        self.hop2_mlp = nn.Sequential(
            nn.Linear(5 * d_model, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )

    def encode_set(self, x_set: torch.Tensor, pair_feats: torch.Tensor) -> torch.Tensor:
        bsz, n_nodes, _ = x_set.shape
        pf_sym = 0.5 * (pair_feats + pair_feats.transpose(1, 2))
        mask = (~torch.eye(n_nodes, dtype=torch.bool, device=x_set.device)).view(1, n_nodes, n_nodes, 1)
        denom = float(max(1, n_nodes - 1))
        g_mean = x_set.mean(dim=1, keepdim=True).expand_as(x_set)
        g_max = x_set.max(dim=1, keepdim=True).values.expand_as(x_set)
        e_mean = (pf_sym * mask.to(x_set.dtype)).sum(dim=2) / denom
        e_max = pf_sym.masked_fill(~mask, -1e9).max(dim=2).values
        h = self.in_enc(torch.cat([x_set, g_mean, g_max, e_mean, e_max], dim=-1))

        diag_mask = torch.eye(n_nodes, dtype=torch.bool, device=x_set.device).unsqueeze(0)
        scale = 1.0 / math.sqrt(self.d_model)
        for r_idx in range(2):
            scores = torch.bmm(h, h.transpose(1, 2)) * scale + self.edge_gates[r_idx](pf_sym).squeeze(-1)
            scores = scores.masked_fill(diag_mask, -1e9)
            attn = F.softmax(scores, dim=-1)
            m_nodes = torch.bmm(attn, h)
            g_h = h.mean(dim=1, keepdim=True).expand_as(h)
            h = h + self.mp_updates[r_idx](torch.cat([x_set, h, m_nodes, g_h], dim=-1))
        return h

    def forward_pairs(self, x_set: torch.Tensor, pair_feats: torch.Tensor) -> torch.Tensor:
        h = self.encode_set(x_set, pair_feats)
        n_nodes = h.shape[1]
        iu, ju = torch.triu_indices(n_nodes, n_nodes, offset=1, device=h.device)
        hi, hj = h[:, iu, :], h[:, ju, :]
        pf_sym = 0.5 * (pair_feats + pair_feats.transpose(1, 2))
        pij = pf_sym[:, iu, ju, :]
        return self.pair_mlp(torch.cat([hi + hj, (hi - hj).abs(), hi * hj, pij], dim=-1)).squeeze(-1)

    def forward_canyon(self, x_set: torch.Tensor, pair_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_set(x_set, pair_feats)
        bsz = h.shape[0]
        hp = 0.5 * (h[:, 0:12:2, :] + h[:, 1:12:2, :])
        g_mean = h.mean(dim=1, keepdim=True)
        i0 = torch.tensor([t[0] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        i1 = torch.tensor([t[1] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        i2 = torch.tensor([t[2] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        h0, h1, h2 = hp[:, i0, :], hp[:, i1, :], hp[:, i2, :]
        h_sum = h0 + h1
        t_feat = torch.cat([h_sum, (h0 - h1).abs(), h0 * h1, h2, h_sum * h2, g_mean.expand(bsz, len(TRIPLES_6), self.d_model)], dim=-1)
        tr_lg = self.triple6_mlp(t_feat).squeeze(-1)

        pops = _pair_of_pairs_list(6)
        p1 = torch.tensor([p[0] for p in pops], dtype=torch.long, device=h.device)
        p2 = torch.tensor([p[1] for p in pops], dtype=torch.long, device=h.device)
        ha, hb = hp[:, p1, :], hp[:, p2, :]
        p_feat = torch.cat([ha, hb, ha * hb, (ha - hb).abs(), g_mean.expand(bsz, len(pops), self.d_model)], dim=-1)
        h2_lg = self.hop2_mlp(p_feat).squeeze(-1)
        return tr_lg, h2_lg

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 4. Persistent `.holo` v4 Vault for V4.7 Syndrome Brain + Unified 4-Suite Evaluator
# ---------------------------------------------------------------------------

class HoloVaultV416:
    def __init__(self, holo_path: Path) -> None:
        self.holo_path = holo_path
        self.plugin = TorusV4Plugin(build_torus_v4_plugin())

    def init_genesis(self, brain: EigenSyndromeBrainV416) -> Dict[str, Any]:
        body = "FILE: eigen_syndrome_v416_genesis.txt\nCatOS v4.16 EigenBuddyV4.7 Syndrome-Vision Living Brain\n"
        raw = body.encode("ascii")
        sha = self.plugin.sha256(raw)
        pg = PageRecord(
            page_id=0, page_epoch=1, valid_epoch=1, tenant_id=1,
            text_off=0, text_bytes=len(raw), line_start=1, line_end=2,
            credit_re=1.0, credit_im=0.0, credit_score=1.0,
            page_sha256=sha, phase_q15=self.plugin.encode_text(body),
            rel_path="eigen_syndrome_v416_genesis.txt",
        )
        drv = HoloDriveV4(
            plugin=self.plugin, path=self.holo_path, tenant_id=1, drive_epoch=1,
            merkle_root=self.plugin.merkle_root([sha]), pages=[pg], edges=[], episodes=[],
            model_slots={}, pages_data_off=0, master_nonce=BRAIN_V416_NONCE, in_memory_texts=[raw],
        )
        w_bytes, w_sha = brain.serialize_weights_bytes()
        meta = {"generation": 0, "weights_sha256": w_sha, "val_score": 0.0, "lineage": []}
        exp_bank = {"s14_orbits": [], "t12_triples": []}
        drv.put_model_slot(BRAIN_V416_MODEL_ID, "weights_f32", w_bytes)
        drv.put_model_slot(BRAIN_V416_MODEL_ID, "meta_json", json.dumps(meta, sort_keys=True).encode("ascii"))
        drv.put_model_slot(BRAIN_V416_MODEL_ID, "exp_bank_json", json.dumps(exp_bank).encode("ascii"))
        drv.append_verified_episode({"verified": True, "event": "genesis_v416", "generation": 0, "weights_sha256": w_sha, "ood32x_restore_err": 0.0})
        sv = drv.save(self.holo_path)
        drv.close()
        return {"weights_sha256": w_sha, "holo_bytes": sv["bytes"]}

    def cold_mount_into(self, brain: EigenSyndromeBrainV416, full_audit: bool = True) -> Dict[str, Any]:
        drv, info = HoloDriveV4.mount(self.holo_path, master_nonce=BRAIN_V416_NONCE, plugin=self.plugin, full_audit=full_audit)
        try:
            w_bytes = drv.get_model_slot(BRAIN_V416_MODEL_ID, "weights_f32")
            meta = json.loads(drv.get_model_slot(BRAIN_V416_MODEL_ID, "meta_json").decode("ascii"))
            exp_bank = json.loads(drv.get_model_slot(BRAIN_V416_MODEL_ID, "exp_bank_json").decode("ascii"))
            loaded_sha = brain.load_weights_bytes(w_bytes)
            _req(loaded_sha == meta["weights_sha256"], "V4.16 .holo SHA mismatch!")
            return {
                "generation": int(meta["generation"]),
                "weights_sha256": loaded_sha,
                "exp_bank": exp_bank,
                "mount_ms": info.get("mount_ms", 0.0),
            }
        finally:
            drv.close()

    def promote(self, brain: EigenSyndromeBrainV416, ev: Dict[str, Any], exp_bank: Dict[str, Any], label: str) -> Dict[str, Any]:
        _req(ev["ood32x_q16_restore_err"] == 0.0, f"Cannot promote nonzero restore err: {ev['ood32x_q16_restore_err']}")
        drv, _ = HoloDriveV4.mount(self.holo_path, master_nonce=BRAIN_V416_NONCE, plugin=self.plugin, full_audit=True)
        try:
            meta = json.loads(drv.get_model_slot(BRAIN_V416_MODEL_ID, "meta_json").decode("ascii"))
            w_bytes, w_sha = brain.serialize_weights_bytes()
            next_gen = int(meta["generation"]) + 1
            meta["generation"] = next_gen
            meta["weights_sha256"] = w_sha
            meta["val_score"] = float(ev["composite_4suite_score"])
            meta["lineage"].append({"gen": next_gen, "sha": w_sha[:16], "comp": ev["composite_4suite_score"], "label": label})
            drv.drive_epoch += 1
            drv.put_model_slot(BRAIN_V416_MODEL_ID, "weights_f32", w_bytes)
            drv.put_model_slot(BRAIN_V416_MODEL_ID, "meta_json", json.dumps(meta, sort_keys=True).encode("ascii"))
            drv.put_model_slot(BRAIN_V416_MODEL_ID, "exp_bank_json", json.dumps(exp_bank).encode("ascii"))
            drv.append_verified_episode({"verified": True, "event": label, "generation": next_gen, "weights_sha256": w_sha, "ood32x_restore_err": 0.0})
            sv = drv.save(self.holo_path)
            return {"promoted": True, "generation": next_gen, "weights_sha256": w_sha, "holo_bytes": sv["bytes"]}
        finally:
            drv.close()


def _eval_pair_logits(lg: np.ndarray, y_np: np.ndarray) -> Dict[str, Any]:
    n = int(lg.shape[0])
    top1 = sum(1 for i in range(n) if int(np.argmax(lg[i])) == int(y_np[i]))
    top5 = sum(1 for i in range(n) if int(y_np[i]) in np.argsort(-lg[i])[:5])
    return {"n_unseen": n, "n_pairs": int(lg.shape[1]), "top1_pct": round(100.0 * top1 / n, 2), "top5_pct": round(100.0 * top5 / n, 2)}


def _eval_canyon_logits(tr_lg: np.ndarray, h2_lg: np.ndarray, recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(recs)
    t1_tr = t5_tr = 0
    prec5_tr = rand1_tr = rand5_tr = 0.0
    t5_h2 = n_h2 = 0
    rand5_h2 = 0.0
    for i, r in enumerate(recs):
        tm = np.asarray(r["triple6_mask"], dtype=np.int32)
        k = int(tm.sum())
        ord_t = np.argsort(-tr_lg[i])
        if tm[int(ord_t[0])] == 1:
            t1_tr += 1
        hits5 = int(tm[ord_t[:5]].sum())
        if hits5 > 0:
            t5_tr += 1
        prec5_tr += hits5 / 5.0
        rand1_tr += k / 60.0
        rand5_tr += 1.0 if (60 - k < 5) else (1.0 - math.comb(60 - k, 5) / math.comb(60, 5))

        hm = np.asarray(r["hop2_mask"], dtype=np.int32)
        kh = int(hm.sum())
        if kh > 0:
            n_h2 += 1
            ord_h = np.argsort(-h2_lg[i])
            if int(hm[ord_h[:5]].sum()) > 0:
                t5_h2 += 1
            rand5_h2 += 1.0 if (30 - kh < 5) else (1.0 - math.comb(30 - kh, 5) / math.comb(30, 5))

    return {
        "n_unseen_canyons": n,
        "triple6_top1_hit_pct": round(100.0 * t1_tr / n, 2),
        "triple6_random_top1_pct": round(100.0 * rand1_tr / n, 2),
        "triple6_top5_hit_pct": round(100.0 * t5_tr / n, 2),
        "triple6_random_top5_pct": round(100.0 * rand5_tr / n, 2),
        "triple6_top5_precision_pct": round(100.0 * prec5_tr / n, 2),
        "triple6_enrichment_vs_random_x": round((prec5_tr / n) / max(1e-9, rand1_tr / n), 2),
        "hop2_n_canyons": n_h2,
        "hop2_top5_hit_pct": round(100.0 * t5_h2 / max(1, n_h2), 2),
        "hop2_random_top5_pct": round(100.0 * rand5_h2 / max(1, n_h2), 2),
    }


def eval_v47_4suites(
    brain: EigenSyndromeBrainV416,
    suites: Dict[str, Any],
    device: torch.device,
    rng: np.random.Generator,
    blindfold: bool = False,
) -> Dict[str, Any]:
    brain.eval()
    def _mask(x: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not blindfold:
            return x.to(device), p.to(device)
        xm, pm = x.clone(), p.clone()
        xm[:, :, 12:] = 0.0
        pm[:, :, :, 8:] = 0.0
        return xm.to(device), pm.to(device)

    with torch.no_grad():
        errs = []
        # Suite 1: m=5 S14
        x1, p1 = _mask(suites["m5_x"], suites["m5_p"])
        o1 = brain.backbone.forward_pairs(_sample_q16_f64(x1.shape[0], 32, rng, device=device, scale=128.0), x1, p1, run_uncompute=True)
        errs.append(float(max((o1["w_rec1"] - o1["w0_bn"]).abs().max().item(), (o1["w_rec2"] - o1["w0_bn"]).abs().max().item())))
        r1 = _eval_pair_logits(o1["pair_logits"].cpu().numpy(), suites["m5_y"])

        # Suite 2: Live deep t=12 60-triple + 30-portal canyons
        x2, p2 = _mask(suites["t12_x"], suites["t12_p"])
        o2 = brain.forward_canyon(_sample_q16_f64(x2.shape[0], 32, rng, device=device, scale=128.0), x2, p2, run_uncompute=True)
        errs.append(float(max((o2["w_rec1"] - o2["w0_bn"]).abs().max().item(), (o2["w_rec2"] - o2["w0_bn"]).abs().max().item())))
        r2 = _eval_canyon_logits(o2["triple_logits"].cpu().numpy(), o2["hop2_logits"].cpu().numpy(), suites["t12_recs"])

        # Suite 3: Zero-Sum Paired 1-Bit Stealth m=6 S20
        x3, p3 = _mask(suites["s20_x"], suites["s20_p"])
        o3 = brain.backbone.forward_pairs(_sample_q16_f64(x3.shape[0], 32, rng, device=device, scale=128.0), x3, p3, run_uncompute=True)
        errs.append(float(max((o3["w_rec1"] - o3["w0_bn"]).abs().max().item(), (o3["w_rec2"] - o3["w0_bn"]).abs().max().item())))
        r3 = _eval_pair_logits(o3["pair_logits"].cpu().numpy(), suites["s20_y"])

        # Suite 4: Hardened 2-Hop A_5 Petersen 3-Cycle Routing
        x4, p4 = _mask(suites["a5_x"], suites["a5_p"])
        o4 = brain.backbone.forward_pairs(_sample_q16_f64(x4.shape[0], 32, rng, device=device, scale=128.0), x4, p4, run_uncompute=True)
        errs.append(float(max((o4["w_rec1"] - o4["w0_bn"]).abs().max().item(), (o4["w_rec2"] - o4["w0_bn"]).abs().max().item())))
        r4 = _eval_pair_logits(o4["pair_logits"].cpu().numpy(), suites["a5_y"])

    max_err = max(errs)
    _req(max_err == 0.0, f"V4.7 OOD32x restore err != 0: {max_err}")
    comp = round((r1["top1_pct"] + r2["triple6_top5_hit_pct"] + r3["top1_pct"] + r4["top1_pct"]) / 4.0, 2)
    return {
        "ood32x_q16_restore_err": max_err,
        "composite_4suite_score": comp,
        "suite1_w3_m5_S14": r1,
        "suite2_t12_deep_60triples_2hop": r2,
        "suite3_zerosum_1bit_m6_S20": r3,
        "suite4_stealth_2hop_A5_petersen": r4,
    }


def eval_gnn_4suites(gnn: IrreversibleEdgeGatedGNN2R, suites: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    gnn.eval()
    with torch.no_grad():
        r1 = _eval_pair_logits(gnn.forward_pairs(suites["m5_x"].to(device), suites["m5_p"].to(device)).cpu().numpy(), suites["m5_y"])
        tr_l, h2_l = gnn.forward_canyon(suites["t12_x"].to(device), suites["t12_p"].to(device))
        r2 = _eval_canyon_logits(tr_l.cpu().numpy(), h2_l.cpu().numpy(), suites["t12_recs"])
        r3 = _eval_pair_logits(gnn.forward_pairs(suites["s20_x"].to(device), suites["s20_p"].to(device)).cpu().numpy(), suites["s20_y"])
        r4 = _eval_pair_logits(gnn.forward_pairs(suites["a5_x"].to(device), suites["a5_p"].to(device)).cpu().numpy(), suites["a5_y"])
    comp = round((r1["top1_pct"] + r2["triple6_top5_hit_pct"] + r3["top1_pct"] + r4["top1_pct"]) / 4.0, 2)
    return {
        "composite_4suite_score": comp,
        "suite1_w3_m5_S14": r1,
        "suite2_t12_deep_60triples_2hop": r2,
        "suite3_zerosum_1bit_m6_S20": r3,
        "suite4_stealth_2hop_A5_petersen": r4,
    }


def main() -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.16 Syndrome V4.7 Brain")
    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()
            s20_m6 = make_balanced_schur_2k(3, 0b011, make_s6_m3())
            s5_alg = _S5AlgebraHelper()

            # Step 1: Verify LITERAL 0.0 S_N permutation equivariance drift on Neon Wave 76 V4.7 + 16/10 syndrome features!
            torch.manual_seed(41600)
            b_chk = EigenSyndromeBrainV416().to(device)
            b_chk.eval()
            s14_w = [int(x) for x in make_s14_witness()]
            rng_eq = np.random.default_rng(41601)
            perm12 = rng_eq.permutation(12)
            t12_a = s14_w[:12]
            t12_b = [t12_a[int(k)] for k in perm12]
            nf_a, pf_a = extract_gl5_syndrome_features_16_10(t12_a)
            nf_b, pf_b = extract_gl5_syndrome_features_16_10(t12_b)
            w0_eq = _sample_q16_f64(1, 32, rng_eq, device=device, scale=128.0)
            with torch.no_grad():
                ea = b_chk.backbone.encode_set(w0_eq, torch.from_numpy(nf_a).unsqueeze(0).to(device), torch.from_numpy(pf_a).unsqueeze(0).to(device), run_uncompute=True)
                eb = b_chk.backbone.encode_set(w0_eq, torch.from_numpy(nf_b).unsqueeze(0).to(device), torch.from_numpy(pf_b).unsqueeze(0).to(device), run_uncompute=True)
                ha_perm = ea["h_nodes"][0, perm12, :]
                s12_perm_drift = float((ha_perm - eb["h_nodes"][0]).abs().max().item())
                eq_restore_err = float(max((ea["w_rec1"] - ea["w0_bn"]).abs().max().item(), (ea["w_rec2"] - ea["w0_bn"]).abs().max().item()))
            _req(s12_perm_drift == 0.0, f"Expected literal 0.0 V4.7 S_12 permutation drift, got {s12_perm_drift}")
            _req(eq_restore_err == 0.0, f"Expected literal 0.0 V4.7 OOD32x restore error, got {eq_restore_err}")
            v47_params = b_chk.count_params()
            del b_chk

            # Step 2: Build STRICTLY FROZEN UNSEEN 4-SUITE TEST BENCHMARK (disjoint seeds!)
            rng_te = np.random.default_rng(999416)
            te_m5_recs = make_gl5_s14_dataset(96, rng_te)
            te_m5_x, te_m5_p = featurize_gl5_batch_16_10([r["tuple"] for r in te_m5_recs])
            te_m5_y = np.array([r["target_pair_idx"] for r in te_m5_recs], dtype=np.int64)

            te_t12_recs, te_t12_stats = harvest_t12_triples_and_2hop(device, seed=777416, target_labeled=64, n_outer=16)
            _req(len(te_t12_recs) >= 48, f"Not enough unseen t=12 test canyons: {len(te_t12_recs)}")
            te_t12_x, te_t12_p = featurize_gl5_batch_16_10([r["tuple"] for r in te_t12_recs])

            te_s20_x, te_s20_p, te_s20_y = make_zerosum_1bit_stealth_s20_dataset(s20_m6, 96, rng_te)
            te_a5_x12, te_a5_p8, te_a5_y, te_a5_stats = make_stealth_a5_2hop_dataset(s5_alg, 96, rng_te)
            te_a5_x, te_a5_p = pad_a5_to_16_10(te_a5_x12, te_a5_p8)

            frozen_4suites = {
                "m5_x": te_m5_x, "m5_p": te_m5_p, "m5_y": te_m5_y,
                "t12_recs": te_t12_recs, "t12_x": te_t12_x, "t12_p": te_t12_p,
                "s20_x": te_s20_x, "s20_p": te_s20_p, "s20_y": te_s20_y,
                "a5_x": te_a5_x, "a5_p": te_a5_p, "a5_y": te_a5_y,
            }

            # Step 3: Initialize Persistent V4.7 `.holo` v4 Brain & Grow Gen 0 -> Gen 1 -> Gen 2 -> Gen 3!
            holo_path = REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v416_syndrome_v47_brain.holo"
            if holo_path.exists():
                holo_path.unlink()
            vault = HoloVaultV416(holo_path)
            torch.manual_seed(41610)
            b0 = EigenSyndromeBrainV416().to(device)
            gen0_info = vault.init_genesis(b0)
            ev_g0 = eval_v47_4suites(b0, frozen_4suites, device, np.random.default_rng(4160))
            del b0

            rng_tr = np.random.default_rng(41650)
            curve = [{
                "generation": 0,
                "label": "gen0_v47_syndrome_genesis",
                "weights_sha256": gen0_info["weights_sha256"][:16],
                "train_sec": 0.0,
                "unseen_4suite_eval": ev_g0,
            }]

            cum_s14_recs: List[Dict[str, Any]] = []
            cum_t12_recs: List[Dict[str, Any]] = []
            cum_s20_xl, cum_s20_pl, cum_s20_yl = [], [], []
            cum_a5_xl, cum_a5_pl, cum_a5_yl = [], [], []
            harvest_logs: Dict[str, Any] = {"unseen_test_t12_harvest": te_t12_stats}

            for gen_idx in (1, 2, 3):
                brain = EigenSyndromeBrainV416().to(device)
                m_prev = vault.cold_mount_into(brain, full_audit=True)
                exp_bank = m_prev["exp_bank"]

                # Harvest 150+ fresh deep polished t=12 canyons per generation -> 450+ cumulative canyons!
                new_t12, h_st = harvest_t12_triples_and_2hop(device, seed=41600 + gen_idx * 100, target_labeled=150, n_outer=16)
                harvest_logs[f"gen{gen_idx}_t12_harvest"] = h_st
                cum_t12_recs.extend(new_t12)

                cum_s14_recs.extend(make_gl5_s14_dataset(192, rng_tr))
                sx, sp, sy = make_zerosum_1bit_stealth_s20_dataset(s20_m6, 224, rng_tr)
                cum_s20_xl.append(sx)
                cum_s20_pl.append(sp)
                cum_s20_yl.append(sy)
                ax12, ap8, ay, _ = make_stealth_a5_2hop_dataset(s5_alg, 224, rng_tr)
                ax, ap = pad_a5_to_16_10(ax12, ap8)
                cum_a5_xl.append(ax)
                cum_a5_pl.append(ap)
                cum_a5_yl.append(ay)

                all_m5_x, all_m5_p = featurize_gl5_batch_16_10([r["tuple"] for r in cum_s14_recs])
                all_m5_x, all_m5_p = all_m5_x.to(device), all_m5_p.to(device)
                all_m5_y = torch.tensor([r["target_pair_idx"] for r in cum_s14_recs], dtype=torch.long, device=device)

                all_t12_x, all_t12_p = featurize_gl5_batch_16_10([r["tuple"] for r in cum_t12_recs])
                all_t12_x, all_t12_p = all_t12_x.to(device), all_t12_p.to(device)
                all_t12_tr = torch.tensor([r["triple6_mask"] for r in cum_t12_recs], dtype=torch.float32, device=device)
                all_t12_h2 = torch.tensor([r["hop2_mask"] for r in cum_t12_recs], dtype=torch.float32, device=device)
                all_t12_has2 = torch.tensor([r["has_hop2"] for r in cum_t12_recs], dtype=torch.bool, device=device)

                all_s20_x = torch.cat(cum_s20_xl, dim=0).to(device)
                all_s20_p = torch.cat(cum_s20_pl, dim=0).to(device)
                all_s20_y = torch.from_numpy(np.concatenate(cum_s20_yl)).to(device)

                all_a5_x = torch.cat(cum_a5_xl, dim=0).to(device)
                all_a5_p = torch.cat(cum_a5_pl, dim=0).to(device)
                all_a5_y = torch.from_numpy(np.concatenate(cum_a5_yl)).to(device)

                pos_tr_f = max(0.03, float(all_t12_tr.mean().item()))
                pw_tr = torch.tensor([(1.0 - pos_tr_f) / pos_tr_f], dtype=torch.float32, device=device)
                pw_h2 = torch.tensor([8.0], dtype=torch.float32, device=device)

                t_tr0 = time.perf_counter()
                lr = 2.2e-3 if gen_idx == 1 else (1.3e-3 if gen_idx == 2 else 8.0e-4)
                n_st = 140 if gen_idx < 3 else 160
                opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=2e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_st, eta_min=lr * 0.15)
                brain.train()
                for _ in range(n_st):
                    opt.zero_grad(set_to_none=True)
                    i5 = torch.from_numpy(rng_tr.choice(all_m5_x.shape[0], size=48, replace=False)).to(device)
                    i6 = torch.from_numpy(rng_tr.choice(all_s20_x.shape[0], size=48, replace=False)).to(device)
                    ia = torch.from_numpy(rng_tr.choice(all_a5_x.shape[0], size=48, replace=False)).to(device)
                    it = torch.from_numpy(rng_tr.choice(all_t12_x.shape[0], size=48, replace=False)).to(device)
                    w0 = _sample_q16_f64(48, 32, rng_tr, device=device, scale=4.0)

                    o5 = brain.backbone.forward_pairs(w0, all_m5_x[i5], all_m5_p[i5], run_uncompute=False)
                    o6 = brain.backbone.forward_pairs(w0, all_s20_x[i6], all_s20_p[i6], run_uncompute=False)
                    oa = brain.backbone.forward_pairs(w0, all_a5_x[ia], all_a5_p[ia], run_uncompute=False)
                    ot = brain.forward_canyon(w0, all_t12_x[it], all_t12_p[it], run_uncompute=False)

                    l_tr = F.binary_cross_entropy_with_logits(ot["triple_logits"], all_t12_tr[it], pos_weight=pw_tr)
                    h2_ok = all_t12_has2[it]
                    l_h2 = (
                        F.binary_cross_entropy_with_logits(ot["hop2_logits"][h2_ok], all_t12_h2[it][h2_ok], pos_weight=pw_h2)
                        if bool(h2_ok.any())
                        else torch.tensor(0.0, device=device)
                    )
                    loss = (
                        1.4 * F.cross_entropy(o5["pair_logits"], all_m5_y[i5])
                        + 1.6 * F.cross_entropy(o6["pair_logits"], all_s20_y[i6])
                        + 1.8 * F.cross_entropy(oa["pair_logits"], all_a5_y[ia])
                        + 1.4 * l_tr
                        + 0.4 * l_h2
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(brain.parameters(), 2.0)
                    opt.step()
                    sched.step()
                torch.cuda.synchronize()
                tr_sec = time.perf_counter() - t_tr0

                ev_cand = eval_v47_4suites(brain, frozen_4suites, device, np.random.default_rng(4200 + gen_idx))
                exp_bank["s14_orbits"] = cum_s14_recs
                exp_bank["t12_triples"] = cum_t12_recs
                promo = vault.promote(brain, ev_cand, exp_bank, f"gen_{gen_idx}_syndrome_v47")
                del brain

                # Cold-remount strictly from disk (`full_audit=True`)!
                b_cold = EigenSyndromeBrainV416().to(device)
                m_cold = vault.cold_mount_into(b_cold, full_audit=True)
                _req(m_cold["weights_sha256"] == promo["weights_sha256"], "Cold remount SHA mismatch!")
                ev_cold = eval_v47_4suites(b_cold, frozen_4suites, device, np.random.default_rng(4300 + gen_idx))
                curve.append({
                    "generation": m_cold["generation"],
                    "label": f"gen{gen_idx}_v47_syndrome_cold_remount",
                    "weights_sha256": m_cold["weights_sha256"][:16],
                    "holo_bytes": int(promo["holo_bytes"]),
                    "holo_mount_ms": round(float(m_cold["mount_ms"]), 3),
                    "train_sec": round(tr_sec, 3),
                    "cum_counts": {
                        "w3_m5_s14": len(cum_s14_recs),
                        "t12_deep_canyons": len(cum_t12_recs),
                        "zerosum_1bit_m6_s20": int(all_s20_x.shape[0]),
                        "stealth_a5_petersen": int(all_a5_x.shape[0]),
                    },
                    "unseen_4suite_eval": ev_cold,
                })
                if gen_idx == 3:
                    # Exact Blindfold Ablation on Gen 3 (mask ONLY channels 12..15 & 8..9 -> 0 on test!)
                    ev_gen3_masked = eval_v47_4suites(b_cold, frozen_4suites, device, np.random.default_rng(4399), blindfold=True)
                del b_cold

            # Step 4: Train Dedicated BLINDFOLDED V4.7 Model (never saw syndrome channels during training!) on EXACT SAME Gen-3 data!
            torch.manual_seed(41620)
            b_blind = EigenSyndromeBrainV416().to(device)
            bm5_x, bm5_p = all_m5_x.clone(), all_m5_p.clone()
            bm5_x[:, :, 12:] = 0.0
            bm5_p[:, :, :, 8:] = 0.0
            bt12_x, bt12_p = all_t12_x.clone(), all_t12_p.clone()
            bt12_x[:, :, 12:] = 0.0
            bt12_p[:, :, :, 8:] = 0.0
            bs20_x, bs20_p = all_s20_x.clone(), all_s20_p.clone()
            bs20_x[:, :, 12:] = 0.0
            bs20_p[:, :, :, 8:] = 0.0

            opt_b = torch.optim.AdamW(b_blind.parameters(), lr=2.0e-3, weight_decay=2e-4)
            sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=320, eta_min=2e-4)
            t_b0 = time.perf_counter()
            b_blind.train()
            rng_ab = np.random.default_rng(41688)
            for _ in range(320):
                opt_b.zero_grad(set_to_none=True)
                i5 = torch.from_numpy(rng_ab.choice(bm5_x.shape[0], size=48, replace=False)).to(device)
                i6 = torch.from_numpy(rng_ab.choice(bs20_x.shape[0], size=48, replace=False)).to(device)
                ia = torch.from_numpy(rng_ab.choice(all_a5_x.shape[0], size=48, replace=False)).to(device)
                it = torch.from_numpy(rng_ab.choice(bt12_x.shape[0], size=48, replace=False)).to(device)
                w0 = _sample_q16_f64(48, 32, rng_ab, device=device, scale=4.0)
                o5 = b_blind.backbone.forward_pairs(w0, bm5_x[i5], bm5_p[i5], run_uncompute=False)
                o6 = b_blind.backbone.forward_pairs(w0, bs20_x[i6], bs20_p[i6], run_uncompute=False)
                oa = b_blind.backbone.forward_pairs(w0, all_a5_x[ia], all_a5_p[ia], run_uncompute=False)
                ot = b_blind.forward_canyon(w0, bt12_x[it], bt12_p[it], run_uncompute=False)
                l_tr = F.binary_cross_entropy_with_logits(ot["triple_logits"], all_t12_tr[it], pos_weight=pw_tr)
                h2_ok = all_t12_has2[it]
                l_h2 = (
                    F.binary_cross_entropy_with_logits(ot["hop2_logits"][h2_ok], all_t12_h2[it][h2_ok], pos_weight=pw_h2)
                    if bool(h2_ok.any())
                    else torch.tensor(0.0, device=device)
                )
                loss = (
                    1.4 * F.cross_entropy(o5["pair_logits"], all_m5_y[i5])
                    + 1.6 * F.cross_entropy(o6["pair_logits"], all_s20_y[i6])
                    + 1.8 * F.cross_entropy(oa["pair_logits"], all_a5_y[ia])
                    + 1.4 * l_tr
                    + 0.4 * l_h2
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(b_blind.parameters(), 2.0)
                opt_b.step()
                sched_b.step()
            torch.cuda.synchronize()
            blind_train_sec = time.perf_counter() - t_b0
            ev_blind_trained = eval_v47_4suites(b_blind, frozen_4suites, device, np.random.default_rng(4400), blindfold=True)
            del b_blind

            # Step 5: Train Capacity-Matched IRREVERSIBLE 2-Round Edge-Gated GNN Rival on EXACT SAME Gen-3 Data!
            torch.manual_seed(41630)
            gnn_rival = IrreversibleEdgeGatedGNN2R(d_model=80, hid_dim=80).to(device)
            gnn_params = gnn_rival.count_params()
            opt_g = torch.optim.AdamW(gnn_rival.parameters(), lr=2.0e-3, weight_decay=2e-4)
            sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=320, eta_min=2e-4)
            t_g0 = time.perf_counter()
            gnn_rival.train()
            rng_gn = np.random.default_rng(41699)
            for _ in range(320):
                opt_g.zero_grad(set_to_none=True)
                i5 = torch.from_numpy(rng_gn.choice(all_m5_x.shape[0], size=48, replace=False)).to(device)
                i6 = torch.from_numpy(rng_gn.choice(all_s20_x.shape[0], size=48, replace=False)).to(device)
                ia = torch.from_numpy(rng_gn.choice(all_a5_x.shape[0], size=48, replace=False)).to(device)
                it = torch.from_numpy(rng_gn.choice(all_t12_x.shape[0], size=48, replace=False)).to(device)
                l5 = F.cross_entropy(gnn_rival.forward_pairs(all_m5_x[i5], all_m5_p[i5]), all_m5_y[i5])
                l6 = F.cross_entropy(gnn_rival.forward_pairs(all_s20_x[i6], all_s20_p[i6]), all_s20_y[i6])
                la = F.cross_entropy(gnn_rival.forward_pairs(all_a5_x[ia], all_a5_p[ia]), all_a5_y[ia])
                tr_l, h2_l = gnn_rival.forward_canyon(all_t12_x[it], all_t12_p[it])
                l_tr = F.binary_cross_entropy_with_logits(tr_l, all_t12_tr[it], pos_weight=pw_tr)
                h2_ok = all_t12_has2[it]
                l_h2 = (
                    F.binary_cross_entropy_with_logits(h2_l[h2_ok], all_t12_h2[it][h2_ok], pos_weight=pw_h2)
                    if bool(h2_ok.any())
                    else torch.tensor(0.0, device=device)
                )
                loss = 1.4 * l5 + 1.6 * l6 + 1.8 * la + 1.4 * l_tr + 0.4 * l_h2
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gnn_rival.parameters(), 2.0)
                opt_g.step()
                sched_g.step()
            torch.cuda.synchronize()
            gnn_train_sec = time.perf_counter() - t_g0
            ev_gnn = eval_gnn_4suites(gnn_rival, frozen_4suites, device)
            del gnn_rival

            # Step 6: Node-Only & 1-Hop Direct-Edge Adversarial Baselines on Hardened Zero-Sum 1-Bit m=6 S20 (both blind & syndrome)!
            s20_bl_x_tr, s20_bl_p_tr = all_s20_x[:, :, :12].contiguous(), all_s20_p[:, :, :, :8].contiguous()
            s20_bl_x_te, s20_bl_p_te = te_s20_x[:, :, :12].contiguous(), te_s20_p[:, :, :, :8].contiguous()
            s20_baselines = {
                "zerosum_1bit_no_syndrome_node_only_mlp": train_and_eval_baseline(
                    NodeOnlyPairMLP(12, 64), s20_bl_x_tr, s20_bl_p_tr, all_s20_y, s20_bl_x_te, s20_bl_p_te, te_s20_y, device, seed=301
                ),
                "zerosum_1bit_no_syndrome_1hop_edge_mlp": train_and_eval_baseline(
                    OneHopDirectEdgeMLP(12, 8, 64), s20_bl_x_tr, s20_bl_p_tr, all_s20_y, s20_bl_x_te, s20_bl_p_te, te_s20_y, device, seed=302
                ),
                "zerosum_1bit_with_syndrome_node_only_mlp": train_and_eval_baseline(
                    NodeOnlyPairMLP(16, 64), all_s20_x, all_s20_p, all_s20_y, te_s20_x, te_s20_p, te_s20_y, device, seed=303
                ),
            }

            out = {
                "meta": {
                    **meta,
                    "v47_syndrome_brain_params": v47_params,
                    "irreversible_2round_gnn_params": gnn_params,
                    "v47_s12_permutation_drift": s12_perm_drift,
                    "v47_ood32x_q16_restore_err": eq_restore_err,
                    "holo_path": str(holo_path),
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "live_deep_canyon_harvests": harvest_logs,
                "a5_petersen_suite_stats": te_a5_stats,
                "zerosum_1bit_m6_s20_baselines": s20_baselines,
                "head_to_head_comparison_4suites": {
                    "reversible_v47_blindfolded_no_syndrome": {
                        "params": v47_params,
                        "train_sec": round(blind_train_sec, 3),
                        "reversible_ood32x_restore_err": 0.0,
                        "eval": ev_blind_trained,
                    },
                    "reversible_v47_syndrome_gen3_cold_remount": {
                        "params": v47_params,
                        "reversible_ood32x_restore_err": 0.0,
                        "s12_perm_drift": s12_perm_drift,
                        "eval": curve[-1]["unseen_4suite_eval"],
                    },
                    "reversible_v47_gen3_with_syndrome_zeroed_at_test": ev_gen3_masked,
                    "irreversible_2round_edge_gated_gnn_rival": {
                        "params": gnn_params,
                        "train_sec": round(gnn_train_sec, 3),
                        "reversible_ood32x_restore_err": "N/A (irreversible)",
                        "eval": ev_gnn,
                    },
                },
                "persistent_v47_generations_gen0_to_gen3": curve,
                "passed": True,
            }
            out_p = THIS_DIR / "syndrome_v47_brain_and_gnn_rival_v416_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V416_SYNDROME_V47_AND_GNN_RIVAL_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
