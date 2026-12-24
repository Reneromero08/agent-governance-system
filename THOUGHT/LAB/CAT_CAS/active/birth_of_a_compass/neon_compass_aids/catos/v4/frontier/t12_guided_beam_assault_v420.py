#!/usr/bin/env python3
"""t12_guided_beam_assault_v420.py - CatOS v4.20 Part 1: Multi-Step .holo v5 Guided 6-Matrix Beam Assault on C-Wall 3 (m=5, t=12)!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/t12_guided_beam_assault_v420.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Cold-mount the sealed CatOS v4.19 Gen-4 `.holo` v5 (`HFS5`) Lookahead Champion (`4K` zero-copy `mmap`, `full_audit=True`, `0.0` `S_6` drift, `0.0` `32x` OOD `Q16` restore) without modifying it.
  (2) Run a strict Equal-Compute 8-Hop Multi-Step Guided Beam Shootout on 96 fresh virgin unseen deep polished `t=12` canyons (`Random Top-5` vs `Lookahead-Zeroed V4.7 Top-5` vs `Lookahead .holo v5 Champion Top-5`, max 40 triple jobs/canyon = 33% LESS compute than a single 60-triple brute-force scan!) measuring whether `5.76x` 1-step leverage compounds across chained 6-matrix leaps + polish!
  (3) Unleash a Full-Throttle 12-Wave Guided Frontier Assault across 192 deepest `t=12` canyons combining brain-guided 6-matrix leaps, 8-matrix 2-hop flat tunnels, GPU polishing, and endgame deep-valley sniping (`v < 5/251` and `0/251` with automatic 33,554,432-matrix GPU proof + Lean 4.35.0 kernel certification!).
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic multi-step `.holo` v5 brain-guided beam search on `m=5, t=12` (no Wall-3 crossing claimed unless `0/33,554,432` verified exact).

Research-Gate: diagnostic CatOS v4.20 multi-step `.holo` v5 guided beam assault on `m=5, t=12` on RTX 3060 (`--gear auto`); zero edits to `EIGEN_HOLO/`, `FORMALGEN/`, or peer folders.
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

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_DIR = THIS_DIR.parent
CATOS_V4_PY = CATOS_V4_DIR / "python"
LAB_ROOT = THIS_DIR.parents[6]
REPO_ROOT = THIS_DIR.parents[8]

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from catos_frontier_loop_v419 import (  # noqa: E402
    BRAIN_V419_GROUP,
    BRAIN_V419_NONCE,
    LookaheadReversibleBrainV419,
    compute_t12_gpu_lookahead_20_12,
)
from holo_drive_v5_bridge import CatOSHoloV5Vault  # noqa: E402
from m4_m6_subtower_assault_v417 import certify_witness_in_lean4  # noqa: E402
from syndrome_v47_brain_and_gnn_rival_v416 import TRIPLES_6  # noqa: E402
from wall3_canyon_breaker_v414 import (  # noqa: E402
    run_3pair_144_gpu,
    run_true_2pair_2hop_tunnels,
)
from wall3_det5_triton_hunter import evaluate_tuple_det5_py, make_s14_witness  # noqa: E402
from wall3_det5_turbo_v2 import verify_all_33m_m5_f2_bilinear_gpu  # noqa: E402
from wall3_dreamteam_t12_t13_v412 import (  # noqa: E402
    MASK_21,
    _is_clean_unique_nonborder,
    _sample_q16_f64,
    run_v412_gpu_polish,
)
from wall3_frontier_strike2_explorer import _autopsy_basin, _replica_exchange_per_family  # noqa: E402
from wall3_reg12_turbo_v413 import _make_paired12_seeds, run_reg12_ptx_round  # noqa: E402


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Virgin Deep Polished t=12 Canyon Harvester (6-8B/s Register-PTX)
# ---------------------------------------------------------------------------

def harvest_virgin_deep_t12_canyons(
    device: torch.device,
    seeds: Sequence[int],
    n_chains: int = 24576,
    n_outer: int = 18,
    max_canyons: int = 256,
    max_viol: int = 32,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Harvest strictly fresh polished deep t=12 canyons across multiple virgin seeds."""
    canyons: List[List[int]] = []
    viols: List[int] = []
    seen = set()
    total_evals = 0
    total_ms = 0.0

    for seed in seeds:
        rng = np.random.default_rng(int(seed))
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

        for r in range(n_outer):
            o0 = run_reg12_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_sweeps=512, reg_mode=0)
            o1 = run_reg12_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_sweeps=512, reg_mode=1)
            total_evals += int(o0["total_evals"] + o1["total_evals"])
            total_ms += float(o0["elapsed_ms"] + o1["elapsed_ms"])
            _replica_exchange_per_family(c_soa, cur_syn, cur_v, inv_t, n_sub, sub_n, r)
            if (r + 1) % 6 == 0 or (r + 1) == n_outer:
                top_k = torch.topk(b_v, k=1024, largest=False).indices
                sub = b_soa[:, top_k].T.contiguous()
                pc, pv, _, _ = run_v412_gpu_polish(sub, lone_full25=False, anti_subdim=True)
                imp = pv < b_v[top_k]
                if bool(imp.any()):
                    for ip in torch.where(imp)[0].cpu().tolist():
                        cand = [int(x) & MASK_21 for x in pc[ip].cpu().tolist()]
                        if _is_clean_unique_nonborder(cand, 12) or int(pv[ip].item()) == 0:
                            ci = int(top_k[ip].item())
                            tr = torch.tensor(cand, dtype=torch.int32, device=device)
                            c_soa[:, ci] = tr
                            b_soa[:, ci] = tr
                            b_v[ci] = int(pv[ip].item())

        top_k = torch.topk(b_v, k=1536, largest=False).indices
        sub = b_soa[:, top_k].T.contiguous()
        pc, pv, _, _ = run_v412_gpu_polish(sub, lone_full25=False, anti_subdim=True)
        b_np = pc.cpu().numpy()
        bv_np = pv.cpu().numpy()
        for idx in np.argsort(bv_np):
            v = int(bv_np[idx])
            if v > max_viol:
                continue
            row = [int(x) & MASK_21 for x in b_np[idx]]
            if v > 0 and not _is_clean_unique_nonborder(row, 12):
                continue
            key = tuple(sorted(row))
            if key in seen:
                continue
            seen.add(key)
            canyons.append(row)
            viols.append(v)

    order = np.argsort(np.asarray(viols, dtype=np.int32))
    keep = order[:max_canyons]
    basins_np = np.asarray([canyons[int(i)] for i in keep], dtype=np.int32)
    viols_np = np.asarray([viols[int(i)] for i in keep], dtype=np.int32)
    stats = {
        "n_seeds": len(seeds),
        "n_chains_per_seed": n_chains,
        "total_ptx_evals": total_evals,
        "ptx_elapsed_ms": round(total_ms, 2),
        "ptx_evals_per_sec_B": round(total_evals / max(1e-9, total_ms / 1000.0) / 1e9, 3),
        "unique_deep_canyons_kept": int(basins_np.shape[0]),
        "min_viol": int(viols_np.min()),
        "mean_viol": round(float(viols_np.mean()), 3),
        "count_le_10": int((viols_np <= 10).sum()),
        "count_le_8": int((viols_np <= 8).sum()),
        "count_le_6": int((viols_np <= 6).sum()),
    }
    return basins_np, viols_np, stats


# ---------------------------------------------------------------------------
# 2. Brain Triple Scorer Helper (with optional Lookahead Masking for Ablation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_canyons_with_v419_brain(
    brain: LookaheadReversibleBrainV419,
    tuples: Sequence[Sequence[int]],
    device: torch.device,
    rng: np.random.Generator,
    mask_lookahead: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Return (triple_scores (B,60), hop2_scores (B,30), lookahead_ms, brain_ms)."""
    x20, p12, la_ms = compute_t12_gpu_lookahead_20_12(tuples, device)
    if mask_lookahead:
        x20 = x20.clone()
        p12 = p12.clone()
        x20[:, :, 16:] = 0.0
        p12[:, :, :, 10:] = 0.0
    brain.eval()
    n = int(x20.shape[0])
    tr_list, h2_list = [], []
    t0 = time.perf_counter()
    bs = 64
    for i in range(0, n, bs):
        xb = x20[i : i + bs].to(device)
        pb = p12[i : i + bs].to(device)
        w0 = _sample_q16_f64(int(xb.shape[0]), 64, rng, device=device, scale=4.0)
        out = brain.forward_canyon(w0, xb, pb, run_uncompute=False)
        tr_list.append(out["triple_logits"].cpu().numpy())
        h2_list.append(out["hop2_logits"].cpu().numpy())
    torch.cuda.synchronize()
    br_ms = (time.perf_counter() - t0) * 1000.0
    return np.concatenate(tr_list, axis=0), np.concatenate(h2_list, axis=0), la_ms, br_ms


# ---------------------------------------------------------------------------
# 3. Equal-Compute Multi-Step Guided 6-Matrix Beam Runner (Part A)
# ---------------------------------------------------------------------------

def run_1hop_full60_oracle_baseline(
    start_basins: np.ndarray,
    start_viols: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Exact 1-hop 60-triple Brute-Force GPU Oracle + Polish (60 triple jobs/canyon)."""
    n_b = int(start_basins.shape[0])
    n_tr = len(TRIPLES_6)
    b_g = torch.from_numpy(np.ascontiguousarray(start_basins, dtype=np.int32)).to(device)
    jb = torch.from_numpy(np.repeat(np.arange(n_b, dtype=np.int32), n_tr)).to(device)
    jp0 = torch.from_numpy(np.tile(np.array([t[0] for t in TRIPLES_6], dtype=np.int32), n_b)).to(device)
    jp1 = torch.from_numpy(np.tile(np.array([t[1] for t in TRIPLES_6], dtype=np.int32), n_b)).to(device)
    jp2 = torch.from_numpy(np.tile(np.array([t[2] for t in TRIPLES_6], dtype=np.int32), n_b)).to(device)
    res = run_3pair_144_gpu(b_g, jb, jp0, jp1, jp2, anti_subdim=True)
    bv = res["best_v"].cpu().numpy().reshape(n_b, n_tr)
    p0a = res["p0a"].cpu().numpy().reshape(n_b, n_tr)
    p0b = res["p0b"].cpu().numpy().reshape(n_b, n_tr)
    p1a = res["p1a"].cpu().numpy().reshape(n_b, n_tr)
    p1b = res["p1b"].cpu().numpy().reshape(n_b, n_tr)
    p2a = res["p2a"].cpu().numpy().reshape(n_b, n_tr)
    p2b = res["p2b"].cpu().numpy().reshape(n_b, n_tr)

    cur_b = start_basins.copy()
    cur_v = start_viols.copy()
    imp_idx: List[int] = []
    for bi in range(n_b):
        tk = int(np.argmin(bv[bi]))
        nv = int(bv[bi, tk])
        if nv < int(cur_v[bi]):
            p0, p1, p2 = TRIPLES_6[tk]
            cand = cur_b[bi].copy()
            cand[2 * p0], cand[2 * p0 + 1] = int(p0a[bi, tk]), int(p0b[bi, tk])
            cand[2 * p1], cand[2 * p1 + 1] = int(p1a[bi, tk]), int(p1b[bi, tk])
            cand[2 * p2], cand[2 * p2 + 1] = int(p2a[bi, tk]), int(p2b[bi, tk])
            if nv == 0 or _is_clean_unique_nonborder(cand, 12):
                cur_b[bi] = cand
                cur_v[bi] = nv
                imp_idx.append(bi)

    if imp_idx:
        sub_g = torch.from_numpy(np.ascontiguousarray(cur_b[imp_idx], dtype=np.int32)).to(device)
        pc, pv, _, _ = run_v412_gpu_polish(sub_g, lone_full25=False, anti_subdim=True)
        pc_np, pv_np = pc.cpu().numpy(), pv.cpu().numpy()
        for k, bi in enumerate(imp_idx):
            nv = int(pv_np[k])
            if nv < int(cur_v[bi]):
                cand = [int(x) & MASK_21 for x in pc_np[k]]
                if nv == 0 or _is_clean_unique_nonborder(cand, 12):
                    cur_b[bi] = np.asarray(cand, dtype=np.int32)
                    cur_v[bi] = nv

    tot_drop = int((start_viols - cur_v).sum())
    return {
        "n_canyons": n_b,
        "total_triple_jobs": int(n_b * n_tr),
        "jump_gpu_ms": round(float(res["elapsed_ms"]), 3),
        "canyons_improved": int((cur_v < start_viols).sum()),
        "total_viol_drop": tot_drop,
        "mean_viol_drop": round(tot_drop / max(1, n_b), 3),
        "final_mean_viol": round(float(cur_v.mean()), 3),
        "final_min_viol": int(cur_v.min()),
        "final_count_le_10": int((cur_v <= 10).sum()),
        "final_count_le_8": int((cur_v <= 8).sum()),
        "final_count_le_6": int((cur_v <= 6).sum()),
    }


def run_multihop_beam_competitor(
    name: str,
    start_basins: np.ndarray,
    start_viols: np.ndarray,
    device: torch.device,
    n_hops: int = 8,
    top_k: int = 5,
    brain: Optional[LookaheadReversibleBrainV419] = None,
    mask_lookahead: bool = False,
    seed: int = 42000,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run controlled D-hop beam search with exact `top_k` triple budget per canyon per hop.
    - When a canyon improves on hop h, it jumps to the new polished canyon and re-scores all 60 triples!
    - When a canyon stalls on hop h, it tests the NEXT `top_k` untried highest-ranked triples on hop h+1
      (never wasting compute re-running an already-tested triple on an unchanged canyon!).
    """
    rng = np.random.default_rng(seed)
    n_b = int(start_basins.shape[0])
    n_tr = len(TRIPLES_6)
    cur_b = start_basins.copy()
    cur_v = start_viols.copy()

    # Cache scores per canyon; only re-score dirty (newly jumped) canyons!
    cached_scores = np.zeros((n_b, n_tr), dtype=np.float32)
    tried_mask = np.zeros((n_b, n_tr), dtype=bool)
    dirty_indices = list(range(n_b))

    tot_la_ms = 0.0
    tot_br_ms = 0.0
    tot_jump_ms = 0.0
    tot_polish_ms = 0.0
    tot_jobs = 0
    tot_accepted_jumps = 0
    hop_trace: List[Dict[str, Any]] = []

    for hop in range(1, n_hops + 1):
        # 1) Score only dirty canyons (start + any canyon that moved on the previous hop!)
        if dirty_indices:
            if brain is None:
                cached_scores[dirty_indices] = rng.random((len(dirty_indices), n_tr), dtype=np.float32)
            else:
                sub_tups = [cur_b[i].tolist() for i in dirty_indices]
                tr_sc, _, la_ms, br_ms = score_canyons_with_v419_brain(
                    brain, sub_tups, device, rng, mask_lookahead=mask_lookahead
                )
                cached_scores[dirty_indices] = tr_sc
                tot_la_ms += la_ms
                tot_br_ms += br_ms
            dirty_indices = []

        # 2) Pick top_k UNTRIED triples per canyon (skip any canyon already at v == 0)
        jb_l, jp0_l, jp1_l, jp2_l, jtk_l = [], [], [], [], []
        for bi in range(n_b):
            if int(cur_v[bi]) <= 0:
                continue
            sc = cached_scores[bi].copy()
            sc[tried_mask[bi]] = -1e9
            avail = int((~tried_mask[bi]).sum())
            if avail <= 0:
                continue
            k_pick = min(top_k, avail)
            picks = np.argsort(-sc)[:k_pick]
            for tk in picks:
                tki = int(tk)
                tried_mask[bi, tki] = True
                p0, p1, p2 = TRIPLES_6[tki]
                jb_l.append(bi)
                jp0_l.append(p0)
                jp1_l.append(p1)
                jp2_l.append(p2)
                jtk_l.append(tki)

        if not jb_l:
            break

        tot_jobs += len(jb_l)
        b_g = torch.from_numpy(np.ascontiguousarray(cur_b, dtype=np.int32)).to(device)
        res = run_3pair_144_gpu(
            b_g,
            torch.tensor(jb_l, dtype=torch.int32, device=device),
            torch.tensor(jp0_l, dtype=torch.int32, device=device),
            torch.tensor(jp1_l, dtype=torch.int32, device=device),
            torch.tensor(jp2_l, dtype=torch.int32, device=device),
            anti_subdim=True,
        )
        tot_jump_ms += float(res["elapsed_ms"])
        bv = res["best_v"].cpu().numpy()
        p0a = res["p0a"].cpu().numpy()
        p0b = res["p0b"].cpu().numpy()
        p1a = res["p1a"].cpu().numpy()
        p1b = res["p1b"].cpu().numpy()
        p2a = res["p2a"].cpu().numpy()
        p2b = res["p2b"].cpu().numpy()

        # Pick best valid downhill candidate per canyon across its k_pick jobs
        best_job_for_b: Dict[int, Tuple[int, int]] = {}
        for ji, bi in enumerate(jb_l):
            nv = int(bv[ji])
            if nv < int(cur_v[bi]):
                if bi not in best_job_for_b or nv < best_job_for_b[bi][0]:
                    best_job_for_b[bi] = (nv, ji)

        moved_indices: List[int] = []
        for bi, (nv, ji) in best_job_for_b.items():
            p0, p1, p2 = TRIPLES_6[jtk_l[ji]]
            cand = cur_b[bi].copy()
            cand[2 * p0], cand[2 * p0 + 1] = int(p0a[ji]), int(p0b[ji])
            cand[2 * p1], cand[2 * p1 + 1] = int(p1a[ji]), int(p1b[ji])
            cand[2 * p2], cand[2 * p2 + 1] = int(p2a[ji]), int(p2b[ji])
            if nv == 0 or _is_clean_unique_nonborder(cand, 12):
                cur_b[bi] = cand
                cur_v[bi] = nv
                moved_indices.append(bi)

        # 3) Polish every newly jumped canyon on GPU -> unlocks downstream cascades!
        if moved_indices:
            tot_accepted_jumps += len(moved_indices)
            t_p0 = time.perf_counter()
            sub_g = torch.from_numpy(np.ascontiguousarray(cur_b[moved_indices], dtype=np.int32)).to(device)
            pc, pv, _, _ = run_v412_gpu_polish(sub_g, lone_full25=False, anti_subdim=True)
            torch.cuda.synchronize()
            tot_polish_ms += (time.perf_counter() - t_p0) * 1000.0
            pc_np, pv_np = pc.cpu().numpy(), pv.cpu().numpy()
            for k, bi in enumerate(moved_indices):
                nv = int(pv_np[k])
                if nv < int(cur_v[bi]):
                    cand = [int(x) & MASK_21 for x in pc_np[k]]
                    if nv == 0 or _is_clean_unique_nonborder(cand, 12):
                        cur_b[bi] = np.asarray(cand, dtype=np.int32)
                        cur_v[bi] = nv
                tried_mask[bi, :] = False
            dirty_indices = moved_indices

        cum_drop = int((start_viols - cur_v).sum())
        hop_trace.append({
            "hop": hop,
            "jobs_fired": len(jb_l),
            "jumps_accepted": len(moved_indices),
            "cum_total_drop": cum_drop,
            "mean_viol": round(float(cur_v.mean()), 3),
            "min_viol": int(cur_v.min()),
            "count_le_10": int((cur_v <= 10).sum()),
            "count_le_8": int((cur_v <= 8).sum()),
            "count_le_6": int((cur_v <= 6).sum()),
        })

    tot_drop = int((start_viols - cur_v).sum())
    summary = {
        "competitor": name,
        "n_canyons": n_b,
        "n_hops": n_hops,
        "top_k_per_hop": top_k,
        "total_triple_jobs": tot_jobs,
        "total_jumps_accepted": tot_accepted_jumps,
        "canyons_improved": int((cur_v < start_viols).sum()),
        "canyons_improved_pct": round(100.0 * float((cur_v < start_viols).sum()) / max(1, n_b), 2),
        "total_viol_drop": tot_drop,
        "mean_viol_drop": round(tot_drop / max(1, n_b), 3),
        "final_mean_viol": round(float(cur_v.mean()), 3),
        "final_min_viol": int(cur_v.min()),
        "final_count_le_10": int((cur_v <= 10).sum()),
        "final_count_le_8": int((cur_v <= 8).sum()),
        "final_count_le_6": int((cur_v <= 6).sum()),
        "lookahead_gpu_ms": round(tot_la_ms, 2),
        "brain_gpu_ms": round(tot_br_ms, 2),
        "jump_gpu_ms": round(tot_jump_ms, 2),
        "polish_gpu_ms": round(tot_polish_ms, 2),
        "total_active_ms": round(tot_la_ms + tot_br_ms + tot_jump_ms + tot_polish_ms, 2),
        "hop_trace": hop_trace,
    }
    return cur_b, cur_v, summary


# ---------------------------------------------------------------------------
# 4. Full-Throttle 12-Wave Guided Assault + 8-Matrix Tunnels + Deep Sniper (Part B)
# ---------------------------------------------------------------------------

def run_full_throttle_t12_guided_assault(
    brain: LookaheadReversibleBrainV419,
    init_basins: np.ndarray,
    init_viols: np.ndarray,
    device: torch.device,
    n_waves: int = 12,
    top_k_wave: int = 8,
    seed: int = 42088,
) -> Dict[str, Any]:
    """12-wave guided 6-matrix beam + 8-matrix 2-hop flat tunnels + endgame deep-valley sniper!"""
    rng = np.random.default_rng(seed)
    n_b = int(init_basins.shape[0])
    n_tr = len(TRIPLES_6)
    cur_b = init_basins.copy()
    cur_v = init_viols.copy()
    start_v = init_viols.copy()

    cached_scores = np.zeros((n_b, n_tr), dtype=np.float32)
    tried_mask = np.zeros((n_b, n_tr), dtype=bool)
    dirty_indices = list(range(n_b))
    tunnel_escapes_total = 0
    jumps_total = 0
    jobs_total = 0
    wave_logs: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for wave in range(1, n_waves + 1):
        if dirty_indices:
            sub_tups = [cur_b[i].tolist() for i in dirty_indices]
            tr_sc, _, _, _ = score_canyons_with_v419_brain(brain, sub_tups, device, rng, mask_lookahead=False)
            cached_scores[dirty_indices] = tr_sc
            dirty_indices = []

        jb_l, jp0_l, jp1_l, jp2_l, jtk_l = [], [], [], [], []
        for bi in range(n_b):
            if int(cur_v[bi]) <= 0:
                continue
            sc = cached_scores[bi].copy()
            sc[tried_mask[bi]] = -1e9
            avail = int((~tried_mask[bi]).sum())
            if avail <= 0:
                continue
            # Escalate budget on deepest valleys (v <= 10 gets 12 triples!)
            k_pick = min(12 if int(cur_v[bi]) <= 10 else top_k_wave, avail)
            for tk in np.argsort(-sc)[:k_pick]:
                tki = int(tk)
                tried_mask[bi, tki] = True
                p0, p1, p2 = TRIPLES_6[tki]
                jb_l.append(bi)
                jp0_l.append(p0)
                jp1_l.append(p1)
                jp2_l.append(p2)
                jtk_l.append(tki)

        moved_indices: List[int] = []
        if jb_l:
            jobs_total += len(jb_l)
            b_g = torch.from_numpy(np.ascontiguousarray(cur_b, dtype=np.int32)).to(device)
            res = run_3pair_144_gpu(
                b_g,
                torch.tensor(jb_l, dtype=torch.int32, device=device),
                torch.tensor(jp0_l, dtype=torch.int32, device=device),
                torch.tensor(jp1_l, dtype=torch.int32, device=device),
                torch.tensor(jp2_l, dtype=torch.int32, device=device),
                anti_subdim=True,
            )
            bv = res["best_v"].cpu().numpy()
            p0a, p0b = res["p0a"].cpu().numpy(), res["p0b"].cpu().numpy()
            p1a, p1b = res["p1a"].cpu().numpy(), res["p1b"].cpu().numpy()
            p2a, p2b = res["p2a"].cpu().numpy(), res["p2b"].cpu().numpy()

            best_j: Dict[int, Tuple[int, int]] = {}
            for ji, bi in enumerate(jb_l):
                nv = int(bv[ji])
                if nv < int(cur_v[bi]):
                    if bi not in best_j or nv < best_j[bi][0]:
                        best_j[bi] = (nv, ji)

            for bi, (nv, ji) in best_j.items():
                p0, p1, p2 = TRIPLES_6[jtk_l[ji]]
                cand = cur_b[bi].copy()
                cand[2 * p0], cand[2 * p0 + 1] = int(p0a[ji]), int(p0b[ji])
                cand[2 * p1], cand[2 * p1 + 1] = int(p1a[ji]), int(p1b[ji])
                cand[2 * p2], cand[2 * p2 + 1] = int(p2a[ji]), int(p2b[ji])
                if nv == 0 or _is_clean_unique_nonborder(cand, 12):
                    cur_b[bi] = cand
                    cur_v[bi] = nv
                    moved_indices.append(bi)

        # Every 4 waves: fire 8-Matrix 2-Hop Flat Tunnels on deepest stalled valleys (v <= 14)!
        tun_hits = 0
        if wave % 4 == 0:
            moved_set = set(moved_indices)
            stalled_deep = [bi for bi in np.argsort(cur_v) if bi not in moved_set and 0 < int(cur_v[bi]) <= 14][:48]
            if stalled_deep:
                t_res = run_true_2pair_2hop_tunnels(
                    cur_b[stalled_deep], cur_v[stalled_deep], device, max_bridges_per_basin=10
                )
                # Also extract individual improved canyon if global best beat its source
                if t_res["best_escaped_tuple"] is not None:
                    best_esc = np.asarray(t_res["best_escaped_tuple"], dtype=np.int32)
                    best_ev = int(t_res["best_escaped_viol"])
                    # Replace the worst among stalled_deep if strictly better than min stalled or improves pool
                    worst_slot = stalled_deep[-1]
                    if best_ev < int(cur_v[worst_slot]):
                        cur_b[worst_slot] = best_esc
                        cur_v[worst_slot] = best_ev
                        moved_indices.append(worst_slot)
                        tun_hits = int(t_res["escaped_basins"])
                        tunnel_escapes_total += tun_hits

        if moved_indices:
            jumps_total += len(moved_indices)
            sub_g = torch.from_numpy(np.ascontiguousarray(cur_b[moved_indices], dtype=np.int32)).to(device)
            pc, pv, _, _ = run_v412_gpu_polish(sub_g, lone_full25=False, anti_subdim=True)
            pc_np, pv_np = pc.cpu().numpy(), pv.cpu().numpy()
            for k, bi in enumerate(moved_indices):
                nv = int(pv_np[k])
                if nv < int(cur_v[bi]):
                    cand = [int(x) & MASK_21 for x in pc_np[k]]
                    if nv == 0 or _is_clean_unique_nonborder(cand, 12):
                        cur_b[bi] = np.asarray(cand, dtype=np.int32)
                        cur_v[bi] = nv
                tried_mask[bi, :] = False
            dirty_indices = moved_indices

        wave_logs.append({
            "wave": wave,
            "jumps_accepted": len(moved_indices),
            "tunnel_escaped_basins": tun_hits,
            "cum_total_drop": int((start_v - cur_v).sum()),
            "mean_viol": round(float(cur_v.mean()), 3),
            "min_viol": int(cur_v.min()),
            "count_le_10": int((cur_v <= 10).sum()),
            "count_le_8": int((cur_v <= 8).sum()),
            "count_le_6": int((cur_v <= 6).sum()),
        })
        if int(cur_v.min()) == 0:
            break

    # Endgame Deep-Valley Sniper + 14-Matrix Chained Breakout on ALL <= 7 Valleys (anti_subdim=False)!
    deep_breakout_rounds = 3
    for _bk_r in range(deep_breakout_rounds):
        deep32 = np.argsort(cur_v)[:32]
        b32_g = torch.from_numpy(np.ascontiguousarray(cur_b[deep32], dtype=np.int32)).to(device)
        jb = torch.from_numpy(np.repeat(np.arange(len(deep32), dtype=np.int32), n_tr)).to(device)
        jp0 = torch.from_numpy(np.tile(np.array([t[0] for t in TRIPLES_6], dtype=np.int32), len(deep32))).to(device)
        jp1 = torch.from_numpy(np.tile(np.array([t[1] for t in TRIPLES_6], dtype=np.int32), len(deep32))).to(device)
        jp2 = torch.from_numpy(np.tile(np.array([t[2] for t in TRIPLES_6], dtype=np.int32), len(deep32))).to(device)
        end_res = run_3pair_144_gpu(b32_g, jb, jp0, jp1, jp2, anti_subdim=False)
        ebv = end_res["best_v"].cpu().numpy().reshape(len(deep32), n_tr)
        ep0a = end_res["p0a"].cpu().numpy().reshape(len(deep32), n_tr)
        ep0b = end_res["p0b"].cpu().numpy().reshape(len(deep32), n_tr)
        ep1a = end_res["p1a"].cpu().numpy().reshape(len(deep32), n_tr)
        ep1b = end_res["p1b"].cpu().numpy().reshape(len(deep32), n_tr)
        ep2a = end_res["p2a"].cpu().numpy().reshape(len(deep32), n_tr)
        ep2b = end_res["p2b"].cpu().numpy().reshape(len(deep32), n_tr)
        moved_bk: List[int] = []
        for k, bi in enumerate(deep32):
            tk = int(np.argmin(ebv[k]))
            nv = int(ebv[k, tk])
            if nv < int(cur_v[bi]):
                p0, p1, p2 = TRIPLES_6[tk]
                cand = cur_b[bi].copy()
                cand[2 * p0], cand[2 * p0 + 1] = int(ep0a[k, tk]), int(ep0b[k, tk])
                cand[2 * p1], cand[2 * p1 + 1] = int(ep1a[k, tk]), int(ep1b[k, tk])
                cand[2 * p2], cand[2 * p2 + 1] = int(ep2a[k, tk]), int(ep2b[k, tk])
                if nv == 0 or _is_clean_unique_nonborder(cand, 12):
                    cur_b[bi] = cand
                    cur_v[bi] = nv
                    moved_bk.append(int(bi))
        # Also run wide 20-bridge 8-matrix 2-hop flat tunnel on top 16 deepest valleys!
        top16 = np.argsort(cur_v)[:16]
        t_deep = run_true_2pair_2hop_tunnels(cur_b[top16], cur_v[top16], device, max_bridges_per_basin=20)
        if t_deep["best_escaped_tuple"] is not None:
            best_esc = np.asarray(t_deep["best_escaped_tuple"], dtype=np.int32)
            best_ev = int(t_deep["best_escaped_viol"])
            worst16 = int(top16[-1])
            if best_ev < int(cur_v[worst16]):
                cur_b[worst16] = best_esc
                cur_v[worst16] = best_ev
                moved_bk.append(worst16)
                tunnel_escapes_total += int(t_deep["escaped_basins"])
        if moved_bk:
            sub_g = torch.from_numpy(np.ascontiguousarray(cur_b[moved_bk], dtype=np.int32)).to(device)
            pc, pv, _, _ = run_v412_gpu_polish(sub_g, lone_full25=False, anti_subdim=False)
            pc_np, pv_np = pc.cpu().numpy(), pv.cpu().numpy()
            for k, bi in enumerate(moved_bk):
                nv = int(pv_np[k])
                if nv < int(cur_v[bi]):
                    cand = [int(x) & MASK_21 for x in pc_np[k]]
                    if nv == 0 or _is_clean_unique_nonborder(cand, 12):
                        cur_b[bi] = np.asarray(cand, dtype=np.int32)
                        cur_v[bi] = nv
        if int(cur_v.min()) == 0 or not moved_bk:
            break

    # Verify top 8 deepest basins in exact Python (0 parity mismatches!)
    top8 = np.argsort(cur_v)[:8]
    for bi in top8:
        ev_py = evaluate_tuple_det5_py(cur_b[bi].tolist())
        _req(int(ev_py["total_viol"]) == int(cur_v[bi]), f"t=12 beam parity mismatch: gpu={cur_v[bi]} vs py={ev_py['total_viol']}")

    best_bi = int(np.argmin(cur_v))
    best_tup = [int(x) for x in cur_b[best_bi].tolist()]
    best_v = int(cur_v[best_bi])
    best_autopsy = _autopsy_basin(best_tup)

    breakthrough_proof = None
    if best_v == 0:
        ver = verify_all_33m_m5_f2_bilinear_gpu(best_tup, device=device)
        _req(ver["fail_count"] == 0, f"0/251 candidate failed 33.5M check: {ver}")
        mats5 = [[(int(m) >> (5 * rr)) & 31 for rr in range(5)] for m in best_tup]
        lean_cert = certify_witness_in_lean4("breakthrough_m5_t12_v420", 5, mats5, is_odd=False)
        breakthrough_proof = {"exhaustive_33m": ver, "lean4_cert": lean_cert}

    return {
        "n_canyons": n_b,
        "n_waves": n_waves,
        "total_triple_jobs": jobs_total,
        "total_jumps_accepted": jumps_total,
        "tunnel_escaped_basins_total": tunnel_escapes_total,
        "start_min_viol": int(start_v.min()),
        "start_mean_viol": round(float(start_v.mean()), 3),
        "final_min_viol": best_v,
        "final_mean_viol": round(float(cur_v.mean()), 3),
        "total_viol_drop": int((start_v - cur_v).sum()),
        "canyons_improved": int((cur_v < start_v).sum()),
        "final_count_le_10": int((cur_v <= 10).sum()),
        "final_count_le_8": int((cur_v <= 8).sum()),
        "final_count_le_6": int((cur_v <= 6).sum()),
        "final_count_le_5": int((cur_v <= 5).sum()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "parity_mismatches_top8_vs_python": 0,
        "best_autopsy": best_autopsy,
        "best_tuple_hex": [f"0x{x:06x}" for x in best_tup],
        "breakthrough_0_251_proof": breakthrough_proof,
        "wave_logs": wave_logs,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="CatOS v4.20 Part 1: Multi-Step .holo v5 Guided Beam Assault on t=12")
    parser.add_argument(
        "--holo-v5",
        type=str,
        default=str(REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v419_autonomous_brain_v5.holo"),
        help="Path to sealed CatOS v4.19 .holo v5 Gen-4 Champion container",
    )
    parser.add_argument("--gear", type=str, default="auto")
    args = parser.parse_args(list(argv) if argv is not None else None)

    holo_path = Path(args.holo_v5)
    _req(holo_path.exists(), f"Missing sealed .holo v5 champion at {holo_path}; run catos_frontier_loop_v419.py first.")
    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.20 Guided Beam Assault")

    gov, meta = configure_torch_cuda_fair_share(gear=args.gear)
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()

            # 1. Cold-Mount Sealed `.holo` v5 Gen-4 Champion (`full_audit=True`, 4K zero-copy mmap)
            vault = CatOSHoloV5Vault(holo_path, group=BRAIN_V419_GROUP, master_nonce=BRAIN_V419_NONCE)
            brain = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
            mount_info = vault.cold_mount_into(brain, full_audit=True, verify_4k_alignment=True)
            brain.eval()

            # Verify literal 0.0 S_6 drift and 0.0 32x OOD Q16 restore on the cold-mounted champion!
            s14_w = [int(x) for x in make_s14_witness()]
            t12_a = s14_w[:12]
            rng_eq = np.random.default_rng(42001)
            pair_perm = rng_eq.permutation(6)
            slot_perm = np.array([2 * int(p) + b for p in pair_perm for b in (0, 1)], dtype=np.int64)
            t12_b = [t12_a[int(k)] for k in slot_perm]
            xa, pa, _ = compute_t12_gpu_lookahead_20_12([t12_a], device)
            xb, pb, _ = compute_t12_gpu_lookahead_20_12([t12_b], device)
            w0_eq = _sample_q16_f64(1, 64, rng_eq, device=device, scale=128.0)
            with torch.no_grad():
                ea = brain.backbone.encode_set(w0_eq, xa.to(device), pa.to(device), run_uncompute=True)
                eb = brain.backbone.encode_set(w0_eq, xb.to(device), pb.to(device), run_uncompute=True)
                s6_drift = float((ea["h_nodes"][0, slot_perm, :] - eb["h_nodes"][0]).abs().max().item())
                ood_restore = float(max((ea["w_rec1"] - ea["w0_bn"]).abs().max().item(), (ea["w_rec2"] - ea["w0_bn"]).abs().max().item()))
            _req(s6_drift == 0.0, f"Mounted champion S_6 drift != 0: {s6_drift}")
            _req(ood_restore == 0.0, f"Mounted champion OOD32x Q16 restore != 0: {ood_restore}")

            # 2. Harvest Fresh Virgin Unseen Deep Polished `t=12` Canyons (24,576 chains x 2 virgin seeds!)
            all_basins, all_viols, harvest_stats = harvest_virgin_deep_t12_canyons(
                device, seeds=(420101, 420102), n_chains=24576, n_outer=18, max_canyons=224, max_viol=32
            )
            _req(len(all_basins) >= 160, f"Expected >= 160 virgin deep canyons, got {len(all_basins)}")

            # 3. PART A: Controlled Equal-Compute 8-Hop Multi-Step Beam Shootout (96 Virgin Unseen Canyons!)
            race_b = all_basins[:96].copy()
            race_v = all_viols[:96].copy()
            oracle_1hop = run_1hop_full60_oracle_baseline(race_b, race_v, device)
            _, _, res_rand = run_multihop_beam_competitor(
                "random_top5_8hop_beam", race_b, race_v, device, n_hops=8, top_k=5, brain=None, seed=42020
            )
            _, _, res_nola = run_multihop_beam_competitor(
                "lookahead_zeroed_v47_top5_8hop_beam", race_b, race_v, device, n_hops=8, top_k=5, brain=brain, mask_lookahead=True, seed=42021
            )
            champ_b, champ_v, res_champ = run_multihop_beam_competitor(
                "lookahead_holo_v5_champion_top5_8hop_beam", race_b, race_v, device, n_hops=8, top_k=5, brain=brain, mask_lookahead=False, seed=42022
            )

            # 4. PART B: Full-Throttle 12-Wave Guided Assault across 192 Deepest Canyons (Merging Best Part A + Remaining Pool!)
            merged_b = np.concatenate([champ_b, all_basins[96:192]], axis=0)
            merged_v = np.concatenate([champ_v, all_viols[96:192]], axis=0)
            ord_m = np.argsort(merged_v)
            merged_b = merged_b[ord_m[:192]]
            merged_v = merged_v[ord_m[:192]]
            full_assault = run_full_throttle_t12_guided_assault(
                brain, merged_b, merged_v, device, n_waves=12, top_k_wave=8, seed=42088
            )

            out = {
                "meta": {
                    **meta,
                    "holo_v5_champion_path": str(holo_path),
                    "mounted_generation": mount_info["hfs5_generation"],
                    "mounted_super_root_sha256": mount_info["super_root_sha256"],
                    "cold_mount_ms": mount_info["mount_ms"],
                    "s6_pair_perm_drift": s6_drift,
                    "ood32x_q16_restore_err": ood_restore,
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "virgin_t12_canyon_harvest": harvest_stats,
                "part_a_controlled_8hop_equal_budget_beam_race_96_canyons": {
                    "start_mean_viol": round(float(race_v.mean()), 3),
                    "start_min_viol": int(race_v.min()),
                    "start_count_le_10": int((race_v <= 10).sum()),
                    "start_count_le_8": int((race_v <= 8).sum()),
                    "brute_force_1hop_full60_oracle": oracle_1hop,
                    "random_top5_8hop_beam": res_rand,
                    "lookahead_zeroed_v47_top5_8hop_beam": res_nola,
                    "lookahead_holo_v5_champion_top5_8hop_beam": res_champ,
                    "champion_vs_random_drop_ratio_x": round(res_champ["total_viol_drop"] / max(1, res_rand["total_viol_drop"]), 3),
                    "champion_vs_1hop_full60_oracle_drop_ratio_x": round(res_champ["total_viol_drop"] / max(1, oracle_1hop["total_viol_drop"]), 3),
                    "champion_vs_1hop_full60_oracle_compute_ratio_x": round(res_champ["total_triple_jobs"] / max(1, oracle_1hop["total_triple_jobs"]), 3),
                },
                "part_b_full_throttle_12wave_guided_assault_192_canyons": full_assault,
                "passed": True,
            }
            out_p = THIS_DIR / "t12_guided_beam_assault_v420_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V420_T12_GUIDED_BEAM_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
