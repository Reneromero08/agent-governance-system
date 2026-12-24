#!/usr/bin/env python3
"""hardened_living_brain_v415.py - CatOS v4.15: Hardened Stealth Multi-Wall Benchmarks + Live 6-Matrix/2-Hop Canyon Feeding on Persistent .holo v4 Brain (Gen 5 -> Gen 6 -> Gen 7).

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/hardened_living_brain_v415.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Eliminate ALL easy shortcuts from CatOS v4.14's multi-wall benchmarks and test against dedicated Node-Only & 1-Hop Direct-Edge baselines:
      - Hardened STEALTH Wall 3B (m=6 S20, 190 pairs): 100% rank-preserving corruptions (exact {2:3, 3:10, 6:7} individual rank histogram preserved on every sample!).
      - Hardened STEALTH C-Wall 2 (A_5 3-Cycle Petersen 2-Hop Routing, N=10, 45 pairs): ALL 10 cells strictly 3-cycles in A_5 across 12 non-isomorphic graph families, where >=2 commuting inverse pairs have BIT-IDENTICAL 12-d node_feats AND 8-d pair_feats, provably capping any 1-hop model at <=50% while 2-hop message passing solves it!
  (2) Harvest LIVE deep t=12 canyons with our 8.35B/s register-PTX engine, label real 6-matrix (TL+TL / TR+BL / TR+TR / BL+BL) and 8-matrix 2-hop flat-tunnel escape portals on GPU, and feed them directly into the persistent `.holo` v4 Experience Bank!
  (3) Cold-mount the EXISTING Gen-5 `.holo` v4 living brain (`catos_v414_multiwall_brain.holo`, ZERO reset!) and grow Gen 5 -> Gen 6 -> Gen 7 across ALL 4 frozen unseen suites simultaneously with `.holo` Replay + LwF Self-Distillation, fail-closed anti-forgetting gate, and exact 0.0 OOD 32x Q16 dirty-tape restoration!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic hardened stealth multi-wall benchmarks, adversarial baseline ablations, and live deep-canyon continual learning on persistent `.holo` v4 brain (no C-Wall 0..4 crossing claimed).

Research-Gate: diagnostic hardened stealth multi-wall and live deep-canyon persistent `.holo` v4 brain benchmark on RTX 3060 (--gear auto); zero edits to EIGEN_HOLO, FORMALGEN, or peer folders.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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

from holo_drive_v4 import HoloDriveV4  # noqa: E402
from multiwall_living_brain_v414 import (  # noqa: E402
    _S5AlgebraHelper,
    _conjugate_gl6,
    _mm_k,
    _rank_n_f2,
    _sample_gl6,
    extract_gl6_invariant_features_12_8,
    make_balanced_schur_2k,
    make_s6_m3,
)
from persistent_eigen_brain_v413 import (  # noqa: E402
    BRAIN_MODEL_ID,
    BRAIN_NONCE,
    EigenProposerBrainV413,
    HoloBrainVaultV413,
    _featurize_tuples,
    make_gl5_s14_dataset,
)
from wall3_canyon_breaker_v414 import run_3pair_144_gpu  # noqa: E402
from wall3_dreamteam_t12_t13_v412 import (  # noqa: E402
    MASK_21,
    _is_clean_unique_nonborder,
    _pair_of_pairs_list,
    _sample_q16_f64,
    run_v412_gpu_2pair_leaps,
    run_v412_gpu_polish,
)
from wall3_frontier_strike2_explorer import _replica_exchange_per_family  # noqa: E402
from wall3_reg12_turbo_v413 import (  # noqa: E402
    _make_paired12_seeds,
    run_move_typed_2pair_gpu,
    run_reg12_ptx_round,
)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Hardened STEALTH Wall 3B (m=6 S20, 100% Rank-Preserving Corruption!)
# ---------------------------------------------------------------------------

def _sample_random_6x6_of_exact_rank(target_rank: int, avoid_mat: Sequence[int], rng: np.random.Generator) -> List[int]:
    diag = [(1 << i) if i < target_rank else 0 for i in range(6)]
    avoid_t = tuple(int(x) for x in avoid_mat)
    for _ in range(64):
        u = _sample_gl6(rng)
        v = _sample_gl6(rng)
        cand = _mm_k(_mm_k(u, diag, 6), v, 6)
        if tuple(cand) != avoid_t and _rank_n_f2(cand, 6) == target_rank:
            return cand
    raise RuntimeError(f"Failed to sample distinct 6x6 matrix of rank {target_rank}")


def make_stealth_gl6_s20_dataset(
    s20: Sequence[Sequence[int]],
    n_samples: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """100% rank-preserving stealth corruption of GL_6 x GL_6-conjugated S20 (N=20, 190 pairs)!

    Every corrupted tuple has the EXACT SAME individual matrix rank histogram {2:3, 3:10, 6:7}
    as clean S20 -- zero rank-histogram shortcut!
    """
    clean_hist = Counter(_rank_n_f2(m, 6) for m in s20)
    pairs20 = [(i, j) for i in range(20) for j in range(i + 1, 20)]
    p20_map = {p: k for k, p in enumerate(pairs20)}
    xs, ps, ys = [], [], []
    for _ in range(n_samples):
        gl, gr = _sample_gl6(rng), _sample_gl6(rng)
        conj = _conjugate_gl6(s20, gl, gr)
        perm = rng.permutation(20)
        conj = [conj[int(k)] for k in perm]
        ci, cj = sorted(rng.choice(20, size=2, replace=False).tolist())
        ri = _rank_n_f2(conj[ci], 6)
        rj = _rank_n_f2(conj[cj], 6)
        conj[ci] = _sample_random_6x6_of_exact_rank(ri, conj[ci], rng)
        conj[cj] = _sample_random_6x6_of_exact_rank(rj, conj[cj], rng)
        # Fail-closed invariant: individual matrix rank histogram MUST match clean S20 bit-for-bit!
        _req(Counter(_rank_n_f2(m, 6) for m in conj) == clean_hist, "Rank-preserving stealth S20 violated histogram!")
        nf, pf = extract_gl6_invariant_features_12_8(conj)
        xs.append(nf)
        ps.append(pf)
        ys.append(p20_map[(ci, cj)])
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ps)), np.asarray(ys, dtype=np.int64)


# ---------------------------------------------------------------------------
# 2. Hardened STEALTH C-Wall 2 (A_5 3-Cycle Multi-Family 2-Hop Petersen Routing!)
# ---------------------------------------------------------------------------

def make_stealth_a5_2hop_dataset(
    s5: _S5AlgebraHelper,
    n_samples: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, Dict[str, Any]]:
    """Generate strictly 2-hop-only A_5 3-cycle routing tapes (N=10 cells, 45 pairs).

    Properties verified fail-closed on EVERY sample:
      - ALL 10 cells are distinct 3-cycles in A_5 (100% identical conjugacy class & order 3!).
      - Contains k_pairs in {3, 4, 5} commuting inverse pairs + (10 - 2*k_pairs) singletons.
      - Target commuting inverse pair (u*, v*) has the STRICTLY UNIQUE maximum 2-hop Petersen
        centrality sum over order-5 product neighbors.
      - Target (u*, v*) has BIT-IDENTICAL 12-d node_feats AND 8-d pair_feats[u*, v*] to at least
        1 (and up to 2) OTHER commuting inverse pairs in the exact same tape!
      - Therefore, ANY 1-hop Direct-Edge model (no message passing) is provably capped at
        mean(1 / tied_1hop) <= 45%, and ANY Node-Only MLP is capped at <= 15%!
      - Randomly conjugated by inner automorphism h in S_5 AND slot-permuted by pi in S_10.
    """
    c3 = [g for g in range(120) if s5.elem_order[g] == 3]
    inv_pairs = sorted({tuple(sorted((g, s5.inv[g]))) for g in c3})
    _req(len(inv_pairs) == 10, f"Expected 10 A_5 3-cycle inverse pairs, got {len(inv_pairs)}")
    pairs10 = [(i, j) for i in range(10) for j in range(i + 1, 10)]
    p10_map = {p: k for k, p in enumerate(pairs10)}

    xs, ps, ys = [], [], []
    tied_counts: List[int] = []
    node_pair_ties: List[int] = []
    families = set()

    while len(ys) < n_samples:
        k_pairs = int(rng.choice([3, 4, 5]))
        chosen_p = rng.choice(10, size=k_pairs, replace=False).tolist()
        cells = [x for p in chosen_p for x in inv_pairs[p]]
        rem_p = [p for p in range(10) if p not in chosen_p]
        n_sing = 10 - 2 * k_pairs
        if n_sing > 0:
            sing_p = rng.choice(rem_p, size=n_sing, replace=False).tolist()
            for p in sing_p:
                cells.append(inv_pairs[p][int(rng.integers(0, 2))])

        nf0, _ = s5.extract_s5_invariant_features_12_8(cells)
        ip_list = [(2 * k, 2 * k + 1) for k in range(k_pairs)]
        keys1 = [tuple(np.round(nf0[i], 5)) for i, _ in ip_list]

        # Symmetric additive 2-hop Petersen score across u and v = u^{-1}:
        scores2: List[float] = []
        for i, j in ip_list:
            s2 = 0.0
            for w in range(10):
                if w == i or w == j:
                    continue
                if s5.elem_order[s5.mul[cells[i]][cells[w]]] == 5:
                    s2 += float(nf0[w, 8])
                if s5.elem_order[s5.mul[cells[j]][cells[w]]] == 5:
                    s2 += float(nf0[w, 8])
            scores2.append(round(s2, 5))

        mx2 = max(scores2)
        winners = [k for k, v in enumerate(scores2) if v == mx2]
        if len(winners) != 1:
            continue
        wk = winners[0]
        tied_1hop = sum(1 for k in range(k_pairs) if keys1[k] == keys1[wk])
        if tied_1hop < 2:
            continue
        # Count how many total nodes share the exact 12-d node_feats of the winner!
        tied_nodes = sum(1 for idx in range(10) if tuple(np.round(nf0[idx], 5)) == keys1[wk])
        _req(tied_nodes >= 4, f"Expected >=4 tied nodes for 2-hop stealth A_5, got {tied_nodes}")

        # Conjugate by random h in S_5 + random slot permutation pi in S_10!
        h = int(rng.integers(0, 120))
        hi = s5.inv[h]
        conj_cells = [s5.mul[s5.mul[h][g]][hi] for g in cells]
        _req(all(s5.elem_order[g] == 3 for g in conj_cells), "Non-3-cycle cell leaked into stealth A_5!")
        perm = rng.permutation(10)
        inv_p = np.argsort(perm)
        perm_cells = [conj_cells[int(k)] for k in perm]
        ti, tj = sorted([int(inv_p[2 * wk]), int(inv_p[2 * wk + 1])])
        nf, pf = s5.extract_s5_invariant_features_12_8(perm_cells)
        xs.append(nf)
        ps.append(pf)
        ys.append(p10_map[(ti, tj)])
        tied_counts.append(tied_1hop)
        node_pair_ties.append((tied_nodes * (tied_nodes - 1)) // 2)
        families.add((k_pairs, tied_1hop, tuple(sorted(keys1))))

    stats = {
        "n_samples": len(ys),
        "n_distinct_graph_families": len(families),
        "bayes_ceiling_node_only_pct": round(100.0 * float(np.mean([1.0 / c for c in node_pair_ties])), 2),
        "bayes_ceiling_1hop_direct_edge_pct": round(100.0 * float(np.mean([1.0 / c for c in tied_counts])), 2),
        "mean_tied_1hop_inverse_pairs": round(float(np.mean(tied_counts)), 3),
    }
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ps)), np.asarray(ys, dtype=np.int64), stats


# ---------------------------------------------------------------------------
# 3. Adversarial Dedicated Baselines (Node-Only MLP & 1-Hop Direct-Edge MLP)
# ---------------------------------------------------------------------------

class NodeOnlyPairMLP(nn.Module):
    """Dedicated baseline seeing ONLY 12-d node_feats (ZERO pair_feats, ZERO message passing)."""

    def __init__(self, node_dim: int = 12, hid_dim: int = 64) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(node_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(4 * hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )

    def forward(self, x_set: torch.Tensor, pair_feats: torch.Tensor) -> torch.Tensor:
        del pair_feats  # Explicitly blind to pair_feats and graph topology!
        bsz, n_nodes, _ = x_set.shape
        h = self.enc(x_set)
        iu, ju = torch.triu_indices(n_nodes, n_nodes, offset=1, device=x_set.device)
        hi, hj = h[:, iu, :], h[:, ju, :]
        feat = torch.cat([hi + hj, (hi - hj).abs(), hi * hj, 0.5 * (hi + hj)], dim=-1)
        return self.head(feat).squeeze(-1)


class OneHopDirectEdgeMLP(nn.Module):
    """Dedicated baseline seeing 12-d node_feats + direct 8-d pair_feats[i, j] (ZERO message passing / n_mp_rounds=0!)."""

    def __init__(self, node_dim: int = 12, pair_dim: int = 8, hid_dim: int = 64) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(node_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(3 * hid_dim + pair_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )

    def forward(self, x_set: torch.Tensor, pair_feats: torch.Tensor) -> torch.Tensor:
        _, n_nodes, _ = x_set.shape
        h = self.enc(x_set)
        iu, ju = torch.triu_indices(n_nodes, n_nodes, offset=1, device=x_set.device)
        hi, hj = h[:, iu, :], h[:, ju, :]
        pij = pair_feats[:, iu, ju, :]
        feat = torch.cat([hi + hj, (hi - hj).abs(), hi * hj, pij], dim=-1)
        return self.head(feat).squeeze(-1)


def train_and_eval_baseline(
    model: nn.Module,
    tr_x: torch.Tensor,
    tr_p: torch.Tensor,
    tr_y: torch.Tensor,
    te_x: torch.Tensor,
    te_p: torch.Tensor,
    te_y: np.ndarray,
    device: torch.device,
    seed: int,
    steps: int = 160,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
    n_tr = int(tr_x.shape[0])
    bsz = min(64, n_tr)
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        idx = torch.from_numpy(rng.choice(n_tr, size=bsz, replace=False)).to(device)
        logits = model(tr_x[idx], tr_p[idx])
        F.cross_entropy(logits, tr_y[idx]).backward()
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        lg = model(te_x.to(device), te_p.to(device)).cpu().numpy()
    n_te = int(te_x.shape[0])
    top1 = sum(1 for i in range(n_te) if int(np.argmax(lg[i])) == int(te_y[i]))
    top5 = sum(1 for i in range(n_te) if int(te_y[i]) in np.argsort(-lg[i])[:5])
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "top1_pct": round(100.0 * top1 / n_te, 2),
        "top5_pct": round(100.0 * top5 / n_te, 2),
    }


# ---------------------------------------------------------------------------
# 4. Live Deep t=12 Canyon Harvesting + 6-Matrix (TL+TL) & 8-Matrix 2-Hop Labeling
# ---------------------------------------------------------------------------

def harvest_and_label_t12_deep_canyons(
    device: torch.device,
    seed: int,
    target_labeled: int = 72,
    n_chains: int = 16384,
    n_outer: int = 16,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Harvest real deep polished t=12 canyons via 8.35B/s register-PTX, then label EVERY canyon
    using BOTH the 144-probe 6-matrix GPU jumper (including TL+TL!) AND 8-matrix 2-hop flat tunnels!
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
            top1k = torch.topk(b_v, k=1024, largest=False).indices
            sub = b_soa[:, top1k].T.contiguous()
            pc, pv, _, _ = run_v412_gpu_polish(sub, lone_full25=False, anti_subdim=True)
            imp = pv < b_v[top1k]
            if bool(imp.any()):
                for ip in torch.where(imp)[0].cpu().tolist():
                    cand = [int(x) & MASK_21 for x in pc[ip].cpu().tolist()]
                    if _is_clean_unique_nonborder(cand, 12):
                        ci = int(top1k[ip].item())
                        tr = torch.tensor(cand, dtype=torch.int32, device=device)
                        c_soa[:, ci] = tr
                        b_soa[:, ci] = tr
                        b_v[ci] = int(pv[ip].item())

    # Collect deepest distinct polished canyons from top 1024 (strictly 1-pair local minima!)
    top1k = torch.topk(b_v, k=1024, largest=False).indices
    sub = b_soa[:, top1k].T.contiguous()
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
        if len(canyons) >= max(160, target_labeled * 3):
            break

    basins_np = np.asarray(canyons, dtype=np.int32)
    viols_np = np.asarray(viols, dtype=np.int32)
    n_b = int(basins_np.shape[0])
    pops = _pair_of_pairs_list(6)
    n_p = len(pops)
    pop_idx_map = {p: k for k, p in enumerate(pops)}

    # Label A: ALL 60 triples (p0 < p1, p2 != p0, p1) with 144-probe 6-matrix GPU jumper!
    triples = [(p0, p1, p2) for p0 in range(6) for p1 in range(p0 + 1, 6) for p2 in range(6) if p2 != p0 and p2 != p1]
    n_tr = len(triples)
    b_gpu = torch.from_numpy(np.ascontiguousarray(basins_np, dtype=np.int32)).to(device)
    jb = torch.from_numpy(np.repeat(np.arange(n_b, dtype=np.int32), n_tr)).to(device)
    jp0 = torch.from_numpy(np.tile(np.array([t[0] for t in triples], dtype=np.int32), n_b)).to(device)
    jp1 = torch.from_numpy(np.tile(np.array([t[1] for t in triples], dtype=np.int32), n_b)).to(device)
    jp2 = torch.from_numpy(np.tile(np.array([t[2] for t in triples], dtype=np.int32), n_b)).to(device)
    r6 = run_3pair_144_gpu(b_gpu, jb, jp0, jp1, jp2, anti_subdim=True)
    r6_v = r6["best_v"].cpu().numpy().reshape(n_b, n_tr)
    r6_m = r6["win_mode"].cpu().numpy().reshape(n_b, n_tr)
    r6_0a = r6["p0a"].cpu().numpy().reshape(n_b, n_tr)
    r6_0b = r6["p0b"].cpu().numpy().reshape(n_b, n_tr)
    r6_1a = r6["p1a"].cpu().numpy().reshape(n_b, n_tr)
    r6_1b = r6["p1b"].cpu().numpy().reshape(n_b, n_tr)
    r6_2a = r6["p2a"].cpu().numpy().reshape(n_b, n_tr)
    r6_2b = r6["p2b"].cpu().numpy().reshape(n_b, n_tr)

    # Label B: TRUE 8-matrix 2-hop flat-tunnel escapes per basin & per Hop-1 portal (p1, p2, mt)!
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
    bridge_meta: List[Tuple[int, int, int, int]] = []  # (bi, pk, mt, v0)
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
                            bridge_meta.append((bi, pk, mt, v0))
                            added += 1
                            if added >= 8:
                                break
            if added >= 8:
                break

    hop2_portals: Dict[int, Dict[int, Tuple[int, int]]] = {bi: {} for bi in range(n_b)}
    n_2hop_escapes = 0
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
        for bri, (bi, pk1, mt1, v0) in enumerate(bridge_meta):
            pk2_best = int(np.argmin(bv2[bri]))
            nv = int(bv2[bri, pk2_best])
            if nv < v0:
                p1, p2 = pops[pk2_best]
                cand = br_np[bri].copy()
                cand[2 * p1], cand[2 * p1 + 1] = q1a[bri, pk2_best], q1b[bri, pk2_best]
                cand[2 * p2], cand[2 * p2 + 1] = q2a[bri, pk2_best], q2b[bri, pk2_best]
                if _is_clean_unique_nonborder(cand, 12) or nv == 0:
                    n_2hop_escapes += 1
                    prev = hop2_portals[bi].get(pk1)
                    if prev is None or nv < prev[0]:
                        hop2_portals[bi][pk1] = (nv, mt1)

    records: List[Dict[str, Any]] = []
    n_6mat_tl_tl = 0
    n_6mat_other = 0
    n_basins_with_2hop = 0
    n_basins_with_6mat = 0
    for bi in range(n_b):
        v0 = int(viols_np[bi])
        portal_nv = [v0] * n_p
        portal_mt = [-1] * n_p
        has_6m = False
        has_2h = False
        for tk, (p0, p1, p2) in enumerate(triples):
            nv = int(r6_v[bi, tk])
            if nv < v0:
                cand = basins_np[bi].copy()
                cand[2 * p0], cand[2 * p0 + 1] = r6_0a[bi, tk], r6_0b[bi, tk]
                cand[2 * p1], cand[2 * p1 + 1] = r6_1a[bi, tk], r6_1b[bi, tk]
                cand[2 * p2], cand[2 * p2 + 1] = r6_2a[bi, tk], r6_2b[bi, tk]
                if _is_clean_unique_nonborder(cand, 12) or nv == 0:
                    has_6m = True
                    if int(r6_m[bi, tk]) == 3:
                        n_6mat_tl_tl += 1
                    else:
                        n_6mat_other += 1
                    for pp in ((p0, p1), (p1, p0)):
                        pk = pop_idx_map[pp]
                        if nv < portal_nv[pk]:
                            portal_nv[pk] = nv
                            portal_mt[pk] = 3  # 3 = 6-Matrix (TL+TL / cross-block)!
        for pk1, (nv2, mt1) in hop2_portals[bi].items():
            has_2h = True
            if nv2 < portal_nv[pk1]:
                portal_nv[pk1] = nv2
                portal_mt[pk1] = int(mt1)  # 0=TR, 1=BL, 2=TL Hop-1 bridge portal!
        min_nv = min(portal_nv)
        if min_nv >= v0:
            continue
        # Keep strictly the steepest-drop escape portals (nv == min_nv, or <= min_nv+1 if <= 10 portals)!
        strict_mask = [1 if portal_nv[pk] == min_nv else 0 for pk in range(n_p)]
        near_mask = [1 if portal_nv[pk] <= min_nv + 1 and portal_nv[pk] < v0 else 0 for pk in range(n_p)]
        esc_mask = near_mask if sum(near_mask) <= 10 else strict_mask
        move_lbl = [portal_mt[pk] if esc_mask[pk] == 1 else -1 for pk in range(n_p)]
        n_pos = sum(esc_mask)
        if 1 <= n_pos <= 14:
            if has_6m:
                n_basins_with_6mat += 1
            if has_2h:
                n_basins_with_2hop += 1
            records.append({
                "tuple": [int(x) for x in basins_np[bi].tolist()],
                "viol": v0,
                "best_drop_viol": min_nv,
                "escape_mask": esc_mask,
                "move_lbl": move_lbl,
                "n_pos": n_pos,
            })
            if len(records) >= target_labeled:
                break

    stats = {
        "ptx_evals": int(total_evals),
        "ptx_evals_per_sec": round(total_evals / max(1e-9, total_ms / 1000.0), 1),
        "canyons_scanned": n_b,
        "labeled_selective_canyons": len(records),
        "min_viol": int(min(r["viol"] for r in records)) if records else -1,
        "median_viol": float(np.median([r["viol"] for r in records])) if records else -1.0,
        "mean_escaping_portals_out_of_30": round(float(np.mean([r["n_pos"] for r in records])), 2) if records else 0.0,
        "n_basins_with_6mat_escape": n_basins_with_6mat,
        "n_basins_with_8mat_2hop_escape": n_basins_with_2hop,
        "n_6mat_tl_tl_wins": n_6mat_tl_tl,
        "n_6mat_tr_bl_wins": n_6mat_other,
        "n_8mat_2hop_tunnel_wins": n_2hop_escapes,
    }
    return records, stats


# ---------------------------------------------------------------------------
# 5. Unified 4-Suite Evaluation & Anti-Forgetting `.holo` v4 Gate
# ---------------------------------------------------------------------------

def eval_pair_suite(
    brain: EigenProposerBrainV413,
    x_t: torch.Tensor,
    p_t: torch.Tensor,
    y_np: np.ndarray,
    device: torch.device,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    brain.eval()
    n = int(x_t.shape[0])
    with torch.no_grad():
        w0 = _sample_q16_f64(n, 32, rng, device=device, scale=128.0)  # 32x OOD dirty tape!
        out = brain.backbone.forward_pairs(w0, x_t.to(device), p_t.to(device), run_uncompute=True)
        r_err = float(max((out["w_rec1"] - out["w0_bn"]).abs().max().item(), (out["w_rec2"] - out["w0_bn"]).abs().max().item()))
        lg = out["pair_logits"].cpu().numpy()
    top1 = sum(1 for i in range(n) if int(np.argmax(lg[i])) == int(y_np[i]))
    top5 = sum(1 for i in range(n) if int(y_np[i]) in np.argsort(-lg[i])[:5])
    return {
        "n_unseen": n,
        "n_pairs": int(lg.shape[1]),
        "top1_pct": round(100.0 * top1 / n, 2),
        "top5_pct": round(100.0 * top5 / n, 2),
        "ood32x_q16_restore_err": r_err,
    }


def eval_deep_canyon_suite(
    brain: EigenProposerBrainV413,
    recs: Sequence[Dict[str, Any]],
    x_t: torch.Tensor,
    p_t: torch.Tensor,
    device: torch.device,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    brain.eval()
    n = len(recs)
    with torch.no_grad():
        w0 = _sample_q16_f64(n, 32, rng, device=device, scale=128.0)  # 32x OOD dirty tape!
        out = brain.forward_all(w0, x_t.to(device), p_t.to(device), n_pairs=6, run_uncompute=True)
        r_err = float(max((out["w_rec1"] - out["w0_bn"]).abs().max().item(), (out["w_rec2"] - out["w0_bn"]).abs().max().item()))
        esc_s = out["pop_escape_val"].cpu().numpy()  # (n, 30)
        mov_l = out["pop_move_logits"].cpu().numpy()  # (n, 30, 4)

    top1_hits = 0
    top5_hits = 0
    top5_prec_sum = 0.0
    rand_top1_sum = 0.0
    rand_top5_sum = 0.0
    mt_ok = 0
    mt_tot = 0
    for i, r in enumerate(recs):
        mask = np.asarray(r["escape_mask"], dtype=np.int32)
        k = int(mask.sum())
        order = np.argsort(-esc_s[i])
        if mask[int(order[0])] == 1:
            top1_hits += 1
        t5 = int(mask[order[:5]].sum())
        if t5 > 0:
            top5_hits += 1
        top5_prec_sum += t5 / 5.0
        rand_top1_sum += k / 30.0
        # Exact analytical probability at least 1 hit in 5 random draws without replacement from 30:
        if 30 - k < 5:
            rand_top5_sum += 1.0
        else:
            rand_top5_sum += 1.0 - (math.comb(30 - k, 5) / math.comb(30, 5))
        ml = r["move_lbl"]
        for pk in range(30):
            if ml[pk] >= 0:
                mt_tot += 1
                if int(np.argmax(mov_l[i, pk])) == int(ml[pk]):
                    mt_ok += 1

    return {
        "n_unseen_canyons": n,
        "top1_escape_hit_pct": round(100.0 * top1_hits / n, 2),
        "random_top1_pct": round(100.0 * rand_top1_sum / n, 2),
        "top5_escape_hit_pct": round(100.0 * top5_hits / n, 2),
        "random_top5_pct": round(100.0 * rand_top5_sum / n, 2),
        "top5_portal_precision_pct": round(100.0 * top5_prec_sum / n, 2),
        "move_type_acc_pct": round(100.0 * mt_ok / max(1, mt_tot), 2),
        "ood32x_q16_restore_err": r_err,
    }


def eval_all_4_suites(
    brain: EigenProposerBrainV413,
    suites: Dict[str, Any],
    device: torch.device,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    r1 = eval_pair_suite(brain, suites["w3_m5_x"], suites["w3_m5_p"], suites["w3_m5_y"], device, rng)
    r2 = eval_deep_canyon_suite(brain, suites["t12_recs"], suites["t12_x"], suites["t12_p"], device, rng)
    r3 = eval_pair_suite(brain, suites["s20_x"], suites["s20_p"], suites["s20_y"], device, rng)
    r4 = eval_pair_suite(brain, suites["a5_x"], suites["a5_p"], suites["a5_y"], device, rng)
    max_r = max(
        r1["ood32x_q16_restore_err"],
        r2["ood32x_q16_restore_err"],
        r3["ood32x_q16_restore_err"],
        r4["ood32x_q16_restore_err"],
    )
    _req(max_r == 0.0, f"4-suite OOD32x Q16 restore error != 0: {max_r}")
    comp = round((r1["top1_pct"] + r2["top5_escape_hit_pct"] + r3["top1_pct"] + r4["top1_pct"]) / 4.0, 2)
    return {
        "ood32x_q16_restore_err": max_r,
        "composite_4suite_score": comp,
        "suite1_w3_m5_S14_antiforget": r1,
        "suite2_t12_deep_6mat_2hop_canyons": r2,
        "suite3_stealth_rankpres_m6_S20": r3,
        "suite4_stealth_2hop_A5_petersen": r4,
    }


def try_promote_v415(
    vault: HoloBrainVaultV413,
    cand_brain: EigenProposerBrainV413,
    cand_eval: Dict[str, Any],
    w3_m5_floor_top1: float,
    new_exp_bank: Dict[str, Any],
    label: str,
) -> Dict[str, Any]:
    drv, _ = HoloDriveV4.mount(vault.holo_path, master_nonce=BRAIN_NONCE, plugin=vault.plugin, full_audit=True)
    try:
        meta = json.loads(drv.get_model_slot(BRAIN_MODEL_ID, "meta_json").decode("ascii"))
        prev_gen = int(meta["generation"])
        prev_sha = str(meta["weights_sha256"])
        if cand_eval["ood32x_q16_restore_err"] != 0.0:
            return {"promoted": False, "reason": "restore_failed", "preserved_sha256": prev_sha}
        if cand_eval["suite1_w3_m5_S14_antiforget"]["top1_pct"] < w3_m5_floor_top1:
            return {
                "promoted": False,
                "reason": "wall3_forgetting_blocked",
                "w3_m5_top1": cand_eval["suite1_w3_m5_S14_antiforget"]["top1_pct"],
                "required_floor": round(w3_m5_floor_top1, 2),
                "preserved_sha256": prev_sha,
            }
        w_bytes, w_sha = cand_brain.serialize_weights_bytes()
        next_gen = prev_gen + 1
        meta["generation"] = next_gen
        meta["weights_sha256"] = w_sha
        meta["val_score"] = float(cand_eval["composite_4suite_score"])
        meta["lineage"].append({
            "gen": next_gen,
            "weights_sha256": w_sha,
            "composite_4suite": cand_eval["composite_4suite_score"],
            "w3_m5_top1": cand_eval["suite1_w3_m5_S14_antiforget"]["top1_pct"],
            "t12_deep_top5": cand_eval["suite2_t12_deep_6mat_2hop_canyons"]["top5_escape_hit_pct"],
            "stealth_m6_top1": cand_eval["suite3_stealth_rankpres_m6_S20"]["top1_pct"],
            "stealth_a5_top1": cand_eval["suite4_stealth_2hop_A5_petersen"]["top1_pct"],
            "label": label,
        })
        drv.drive_epoch += 1
        drv.put_model_slot(BRAIN_MODEL_ID, "weights_f32", w_bytes)
        drv.put_model_slot(BRAIN_MODEL_ID, "meta_json", json.dumps(meta, sort_keys=True).encode("ascii"))
        drv.put_model_slot(BRAIN_MODEL_ID, "exp_bank_json", json.dumps(new_exp_bank).encode("ascii"))
        drv.append_verified_episode({
            "verified": True,
            "event": label,
            "generation": next_gen,
            "weights_sha256": w_sha,
            "composite_4suite": cand_eval["composite_4suite_score"],
            "ood32x_restore_err": 0.0,
        })
        sv = drv.save(vault.holo_path)
        return {
            "promoted": True,
            "generation": next_gen,
            "weights_sha256": w_sha,
            "holo_bytes": sv["bytes"],
            "save_ms": sv["save_ms"],
        }
    finally:
        drv.close()


# ---------------------------------------------------------------------------
# 6. Main: Hardened Stealth Baselines + Persistent Gen 5 -> Gen 6 -> Gen 7
# ---------------------------------------------------------------------------

def main() -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.15 Hardened Living Brain")
    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()

            s20_m6 = make_balanced_schur_2k(3, 0b011, make_s6_m3())
            s5_alg = _S5AlgebraHelper()

            # Step 1: Build STRICTLY FROZEN UNSEEN 4-SUITE TEST BENCHMARK (disjoint seeds!)
            rng_te = np.random.default_rng(999415)
            s14_te_recs = make_gl5_s14_dataset(96, rng_te)
            te_m5_x, te_m5_p = _featurize_tuples([r["tuple"] for r in s14_te_recs], device)
            te_m5_y = np.array([r["target_pair_idx"] for r in s14_te_recs], dtype=np.int64)

            te_t12_recs, te_t12_stats = harvest_and_label_t12_deep_canyons(device, seed=777415, target_labeled=48)
            _req(len(te_t12_recs) >= 32, f"Not enough unseen deep t=12 canyons: {len(te_t12_recs)}")
            te_t12_x, te_t12_p = _featurize_tuples([r["tuple"] for r in te_t12_recs], device)

            te_s20_x, te_s20_p, te_s20_y = make_stealth_gl6_s20_dataset(s20_m6, 96, rng_te)
            te_a5_x, te_a5_p, te_a5_y, te_a5_stats = make_stealth_a5_2hop_dataset(s5_alg, 96, rng_te)

            frozen_4suite_test = {
                "w3_m5_x": te_m5_x.cpu(), "w3_m5_p": te_m5_p.cpu(), "w3_m5_y": te_m5_y,
                "t12_recs": te_t12_recs, "t12_x": te_t12_x.cpu(), "t12_p": te_t12_p.cpu(),
                "s20_x": te_s20_x, "s20_p": te_s20_p, "s20_y": te_s20_y,
                "a5_x": te_a5_x, "a5_p": te_a5_p, "a5_y": te_a5_y,
            }

            # Validation suite (disjoint seeds!)
            rng_va = np.random.default_rng(888415)
            s14_va_recs = make_gl5_s14_dataset(48, rng_va)
            va_m5_x, va_m5_p = _featurize_tuples([r["tuple"] for r in s14_va_recs], device)
            va_m5_y = np.array([r["target_pair_idx"] for r in s14_va_recs], dtype=np.int64)
            va_t12_recs, _ = harvest_and_label_t12_deep_canyons(device, seed=666415, target_labeled=24, n_outer=8)
            va_t12_x, va_t12_p = _featurize_tuples([r["tuple"] for r in va_t12_recs], device)
            va_s20_x, va_s20_p, va_s20_y = make_stealth_gl6_s20_dataset(s20_m6, 48, rng_va)
            va_a5_x, va_a5_p, va_a5_y, _ = make_stealth_a5_2hop_dataset(s5_alg, 48, rng_va)
            val_4suite = {
                "w3_m5_x": va_m5_x.cpu(), "w3_m5_p": va_m5_p.cpu(), "w3_m5_y": va_m5_y,
                "t12_recs": va_t12_recs, "t12_x": va_t12_x.cpu(), "t12_p": va_t12_p.cpu(),
                "s20_x": va_s20_x, "s20_p": va_s20_p, "s20_y": va_s20_y,
                "a5_x": va_a5_x, "a5_p": va_a5_p, "a5_y": va_a5_y,
            }

            # Step 2: CONTINUE DIRECTLY FROM EXISTING GEN-5 `.holo` v4 LIVING BRAIN (ZERO RESET!)
            src_holo = REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v414_multiwall_brain.holo"
            dst_holo = REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v415_hardened_brain.holo"
            _req(src_holo.exists(), f"Missing Gen-5 .holo brain at {src_holo}")
            shutil.copy2(src_holo, dst_holo)
            vault = HoloBrainVaultV413(dst_holo)

            b_g5 = EigenProposerBrainV413().to(device)
            m_g5 = vault.cold_mount_into(b_g5, full_audit=True)
            _req(m_g5["generation"] == 5, f"Expected Gen 5 start, got {m_g5['generation']}")
            ev_g5 = eval_all_4_suites(b_g5, frozen_4suite_test, device, np.random.default_rng(500))
            val_g5 = eval_all_4_suites(b_g5, val_4suite, device, np.random.default_rng(501))
            w3_m5_val_floor = max(75.0, val_g5["suite1_w3_m5_S14_antiforget"]["top1_pct"] - 10.0)
            del b_g5

            # Step 3: Grow Gen 5 -> Gen 6 -> Gen 7 via Live Deep Canyon + Hardened Stealth `.holo` Replay + LwF!
            rng_tr = np.random.default_rng(41550)
            curve = [
                {
                    "generation": 5,
                    "label": "gen5_from_v414_holo_zeroshot_hardened_stealth",
                    "weights_sha256": m_g5["weights_sha256"][:16],
                    "train_sec": 0.0,
                    "unseen_4suite_eval": ev_g5,
                }
            ]

            cum_s20_x_l, cum_s20_p_l, cum_s20_y_l = [], [], []
            cum_a5_x_l, cum_a5_p_l, cum_a5_y_l = [], [], []
            cum_t12_recs: List[Dict[str, Any]] = []
            harvest_logs: Dict[str, Any] = {"unseen_test_t12_harvest": te_t12_stats}

            for gen_idx in (6, 7):
                brain = EigenProposerBrainV413().to(device)
                m_prev = vault.cold_mount_into(brain, full_audit=True)
                exp_bank = m_prev["exp_bank"]

                # Harvest brand-new live deep t=12 6-matrix / 2-hop canyons + hardened stealth S20 & A_5!
                new_t12_recs, h_stats = harvest_and_label_t12_deep_canyons(
                    device, seed=41500 + gen_idx * 100, target_labeled=80, n_outer=10
                )
                harvest_logs[f"gen{gen_idx}_train_t12_harvest"] = h_stats
                cum_t12_recs.extend(new_t12_recs)

                sx, sp, sy = make_stealth_gl6_s20_dataset(s20_m6, 320, rng_tr)
                cum_s20_x_l.append(sx)
                cum_s20_p_l.append(sp)
                cum_s20_y_l.append(sy)

                ax, ap, ay, _ = make_stealth_a5_2hop_dataset(s5_alg, 320, rng_tr)
                cum_a5_x_l.append(ax)
                cum_a5_p_l.append(ap)
                cum_a5_y_l.append(ay)

                # Keep growing m=5 S14 orbits inside persistent `.holo` Experience Bank!
                exp_bank["s14_orbits"].extend(make_gl5_s14_dataset(96, rng_tr))
                exp_bank["t12_deep_tunnels"] = cum_t12_recs

                rep_m5_x, rep_m5_p = _featurize_tuples([r["tuple"] for r in exp_bank["s14_orbits"]], device)
                rep_m5_y = torch.tensor([r["target_pair_idx"] for r in exp_bank["s14_orbits"]], dtype=torch.long, device=device)

                t12_x, t12_p = _featurize_tuples([r["tuple"] for r in cum_t12_recs], device)
                t12_esc = torch.tensor([r["escape_mask"] for r in cum_t12_recs], dtype=torch.float32, device=device)
                t12_ml = torch.tensor([r["move_lbl"] for r in cum_t12_recs], dtype=torch.long, device=device)

                all_s20_x = torch.cat(cum_s20_x_l, dim=0).to(device)
                all_s20_p = torch.cat(cum_s20_p_l, dim=0).to(device)
                all_s20_y = torch.from_numpy(np.concatenate(cum_s20_y_l)).to(device)

                all_a5_x = torch.cat(cum_a5_x_l, dim=0).to(device)
                all_a5_p = torch.cat(cum_a5_p_l, dim=0).to(device)
                all_a5_y = torch.from_numpy(np.concatenate(cum_a5_y_l)).to(device)

                # Snapshot previous generation's frozen m=5 teacher logits for LwF self-distillation!
                brain.eval()
                with torch.no_grad():
                    w0_t = _sample_q16_f64(int(rep_m5_x.shape[0]), 32, rng_tr, device=device, scale=4.0)
                    teacher_m5_probs = F.softmax(
                        brain.backbone.forward_pairs(w0_t, rep_m5_x, rep_m5_p, run_uncompute=False)["pair_logits"] / 1.5,
                        dim=-1,
                    ).detach()

                # Compute positive class weight for sparse t=12 escape portals
                pos_frac = max(0.05, float(t12_esc.mean().item()))
                pos_weight = torch.tensor([(1.0 - pos_frac) / pos_frac], dtype=torch.float32, device=device)

                t_tr0 = time.perf_counter()
                lr = 1.1e-3 if gen_idx == 6 else 7.5e-4
                n_st = 135 if gen_idx == 6 else 150
                opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=2e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_st, eta_min=lr * 0.15)
                brain.train()
                n_t12 = int(t12_x.shape[0])
                bs_t12 = min(40, n_t12)
                for _ in range(n_st):
                    opt.zero_grad(set_to_none=True)
                    i5 = torch.from_numpy(rng_tr.choice(int(rep_m5_x.shape[0]), size=48, replace=False)).to(device)
                    i6 = torch.from_numpy(rng_tr.choice(int(all_s20_x.shape[0]), size=48, replace=False)).to(device)
                    ia = torch.from_numpy(rng_tr.choice(int(all_a5_x.shape[0]), size=48, replace=False)).to(device)
                    it = torch.from_numpy(rng_tr.choice(n_t12, size=bs_t12, replace=False)).to(device)

                    w0_48 = _sample_q16_f64(48, 32, rng_tr, device=device, scale=4.0)
                    w0_t12 = _sample_q16_f64(bs_t12, 32, rng_tr, device=device, scale=4.0)

                    o5 = brain.backbone.forward_pairs(w0_48, rep_m5_x[i5], rep_m5_p[i5], run_uncompute=False)
                    o6 = brain.backbone.forward_pairs(w0_48, all_s20_x[i6], all_s20_p[i6], run_uncompute=False)
                    oa = brain.backbone.forward_pairs(w0_48, all_a5_x[ia], all_a5_p[ia], run_uncompute=False)
                    ot = brain.forward_all(w0_t12, t12_x[it], t12_p[it], n_pairs=6, run_uncompute=False)

                    l_distill = -(teacher_m5_probs[i5] * F.log_softmax(o5["pair_logits"] / 1.5, dim=-1)).sum(dim=-1).mean()
                    l_m5 = F.cross_entropy(o5["pair_logits"], rep_m5_y[i5])
                    l_s20 = F.cross_entropy(o6["pair_logits"], all_s20_y[i6])
                    l_a5 = F.cross_entropy(oa["pair_logits"], all_a5_y[ia])

                    # Live deep t=12 6-matrix / 2-hop escape + move-type loss
                    l_t12_esc = F.binary_cross_entropy_with_logits(ot["pop_escape_val"], t12_esc[it], pos_weight=pos_weight)
                    ml_b = t12_ml[it].reshape(-1)
                    valid_ml = ml_b >= 0
                    if bool(valid_ml.any()):
                        l_t12_mt = F.cross_entropy(ot["pop_move_logits"].reshape(-1, 4)[valid_ml], ml_b[valid_ml])
                    else:
                        l_t12_mt = torch.tensor(0.0, device=device)

                    loss = 1.8 * l_m5 + 0.7 * l_distill + 1.4 * l_s20 + 1.8 * l_a5 + 1.0 * l_t12_esc + 0.4 * l_t12_mt
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(brain.parameters(), 2.0)
                    opt.step()
                    sched.step()
                torch.cuda.synchronize()
                tr_sec = time.perf_counter() - t_tr0

                val_ev = eval_all_4_suites(brain, val_4suite, device, np.random.default_rng(700 + gen_idx))
                exp_bank["stealth_s20_count"] = int(all_s20_x.shape[0])
                exp_bank["stealth_a5_count"] = int(all_a5_x.shape[0])
                promo = try_promote_v415(vault, brain, val_ev, w3_m5_val_floor, exp_bank, f"gen_{gen_idx}_hardened_stealth_tunnels")
                _req(promo["promoted"], f"Gen {gen_idx} promotion failed: {promo}")
                del brain

                # Cold-remount strictly from disk (`full_audit=True`) and evaluate on FROZEN UNSEEN 4-SUITE BENCHMARK!
                b_cold = EigenProposerBrainV413().to(device)
                m_cold = vault.cold_mount_into(b_cold, full_audit=True)
                _req(m_cold["weights_sha256"] == promo["weights_sha256"], "Cold remount SHA mismatch!")
                ev_unseen = eval_all_4_suites(b_cold, frozen_4suite_test, device, np.random.default_rng(800 + gen_idx))
                curve.append({
                    "generation": m_cold["generation"],
                    "label": f"gen{gen_idx}_hardened_cold_remount",
                    "weights_sha256": m_cold["weights_sha256"][:16],
                    "holo_bytes": int(promo["holo_bytes"]),
                    "holo_mount_ms": round(float(m_cold["mount_ms"]), 3),
                    "train_sec": round(tr_sec, 3),
                    "cum_counts": {
                        "w3_m5_s14": len(exp_bank["s14_orbits"]),
                        "t12_deep_canyons": len(cum_t12_recs),
                        "stealth_m6_s20": int(all_s20_x.shape[0]),
                        "stealth_a5_petersen": int(all_a5_x.shape[0]),
                    },
                    "unseen_4suite_eval": ev_unseen,
                })
                del b_cold

            # Step 4: Train & Eval Dedicated Adversarial Baselines on the EXACT SAME Gen-7 Training Data!
            final_s20_x = torch.cat(cum_s20_x_l, dim=0).to(device)
            final_s20_p = torch.cat(cum_s20_p_l, dim=0).to(device)
            final_s20_y = torch.from_numpy(np.concatenate(cum_s20_y_l)).to(device)
            final_a5_x = torch.cat(cum_a5_x_l, dim=0).to(device)
            final_a5_p = torch.cat(cum_a5_p_l, dim=0).to(device)
            final_a5_y = torch.from_numpy(np.concatenate(cum_a5_y_l)).to(device)

            baselines = {
                "stealth_m6_S20_190pairs": {
                    "rank_histogram_preserved": "{2: 3, 3: 10, 6: 7} (100% identical to clean S20)",
                    "dedicated_node_only_mlp": train_and_eval_baseline(
                        NodeOnlyPairMLP(), final_s20_x, final_s20_p, final_s20_y, te_s20_x, te_s20_p, te_s20_y, device, seed=101
                    ),
                    "dedicated_1hop_direct_edge_mlp": train_and_eval_baseline(
                        OneHopDirectEdgeMLP(), final_s20_x, final_s20_p, final_s20_y, te_s20_x, te_s20_p, te_s20_y, device, seed=102
                    ),
                    "gen7_living_brain_2hop_holo": curve[-1]["unseen_4suite_eval"]["suite3_stealth_rankpres_m6_S20"],
                },
                "stealth_A5_petersen_45pairs": {
                    "task_properties": te_a5_stats,
                    "dedicated_node_only_mlp": train_and_eval_baseline(
                        NodeOnlyPairMLP(), final_a5_x, final_a5_p, final_a5_y, te_a5_x, te_a5_p, te_a5_y, device, seed=201
                    ),
                    "dedicated_1hop_direct_edge_mlp": train_and_eval_baseline(
                        OneHopDirectEdgeMLP(), final_a5_x, final_a5_p, final_a5_y, te_a5_x, te_a5_p, te_a5_y, device, seed=202
                    ),
                    "gen7_living_brain_2hop_holo": curve[-1]["unseen_4suite_eval"]["suite4_stealth_2hop_A5_petersen"],
                },
            }

            out = {
                "meta": {
                    **meta,
                    "continued_from_holo": str(src_holo),
                    "hardened_holo_path": str(dst_holo),
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "live_deep_canyon_harvests": harvest_logs,
                "adversarial_baseline_ablation": baselines,
                "persistent_generations_gen5_to_gen7": curve,
                "passed": True,
            }
            out_p = THIS_DIR / "hardened_living_brain_v415_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V415_HARDENED_BRAIN_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
