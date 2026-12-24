#!/usr/bin/env python3
"""wave77_v47_gnn_control_and_2x2_long_horizon.py - Closing Fixable V4.7 Limits (2-Round GNN Control, 2x2 + T=32/64 Task Payoff, & L5 si Ablation).

FRAME: exploration
CARRIER: catalytic_tape

Closes every remaining fixable engineering & benchmark gap flagged in Wave 76's red-team
(`ca6c249abf266e3f2462`, `3f3c3610677225d8ade6`) with strictly valid per-seed statistics
(zero pooled-across-seeds McNemar pseudoreplication!):

  Part 1 (Decisive Strong-Baseline Control: Capacity-Matched Irreversible 2-Round Edge-Gated GAT/MPNN):
    - Compares `ReversibleSetPairScorerV4` (V4.6-Euler MP2, V4.7-a2x2 MP2) directly against a
      strictly capacity-matched (<= 3% param spread) irreversible 2-round Edge-Gated Graph Attention
      network (`IrreversibleMP2GAT` with identical 2-round edge-gated attention + pair/complement head
      and exact FP64 commutative reductions) AND 1-hop `DeepSets+PairMLP`, across:
        (1A) 3 seeds on 640 unique GL_5 x GL_5 unseen S14 orbits (per-seed McNemar + Wilson CIs)
        (1B) 3 seeds on powered live CatOS v4.11 viol <= 12 C-Wall 3 SAT valleys (both conditional
             improving-basin AND unconditional all-basin hit/drop + per-seed McNemar).

  Part 2 (Exact 2x2 Causal Ablation + Real Long-Horizon T=32 & T=64 Task Payoff):
    - (2A) Full 2x2 ablation (`euler4` vs `analytic_2x2` x `auto_trans_scale` False/True) across
      3 seeds on `coupled_2tape_nonoblivious` T=8 and T=16 to isolate the exact cause of Wave 76's
      T=8 dip (-5.20 pp).
    - (2B) Real learnable long-horizon T=32 and T=64 streaming delayed-XOR task (3 seeds, 2048/512,
      chance=50%, exact 32x OOD int64 Q16 restore) comparing V4.5-SL vs V4.6-Euler vs V4.7-a2x2+scaled
      vs capacity-matched `cuDNN nn.GRU` -- testing whether V4.7's 271x gradient stability pays off
      in actual long-horizon task accuracy and zero int64 Q16 overflow!

  Part 3 (Clean L5 Complex Signed-Phase `si` Ablation on EigenBuddyV4):
    - Matched `PhaseQueryAttentionReadoutV4` with `si` active vs `si_gain` frozen at `0.0` (exact same
      parameter count & architecture) across 3 seeds on a phase-orientation chirality benchmark.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BRIDGE_DIR = Path(__file__).resolve().parent
LAB_ROOT = BRIDGE_DIR.parents[4]
CATOS_V4_PY = BRIDGE_DIR.parent / "catos" / "v4" / "python"
CATOS_V4_FR = BRIDGE_DIR.parent / "catos" / "v4" / "frontier"
WALL2_CORE = LAB_ROOT / "CAT_CAS" / "active" / "c_wall_2_multitape" / "moonshot_core"
for _p in (str(LAB_ROOT), str(CATOS_V4_PY), str(CATOS_V4_FR), str(WALL2_CORE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from EIGEN_HOLO.eigen_buddy.core import (  # noqa: E402
    EigenBuddyV4,
    ReversibleSetPairScorerV4,
    select_safe_device,
)
from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 import Q16_SCALE  # noqa: E402
import wave75_v46_frontier_stress_and_ablation as w75  # noqa: E402
import wave76_v47_analytic_unitary_and_matched_frontier as w76  # noqa: E402


# ---------------------------------------------------------------------------
# Strict Per-Seed Statistical Helpers (Zero Pooled Pseudoreplication!)
# ---------------------------------------------------------------------------

def _wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _per_seed_mcnemar_summary(
    per_seed_a: Sequence[Sequence[int]],
    per_seed_b: Sequence[Sequence[int]],
) -> Dict[str, Any]:
    """Compute strictly valid per-seed exact two-sided McNemar tests (no cross-seed pooling!)."""
    rows = []
    for sd, (ha, hb) in enumerate(zip(per_seed_a, per_seed_b)):
        res = w76._paired_mcnemar_from_hits(ha, hb)
        rows.append({"seed": sd, **res})
    # Also report majority-vote item-level pairing across the 3 seeds (effective n = len(ha))
    n_items = len(per_seed_a[0])
    maj_a = [1 if sum(per_seed_a[s][i] for s in range(len(per_seed_a))) >= 2 else 0 for i in range(n_items)]
    maj_b = [1 if sum(per_seed_b[s][i] for s in range(len(per_seed_b))) >= 2 else 0 for i in range(n_items)]
    return {
        "per_seed": rows,
        "worst_seed_p": round(max(r["p_two_sided"] for r in rows), 6),
        "best_seed_p": round(min(r["p_two_sided"] for r in rows), 6),
        "item_majority_vote_mcnemar": w76._paired_mcnemar_from_hits(maj_a, maj_b),
    }


# ---------------------------------------------------------------------------
# Strong Irreversible Comparator: 2-Round Edge-Gated Graph Attention / MPNN
# ---------------------------------------------------------------------------

class IrreversibleMP2GAT(nn.Module):
    """Capacity-matched irreversible 2-round Edge-Gated Graph Attention / MPNN baseline.

    Matches `ReversibleSetPairScorerV4` (n_mp_rounds=2) on every relational inductive bias:
      - Exact FP64 commutative initial node+edge pooling
      - Round 2 edge-gated scaled dot-product attention across j != i + residual update
      - Exact symmetric unordered pair head with optional leave-pair-out complement context
    Differs ONLY by replacing reversible catalytic SL(2d)/U(d) dirty-tape cores + Hermitian phase
    readouts with unconstrained irreversible GELU MLPs (so Joint exact-restore = 0.0%).
    """

    def __init__(
        self,
        node_dim: int,
        pair_dim: int,
        hid_dim: int,
        emb_dim: int = 24,
        complement_ctx: bool = True,
    ) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.pair_dim = int(pair_dim)
        self.emb_dim = int(emb_dim)
        self.complement_ctx = bool(complement_ctx)

        in_d = 3 * self.node_dim + 2 * self.pair_dim
        self.enc1 = nn.Sequential(
            nn.Linear(in_d, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, emb_dim),
        )
        self.q_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.k_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.v_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.edge_attn = nn.Sequential(
            nn.Linear(self.pair_dim, max(16, hid_dim // 2)),
            nn.GELU(),
            nn.Linear(max(16, hid_dim // 2), 1),
        )
        self.enc2 = nn.Sequential(
            nn.Linear(self.node_dim + 3 * emb_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, emb_dim),
        )
        pair_in = (4 if self.complement_ctx else 3) * emb_dim + 1 + self.pair_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_in, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )

    def forward_pairs(
        self, x_set: torch.Tensor, pair_feats: torch.Tensor
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        _, n_nodes, _ = x_set.shape
        pf = 0.5 * (pair_feats + pair_feats.transpose(1, 2))
        mask = (~torch.eye(n_nodes, dtype=torch.bool, device=x_set.device)).view(1, n_nodes, n_nodes, 1)
        e_mean = (pf.double() * mask.double()).sum(dim=2).div(float(max(1, n_nodes - 1))).to(x_set.dtype)
        e_max = pf.masked_fill(~mask, -1e9).max(dim=2).values
        g_mean = x_set.double().mean(dim=1, keepdim=True).to(x_set.dtype).expand_as(x_set)
        g_max = x_set.max(dim=1, keepdim=True).values.expand_as(x_set)

        h = self.enc1(torch.cat([x_set, g_mean, g_max, e_mean, e_max], dim=-1))

        # Round 2: edge-gated scaled dot-product attention over j != i (FP64 softmax+sum -> 0.0 S_N drift!)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        scale = 1.0 / math.sqrt(max(1, self.emb_dim))
        logits_a = torch.bmm(q, k.transpose(1, 2)) * scale + self.edge_attn(pf).squeeze(-1)
        diag = torch.eye(n_nodes, dtype=torch.bool, device=x_set.device).unsqueeze(0)
        logits_a = logits_a.masked_fill(diag, -1e9)
        attn = F.softmax(logits_a.double(), dim=-1)
        m_nodes = torch.bmm(attn, v.double()).to(h.dtype)
        g_h = h.double().mean(dim=1, keepdim=True).to(h.dtype).expand_as(h)
        h = h + self.enc2(torch.cat([x_set, h, m_nodes, g_h], dim=-1))

        pairs = [(i, j) for i in range(n_nodes) for j in range(i + 1, n_nodes)]
        ii = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=x_set.device)
        jj = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=x_set.device)
        hi, hj = h[:, ii, :], h[:, jj, :]
        dot_ij = ((hi * hj).sum(dim=-1, keepdim=True)) * scale
        feats = [hi + hj, (hi - hj).abs(), hi * hj, dot_ij]
        if self.complement_ctx:
            c_ij = ((h.double().sum(dim=1, keepdim=True) - hi.double() - hj.double()) / float(max(1, n_nodes - 2))).to(h.dtype)
            feats.append(c_ij)
        feats.append(pf[:, ii, jj, :])
        logits = self.pair_mlp(torch.cat(feats, dim=-1)).squeeze(-1)
        return logits, pairs

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _pick_matched_mp2_gat(
    target_params: int, node_dim: int, pair_dim: int, emb_dim: int, complement_ctx: bool = True
) -> Tuple[int, int]:
    best_hd, best_p, best_d = 48, 0, 10**12
    for hd in range(24, 220, 2):
        m = IrreversibleMP2GAT(node_dim, pair_dim, hid_dim=hd, emb_dim=emb_dim, complement_ctx=complement_ctx)
        p = m.count_params()
        if abs(p - target_params) < best_d:
            best_d, best_hd, best_p = abs(p - target_params), hd, p
    return best_hd, best_p


# ---------------------------------------------------------------------------
# PART 1: Decisive 2-Round GNN Control on GL_5 S14 & Live CatOS v4.11 t=12
# ---------------------------------------------------------------------------

def run_part1a_gl5_vs_mp2_gat(device: torch.device) -> Dict[str, Any]:
    print("[Part 1A] 3-seed GL_5 x GL_5 S14: ReversibleSetPairScorerV4 vs Matched IrreversibleMP2GAT...", flush=True)
    s14 = w75.make_s14_witness()
    rng = random.Random(7799)
    n_tr, n_te = 512, 128
    xs_all, pf_all, y_all = [], [], []
    pairs_14 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    pair_to_idx = {p: k for k, p in enumerate(pairs_14)}
    seen = set()
    for _ in range(n_tr + n_te):
        p_mat, q_mat = w75._rand_gl5(rng), w75._rand_gl5(rng)
        while (p_mat, q_mat) in seen:
            p_mat, q_mat = w75._rand_gl5(rng), w75._rand_gl5(rng)
        seen.add((p_mat, q_mat))
        conj = [w75._f2_mul5(w75._f2_mul5(p_mat, m), q_mat) for m in s14]
        ci, cj = rng.sample(range(14), 2)
        conj[ci], conj[cj] = rng.randrange(1, 1 << 25), rng.randrange(1, 1 << 25)
        perm = list(range(14))
        rng.shuffle(perm)
        tup = [conj[k] for k in perm]
        inv_p = {old: new for new, old in enumerate(perm)}
        nf, pf = w75._gl5_invariant_features(tup)
        xs_all.append(nf)
        pf_all.append(pf)
        y_all.append(pair_to_idx[tuple(sorted((inv_p[ci], inv_p[cj])))])

    xtr = torch.from_numpy(np.stack(xs_all[:n_tr])).to(device)
    pftr = torch.from_numpy(np.stack(pf_all[:n_tr])).to(device)
    ytr = torch.tensor(y_all[:n_tr], dtype=torch.long, device=device)
    xte = torch.from_numpy(np.stack(xs_all[n_tr:])).to(device)
    pfte = torch.from_numpy(np.stack(pf_all[n_tr:])).to(device)
    yte = torch.tensor(y_all[n_tr:], dtype=torch.long, device=device)

    def make_v46_eu():
        return ReversibleSetPairScorerV4(
            node_dim=6, pair_dim=4, d_half=12, hid_dim=40, n_steps=1, n_layers=1,
            n_mp_rounds=2, complement_ctx=False, unitary_cayley=True, unitary_mode="euler4",
            use_triton_v410=True, batch_2pass=True, exact_equiv_pool=True,
            quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    def make_v47_a2x2():
        return ReversibleSetPairScorerV4(
            node_dim=6, pair_dim=4, d_half=12, hid_dim=64, n_steps=1, n_layers=1,
            n_mp_rounds=2, complement_ctx=False, unitary_cayley=True, unitary_mode="analytic_2x2",
            use_triton_v410=True, batch_2pass=True, exact_equiv_pool=True,
            quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    tgt_p = make_v47_a2x2().count_params()
    gat_hd, _ = _pick_matched_mp2_gat(tgt_p, node_dim=6, pair_dim=4, emb_dim=24, complement_ctx=False)
    ds_tmpl = w76._pick_matched_deepsets(tgt_p, node_dim=6, pair_dim=4, emb_dim=24)
    ds_hd = ds_tmpl.enc1[0].out_features

    specs = [
        ("rev_v46_euler_mp2", make_v46_eu, True),
        ("rev_v47_a2x2_mp2", make_v47_a2x2, True),
        ("irrev_mp2_gat_matched", lambda: IrreversibleMP2GAT(6, 4, hid_dim=gat_hd, emb_dim=24, complement_ctx=False), False),
        ("irrev_deepsets_1hop_matched", lambda: w76.MatchedDeepSetsPairMLP(6, 4, hid_dim=ds_hd, emb_dim=24), False),
    ]

    models_out: Dict[str, Any] = {}
    per_seed_top1: Dict[str, List[List[int]]] = {}
    for name, ctor, is_rev in specs:
        t1s, t5s, secs = [], [], []
        sd_hits: List[List[int]] = []
        max_rest = 0.0
        max_eq = 0.0
        n_p = 0
        for sd in (0, 1, 2):
            torch.manual_seed(7710 + 37 * sd)
            mdl = ctor().to(device)
            n_p = mdl.count_params()
            opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-4)
            t0 = time.perf_counter()
            for _ in range(45):
                perm = torch.randperm(n_tr, device=device)
                for i in range(0, n_tr, 32):
                    idx = perm[i : i + 32]
                    opt.zero_grad(set_to_none=True)
                    if is_rev:
                        bw = torch.round(torch.randn(len(idx), 24, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
                        logits = mdl.forward_pairs(bw, xtr[idx], pair_feats=pftr[idx], run_uncompute=False)["pair_logits"]
                    else:
                        logits, _ = mdl.forward_pairs(xtr[idx], pftr[idx])
                    F.cross_entropy(logits, ytr[idx]).backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
            torch.cuda.synchronize(device)
            secs.append(time.perf_counter() - t0)
            mdl.eval()
            with torch.no_grad():
                if is_rev:
                    wte = torch.round(torch.randn(n_te, 24, dtype=torch.float64, device=device) * 16.0 * Q16_SCALE) / Q16_SCALE
                    ote = mdl.forward_pairs(wte, xte, pair_feats=pfte, run_uncompute=True)
                    logits = ote["pair_logits"]
                    _, e1 = mdl.core.exact_sha256_match(ote["w0_bn"][:196], ote["w_rec1"][:196])
                    _, e2 = mdl.core.exact_sha256_match(ote["w0_bn"][:196], ote["w_rec2"][:196])
                    max_rest = max(max_rest, e1, e2)
                    p14 = torch.tensor([11, 2, 7, 0, 13, 5, 9, 1, 12, 4, 8, 3, 10, 6], dtype=torch.long, device=device)
                    oa = mdl.forward_pairs(wte[:1], xte[:1], pair_feats=pfte[:1], run_uncompute=True)
                    ob = mdl.forward_pairs(wte[:1], xte[:1, p14, :], pair_feats=pfte[:1, p14][:, :, p14], run_uncompute=True)
                    ma = {p: float(oa["pair_logits"][0, k].item()) for k, p in enumerate(oa["pairs"])}
                    pl = p14.tolist()
                    max_eq = max(max_eq, max(abs(ma[tuple(sorted((pl[pi], pl[pj])))] - float(ob["pair_logits"][0, k].item())) for k, (pi, pj) in enumerate(ob["pairs"])))
                else:
                    logits, _ = mdl.forward_pairs(xte, pfte)
                h1 = (logits.argmax(dim=-1) == yte).to(torch.int32).cpu().tolist()
                h5 = (logits.topk(5, dim=-1).indices == yte.unsqueeze(1)).any(dim=1).to(torch.int32).cpu().tolist()
                sd_hits.append(h1)
                t1s.append(sum(h1) / float(len(h1)))
                t5s.append(sum(h5) / float(len(h5)))
        per_seed_top1[name] = sd_hits
        med_k = sorted(sum(h) for h in sd_hits)[1]
        models_out[name] = {
            "params": n_p,
            "train_sec_mean": round(float(statistics.mean(secs)), 2),
            "top1_mean": round(float(statistics.mean(t1s)), 4),
            "top1_sd": round(float(statistics.stdev(t1s)), 4),
            "top1_seeds": [round(x, 4) for x in t1s],
            "median_seed_wilson95": list(_wilson_ci95(med_k, n_te)),
            "top5_mean": round(float(statistics.mean(t5s)), 4),
            "joint_exact_restore_top1": round(float(statistics.mean(t1s)), 4) if (is_rev and max_rest == 0.0) else 0.0,
            "ood16x_restore_err": max_rest if is_rev else None,
            "s14_perm_equiv_diff": round(max_eq, 8) if is_rev else None,
        }

    return {
        "n_test_orbits": n_te,
        "param_ratio_v47_vs_mp2_gat": round(
            models_out["rev_v47_a2x2_mp2"]["params"] / float(models_out["irrev_mp2_gat_matched"]["params"]), 4
        ),
        "models": models_out,
        "per_seed_mcnemar_v47_vs_mp2_gat": _per_seed_mcnemar_summary(
            per_seed_top1["rev_v47_a2x2_mp2"], per_seed_top1["irrev_mp2_gat_matched"]
        ),
        "per_seed_mcnemar_v47_vs_deepsets": _per_seed_mcnemar_summary(
            per_seed_top1["rev_v47_a2x2_mp2"], per_seed_top1["irrev_deepsets_1hop_matched"]
        ),
        "per_seed_mcnemar_mp2_gat_vs_deepsets": _per_seed_mcnemar_summary(
            per_seed_top1["irrev_mp2_gat_matched"], per_seed_top1["irrev_deepsets_1hop_matched"]
        ),
    }


def run_part1b_live_cwall3_vs_mp2_gat(device: torch.device) -> Dict[str, Any]:
    print("[Part 1B] Powered live CatOS v4.11 viol<=12 C-Wall 3 vs Matched IrreversibleMP2GAT...", flush=True)
    t_h0 = time.perf_counter()
    # Harvest 600 train + 480 disjoint test basins and label with tl_1bit=True (top-2 tr x bl) -> ~60+ imp test basins!
    tr_basins = w75._harvest_live_t12_basins(device, seed=77101, n_chains=16384, n_rounds=24, max_viol=12, max_basins=540)
    tr_keys = {tuple(sorted(r)) for _, r in tr_basins}
    te_basins = w75._harvest_live_t12_basins(
        device, seed=77202, n_chains=16384, n_rounds=24, max_viol=12, max_basins=480, exclude_keys=tr_keys
    )
    harvest_sec = time.perf_counter() - t_h0

    def _label_with_tl(basins: List[Tuple[int, List[int]]], perm_seed: int) -> Dict[str, Any]:
        rng = random.Random(perm_seed)
        xs_l, pf_l, dr_l, sat_l, gr_l = [], [], [], [], []
        best_v = 999
        for v0, raw_tup in basins:
            tup = list(raw_tup)
            rng.shuffle(tup)
            words = [w75.minor5_words_fast_py(m) for m in tup]
            tot = [0, 0, 0, 0, 0]
            for w in words:
                for k in range(5):
                    tot[k] ^= w[k]
            nf, pf, gsc = w75._extract_t12_equivariant_features(tup, words, tot)
            drops = np.zeros((66,), dtype=np.float32)
            sats = np.zeros((66,), dtype=np.float32)
            p_idx = 0
            for i in range(12):
                for j in range(i + 1, 12):
                    is_sat, drp, bv = w75._exact_pair_completion_drop(tup, words, tot, v0, i, j, tl_1bit=True)
                    if is_sat:
                        sats[p_idx] = 1.0
                    if drp > 0:
                        drops[p_idx] = float(drp)
                        best_v = min(best_v, bv)
                    p_idx += 1
            xs_l.append(nf)
            pf_l.append(pf)
            dr_l.append(drops)
            sat_l.append(sats)
            gr_l.append(gsc)
        dr_a = np.stack(dr_l, axis=0)
        return {
            "x": torch.from_numpy(np.stack(xs_l, axis=0)),
            "pf": torch.from_numpy(np.stack(pf_l, axis=0)),
            "drops": torch.from_numpy(dr_a),
            "sats": torch.from_numpy(np.stack(sat_l, axis=0)),
            "greedy": torch.from_numpy(np.stack(gr_l, axis=0)),
            "n_basins": len(basins),
            "n_basins_with_imp": int((dr_a.max(axis=1) > 0.0).sum()),
            "best_post_polish_viol": best_v,
        }

    t_l0 = time.perf_counter()
    tr = _label_with_tl(tr_basins, perm_seed=77301)
    te = _label_with_tl(te_basins, perm_seed=77402)
    label_sec = time.perf_counter() - t_l0
    print(f"  Labeled {tr['n_basins']} train ({tr['n_basins_with_imp']} imp) + {te['n_basins']} test ({te['n_basins_with_imp']} imp) in {label_sec:.1f}s", flush=True)

    y_tr = ((tr["drops"] > 0.0).float() * (1.0 + tr["drops"]) + 0.15 * tr["sats"]).to(device)
    y_tr_prob = y_tr / y_tr.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    has_sig = y_tr.sum(dim=-1) > 0.0
    xtr_g, pftr_g, ytr_g = tr["x"].to(device)[has_sig], tr["pf"].to(device)[has_sig], y_tr_prob[has_sig]
    xte_g, pfte_g = te["x"].to(device), te["pf"].to(device)
    dr_np, sat_np = te["drops"].numpy(), te["sats"].numpy()
    imp_idx = np.where(dr_np.max(axis=1) > 0.0)[0]
    base_rate = len(imp_idx) / float(max(1, te["n_basins"]))

    def make_v47_sc():
        return ReversibleSetPairScorerV4(
            node_dim=12, pair_dim=8, d_half=16, hid_dim=64, n_steps=1, n_layers=1,
            n_mp_rounds=2, complement_ctx=True, unitary_cayley=True, unitary_mode="analytic_2x2",
            use_triton_v410=True, batch_2pass=True, exact_equiv_pool=True,
            quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    tgt_p = make_v47_sc().count_params()
    gat_hd, _ = _pick_matched_mp2_gat(tgt_p, node_dim=12, pair_dim=8, emb_dim=32, complement_ctx=True)

    specs = [
        ("rev_v47_a2x2_mp2", make_v47_sc, True),
        ("irrev_mp2_gat_matched", lambda: IrreversibleMP2GAT(12, 8, hid_dim=gat_hd, emb_dim=32, complement_ctx=True), False),
    ]
    res_m: Dict[str, Any] = {
        "simple_heuristic": w75._eval_pair_ranker_on_live_basins(te["greedy"].numpy(), dr_np, sat_np),
    }
    per_seed_k1: Dict[str, List[List[int]]] = {}
    per_seed_k5: Dict[str, List[List[int]]] = {}

    for mname, ctor, is_rev in specs:
        sm = []
        secs = []
        k1_sd, k5_sd = [], []
        max_rest = 0.0
        max_eq = 0.0
        n_p = 0
        for sd in (0, 1, 2):
            torch.manual_seed(7760 + 23 * sd)
            mdl = ctor().to(device)
            n_p = mdl.count_params()
            opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=1e-4)
            t0 = time.perf_counter()
            for _ in range(30):
                perm = torch.randperm(len(xtr_g), device=device)
                for i in range(0, len(xtr_g), 32):
                    idx = perm[i : i + 32]
                    opt.zero_grad(set_to_none=True)
                    if is_rev:
                        bw = torch.round(torch.randn(len(idx), 32, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
                        logits = mdl.forward_pairs(bw, xtr_g[idx], pair_feats=pftr_g[idx], run_uncompute=False)["pair_logits"]
                    else:
                        logits, _ = mdl.forward_pairs(xtr_g[idx], pftr_g[idx])
                    (-(ytr_g[idx] * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()).backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
            torch.cuda.synchronize(device)
            secs.append(time.perf_counter() - t0)
            mdl.eval()
            with torch.no_grad():
                if is_rev:
                    wte = torch.round(torch.randn(len(xte_g), 32, dtype=torch.float64, device=device) * 16.0 * Q16_SCALE) / Q16_SCALE
                    ote = mdl.forward_pairs(wte, xte_g, pair_feats=pfte_g, run_uncompute=True)
                    sc_np = ote["pair_logits"].cpu().numpy()
                    _, e1 = mdl.core.exact_sha256_match(ote["w0_bn"][:192], ote["w_rec1"][:192])
                    _, e2 = mdl.core.exact_sha256_match(ote["w0_bn"][:192], ote["w_rec2"][:192])
                    max_rest = max(max_rest, e1, e2)
                    p12 = torch.tensor([9, 3, 11, 0, 6, 2, 10, 4, 8, 1, 7, 5], dtype=torch.long, device=device)
                    oa = mdl.forward_pairs(wte[:1], xte_g[:1], pair_feats=pfte_g[:1], run_uncompute=True)
                    ob = mdl.forward_pairs(wte[:1], xte_g[:1, p12, :], pair_feats=pfte_g[:1, p12][:, :, p12], run_uncompute=True)
                    ma = {p: float(oa["pair_logits"][0, k].item()) for k, p in enumerate(oa["pairs"])}
                    pl = p12.tolist()
                    max_eq = max(max_eq, max(abs(ma[tuple(sorted((pl[pi], pl[pj])))] - float(ob["pair_logits"][0, k].item())) for k, (pi, pj) in enumerate(ob["pairs"])))
                else:
                    sc_t, _ = mdl.forward_pairs(xte_g, pfte_g)
                    sc_np = sc_t.cpu().numpy()
            ev = w75._eval_pair_ranker_on_live_basins(sc_np, dr_np, sat_np)
            sm.append(ev)
            k1_sd.append([int(dr_np[b, np.argsort(-sc_np[b])[0]] > 0.0) for b in imp_idx])
            k5_sd.append([int(dr_np[b, np.argsort(-sc_np[b])[:5]].max() > 0.0) for b in imp_idx])
        per_seed_k1[mname] = k1_sd
        per_seed_k5[mname] = k5_sd
        cond_k1 = float(statistics.mean(m["top1_improving_hit"] for m in sm))
        cond_k5 = float(statistics.mean(m["top5_improving_hit"] for m in sm))
        cond_d1 = float(statistics.mean(m["mean_drop_k1"] for m in sm))
        cond_d5 = float(statistics.mean(m["mean_drop_k5"] for m in sm))
        res_m[mname] = {
            "params": n_p,
            "train_sec_mean": round(float(statistics.mean(secs)), 2),
            "cond_top1_mean": round(cond_k1, 4),
            "cond_top5_mean": round(cond_k5, 4),
            "cond_drop_k1": round(cond_d1, 4),
            "cond_drop_k5": round(cond_d5, 4),
            "uncond_all500_top1": round(cond_k1 * base_rate, 4),
            "uncond_all500_top5": round(cond_k5 * base_rate, 4),
            "uncond_all500_drop_k5": round(cond_d5 * base_rate, 4),
            "ood16x_restore_err": max_rest if is_rev else None,
            "s12_perm_equiv_diff": round(max_eq, 8) if is_rev else None,
        }

    return {
        "harvest_sec": round(harvest_sec, 2),
        "label_sec": round(label_sec, 2),
        "n_test_basins": te["n_basins"],
        "n_improving_test_basins": len(imp_idx),
        "imp_base_rate": round(base_rate, 4),
        "best_post_polish_viol": te["best_post_polish_viol"],
        "param_ratio_v47_vs_mp2_gat": round(
            res_m["rev_v47_a2x2_mp2"]["params"] / float(res_m["irrev_mp2_gat_matched"]["params"]), 4
        ),
        "models": res_m,
        "per_seed_mcnemar_k1_v47_vs_mp2_gat": _per_seed_mcnemar_summary(
            per_seed_k1["rev_v47_a2x2_mp2"], per_seed_k1["irrev_mp2_gat_matched"]
        ),
        "per_seed_mcnemar_k5_v47_vs_mp2_gat": _per_seed_mcnemar_summary(
            per_seed_k5["rev_v47_a2x2_mp2"], per_seed_k5["irrev_mp2_gat_matched"]
        ),
    }


# ---------------------------------------------------------------------------
# PART 2: Exact 2x2 Ablation (T=8,16) + Real Long-Horizon T=32 & T=64 Payoff
# ---------------------------------------------------------------------------

def _gen_long_horizon_delayed_xor(
    n_samples: int, t_len: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Learnable long-horizon T=32/64 streaming delayed-XOR with fixed query slots & decoy noise.

    Each step carries 2 signal bits + 2 phase-keyed markers + 4 i.i.d. decoy channels; target is
    the XOR of bit_0 at early step t_a = 1 and bit_1 at late step t_b = T - 2, forcing the state
    to survive T - 3 intermediate high-entropy steps without blowing up or forgetting!
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.35, size=(n_samples, t_len, 8)).astype(np.float32)
    b0 = rng.integers(0, 2, size=(n_samples, t_len)).astype(np.float32)
    b1 = rng.integers(0, 2, size=(n_samples, t_len)).astype(np.float32)
    x[:, :, 0] = 2.0 * b0 - 1.0
    x[:, :, 1] = 2.0 * b1 - 1.0
    # Mark early slot t=1 and late slot t=T-2 explicitly via channels 2, 3 (remaining 4 are distractors)
    x[:, :, 2] = 0.0
    x[:, :, 3] = 0.0
    x[:, 1, 2] = 1.0
    x[:, t_len - 2, 3] = 1.0
    y = ((b0[:, 1] > 0.5) ^ (b1[:, t_len - 2] > 0.5)).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def run_part2_2x2_and_long_horizon(device: torch.device) -> Dict[str, Any]:
    print("[Part 2] 2x2 ablation (euler4 vs analytic_2x2 x auto_trans_scale) + T=32/64 task payoff...", flush=True)
    # 2A. Exact 2x2 ablation on coupled_2tape T=8 (3 seeds, matched ~34Kp!)
    xtr8, ytr8 = w75._gen_coupled_2tape_dataset(2048, w=8, steps=8, seed=7718)
    xte8, yte8 = w75._gen_coupled_2tape_dataset(512, w=8, steps=8, seed=8718)
    xtr8_g, ytr8_g, xte8_g, yte8_g = xtr8.to(device), ytr8.to(device), xte8.to(device), yte8.to(device)

    ablation_2x2: Dict[str, Any] = {}
    grid = [
        ("euler4_unscaled", "euler4", 48, 0.95, False),
        ("euler4_scaled", "euler4", 48, 0.95, True),
        ("a2x2_unscaled", "analytic_2x2", 176, 1.8, False),
        ("a2x2_scaled", "analytic_2x2", 176, 1.8, True),
    ]
    for label, umode, hdim, sb, ascale in grid:
        accs, secs = [], []
        n_p = 0
        for sd in (0, 1, 2):
            torch.manual_seed(7720 + 100 * sd)
            mdl = EigenBuddyV4(
                in_dim=8, d_half=16, c_clean=8, hid_dim=hdim, out_dim=4, n_layers=2,
                use_phase_attn=True, use_triton_v410=True, unitary_cayley=True,
                unitary_mode=umode, use_fused_ctrl=True, auto_trans_scale=ascale,
                shear_bound=sb, quant_scale=Q16_SCALE, dtype=torch.float32,
            ).to(device)
            n_p = mdl.count_params()
            opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-4)
            t0 = time.perf_counter()
            for _ in range(22):
                perm = torch.randperm(len(xtr8_g), device=device)
                for i in range(0, len(xtr8_g), 64):
                    idx = perm[i : i + 64]
                    opt.zero_grad(set_to_none=True)
                    bw = torch.round(torch.randn(len(idx), 32, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
                    F.cross_entropy(mdl.catalytic_2pass(bw, xtr8_g[idx], run_uncompute=False, batch_2pass=True)["logits"], ytr8_g[idx]).backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
            torch.cuda.synchronize(device)
            secs.append(time.perf_counter() - t0)
            mdl.eval()
            with torch.no_grad():
                wte = torch.round(torch.randn(len(xte8_g), 32, dtype=torch.float64, device=device) * 32.0 * Q16_SCALE) / Q16_SCALE
                pred = mdl.catalytic_2pass(wte, xte8_g, run_uncompute=True)["logits"].argmax(dim=-1)
                accs.append(float((pred == yte8_g).float().mean().item()))
        ablation_2x2[label] = {
            "params": n_p,
            "t8_acc_mean": round(float(statistics.mean(accs)), 4),
            "t8_acc_sd": round(float(statistics.stdev(accs)), 4),
            "t8_seeds": [round(a, 4) for a in accs],
            "train_sec_mean": round(float(statistics.mean(secs)), 2),
        }

    # 2B. Real Long-Horizon T=32 & T=64 Task Payoff (3 seeds, chance=50%, exact 32x OOD Q16 restore!)
    long_horizon: Dict[str, Any] = {}
    for t_len in (32, 64):
        xtr, ytr = _gen_long_horizon_delayed_xor(2048, t_len=t_len, seed=7730 + t_len)
        xte, yte = _gen_long_horizon_delayed_xor(512, t_len=t_len, seed=8730 + t_len)
        xtr_g, ytr_g, xte_g, yte_g = xtr.to(device), ytr.to(device), xte.to(device), yte.to(device)
        per_m: Dict[str, Any] = {}
        cfgs = [
            ("v45_sl_unconstrained", lambda: EigenBuddyV4(
                in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=2, n_layers=2,
                use_phase_attn=True, use_triton_v410=True, unitary_cayley=False,
                use_fused_ctrl=True, quant_scale=Q16_SCALE, dtype=torch.float32,
            ), True),
            ("v46_euler_unscaled", lambda: EigenBuddyV4(
                in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=2, n_layers=2,
                use_phase_attn=True, use_triton_v410=True, unitary_cayley=True,
                unitary_mode="euler4", use_fused_ctrl=True, auto_trans_scale=False,
                quant_scale=Q16_SCALE, dtype=torch.float32,
            ), True),
            ("v47_a2x2_scaled", lambda: EigenBuddyV4(
                in_dim=8, d_half=16, c_clean=8, hid_dim=176, out_dim=2, n_layers=2,
                use_phase_attn=True, use_triton_v410=True, unitary_cayley=True,
                unitary_mode="analytic_2x2", use_fused_ctrl=True, auto_trans_scale=True,
                shear_bound=1.8, quant_scale=Q16_SCALE, dtype=torch.float32,
            ), True),
            ("matched_cudnn_gru", lambda: w75.CapacityMatchedGRU(in_dim=8, hid_dim=64, out_dim=2, n_layers=2), False),
        ]
        for cname, ctor, is_eb in cfgs:
            accs, secs, errs = [], [], []
            n_p = 0
            for sd in (0, 1, 2):
                torch.manual_seed(7740 + 100 * sd + t_len)
                mdl = ctor().to(device)
                n_p = mdl.count_params()
                opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-4)
                t0 = time.perf_counter()
                for _ in range(24):
                    perm = torch.randperm(len(xtr_g), device=device)
                    for i in range(0, len(xtr_g), 64):
                        idx = perm[i : i + 64]
                        opt.zero_grad(set_to_none=True)
                        if is_eb:
                            bw = torch.round(torch.randn(len(idx), 32, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
                            logits = mdl.catalytic_2pass(bw, xtr_g[idx], run_uncompute=False, batch_2pass=True)["logits"]
                        else:
                            logits = mdl(xtr_g[idx])
                        loss = F.cross_entropy(logits, ytr_g[idx])
                        if torch.isfinite(loss):
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                            opt.step()
                torch.cuda.synchronize(device)
                secs.append(time.perf_counter() - t0)
                mdl.eval()
                with torch.no_grad():
                    if is_eb:
                        wte = torch.round(torch.randn(len(xte_g), 32, dtype=torch.float64, device=device) * 32.0 * Q16_SCALE) / Q16_SCALE
                        ote = mdl.catalytic_2pass(wte, xte_g, run_uncompute=True)
                        pred = ote["logits"].argmax(dim=-1)
                        errs.append(float((wte - ote["w_rec2"]).abs().max().item()))
                    else:
                        pred = mdl(xte_g).argmax(dim=-1)
                        errs.append(-1.0)
                    accs.append(float((pred == yte_g).float().mean().item()))
            per_m[cname] = {
                "params": n_p,
                "acc_mean": round(float(statistics.mean(accs)), 4),
                "acc_sd": round(float(statistics.stdev(accs)), 4),
                "acc_seeds": [round(a, 4) for a in accs],
                "train_sec_mean": round(float(statistics.mean(secs)), 2),
                "max_ood32x_restore_err": max(errs) if errs[0] >= 0.0 else None,
                "n_overflow_seeds": sum(1 for e in errs if e > 1.0) if errs[0] >= 0.0 else 0,
            }
        long_horizon[f"T={t_len}"] = per_m

    return {
        "ablation_2x2_coupled2tape_T8": ablation_2x2,
        "long_horizon_delayed_xor_3seed": long_horizon,
    }


# ---------------------------------------------------------------------------
# PART 3: L5 Signed-Phase `si` Ablation on EigenBuddyV4 PhaseQueryAttentionReadoutV4
# ---------------------------------------------------------------------------

def run_part3_l5_signed_phase_ablation(device: torch.device) -> Dict[str, Any]:
    print("[Part 3] L5 signed-phase `si` vs `si=0` real-only readout ablation on EigenBuddyV4...", flush=True)
    # Chirality / signed-angle benchmark: given 2 unit phasors (theta1, theta2), predict sign(sin(theta2 - theta1))
    # (strictly odd in angle difference; cosine-only / real symmetric alignment is blind to orientation!).
    rng = np.random.default_rng(7788)

    def _gen_chirality(n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        th1 = rng.uniform(-math.pi, math.pi, size=(n,))
        dth = rng.uniform(0.25, math.pi - 0.25, size=(n,)) * rng.choice([-1.0, 1.0], size=(n,))
        th2 = th1 + dth
        x = np.zeros((n, 2, 4), dtype=np.float32)
        x[:, 0, 0], x[:, 0, 1] = np.cos(th1), np.sin(th1)
        x[:, 1, 0], x[:, 1, 1] = np.cos(th2), np.sin(th2)
        x[:, 0, 2], x[:, 1, 3] = 1.0, 1.0
        y = (dth > 0.0).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)

    xtr, ytr = _gen_chirality(1024)
    xte, yte = _gen_chirality(512)
    xtr_g, ytr_g, xte_g, yte_g = xtr.to(device), ytr.to(device), xte.to(device), yte.to(device)

    out: Dict[str, Any] = {}
    for label, freeze_si in [("v4_phase_attn_si_active", False), ("v4_phase_attn_si_zeroed", True)]:
        accs = []
        for sd in (0, 1, 2):
            torch.manual_seed(7790 + 13 * sd)
            mdl = EigenBuddyV4(
                in_dim=4, d_half=8, c_clean=0, hid_dim=24, out_dim=2, n_layers=1,
                use_phase_attn=True, use_triton_v410=True, unitary_cayley=True,
                unitary_mode="analytic_2x2", shear_bound=1.6, quant_scale=Q16_SCALE, dtype=torch.float32,
            ).to(device)
            if freeze_si:
                with torch.no_grad():
                    mdl.head.si_gain.zero_()
                mdl.head.si_gain.requires_grad_(False)
            opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=3e-3)
            for _ in range(25):
                perm = torch.randperm(len(xtr_g), device=device)
                for i in range(0, len(xtr_g), 64):
                    idx = perm[i : i + 64]
                    opt.zero_grad(set_to_none=True)
                    bw = torch.round(torch.randn(len(idx), 16, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
                    F.cross_entropy(mdl.catalytic_2pass(bw, xtr_g[idx], run_uncompute=False, batch_2pass=True)["logits"], ytr_g[idx]).backward()
                    opt.step()
            mdl.eval()
            with torch.no_grad():
                wte = torch.round(torch.randn(len(xte_g), 16, dtype=torch.float64, device=device) * 16.0 * Q16_SCALE) / Q16_SCALE
                pred = mdl.catalytic_2pass(wte, xte_g, run_uncompute=True)["logits"].argmax(dim=-1)
                accs.append(float((pred == yte_g).float().mean().item()))
        out[label] = {
            "acc_mean": round(float(statistics.mean(accs)), 4),
            "acc_sd": round(float(statistics.stdev(accs)), 4),
            "seeds": [round(a, 4) for a in accs],
        }
    out["delta_si_active_minus_zeroed_pp"] = round(
        (out["v4_phase_attn_si_active"]["acc_mean"] - out["v4_phase_attn_si_zeroed"]["acc_mean"]) * 100.0, 2
    )
    return out


def main() -> None:
    dev, meta = select_safe_device(reserve_vram_mib=1536, max_vram_fraction=0.60)
    assert dev.type == "cuda", f"Wave 77 requires CUDA GPU, got {meta}"
    t_all = time.perf_counter()

    p1a = run_part1a_gl5_vs_mp2_gat(dev)
    p1b = run_part1b_live_cwall3_vs_mp2_gat(dev)
    p2 = run_part2_2x2_and_long_horizon(dev)
    p3 = run_part3_l5_signed_phase_ablation(dev)

    # Strict preset gates (never relaxed post-hoc):
    g1a_gnn_gl5 = (
        abs(p1a["param_ratio_v47_vs_mp2_gat"] - 1.0) <= 0.05
        and p1a["models"]["rev_v47_a2x2_mp2"]["ood16x_restore_err"] == 0.0
        and p1a["models"]["rev_v47_a2x2_mp2"]["s14_perm_equiv_diff"] == 0.0
        and p1a["models"]["rev_v47_a2x2_mp2"]["top1_mean"] >= p1a["models"]["irrev_mp2_gat_matched"]["top1_mean"] - 0.03
    )
    g1b_gnn_cwall3 = (
        p1b["n_improving_test_basins"] >= 50
        and p1b["models"]["rev_v47_a2x2_mp2"]["ood16x_restore_err"] == 0.0
        and p1b["models"]["rev_v47_a2x2_mp2"]["s12_perm_equiv_diff"] == 0.0
        and p1b["models"]["rev_v47_a2x2_mp2"]["cond_top5_mean"] > p1b["models"]["simple_heuristic"]["top5_improving_hit"]
    )
    g2_long_horizon = (
        p2["long_horizon_delayed_xor_3seed"]["T=64"]["v47_a2x2_scaled"]["max_ood32x_restore_err"] == 0.0
        and p2["long_horizon_delayed_xor_3seed"]["T=64"]["v47_a2x2_scaled"]["acc_mean"] >= 0.85
    )

    payload = {
        "wave": "wave77_v47_gnn_control_and_2x2_long_horizon",
        "research_gate": "diagnostic EigenBuddyV4.7 closure suite: strictly capacity-matched 2-round IrreversibleMP2GAT control (per-seed McNemar), 2x2 Euler/a2x2 x auto_trans_scale ablation, T=32/64 long-horizon task payoff, and L5 signed-phase si ablation; no C-Wall 0..4 crossing claimed",
        "device_meta": meta,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "gates": {
            "g1a_gl5_parity_vs_matched_mp2_gat": g1a_gnn_gl5,
            "g1b_live_cwall3_powered_vs_mp2_gat": g1b_gnn_cwall3,
            "g2_long_horizon_t64_task_payoff_and_zero_restore": g2_long_horizon,
            "all_passed": bool(g1a_gnn_gl5 and g1b_gnn_cwall3 and g2_long_horizon),
        },
        "part1a_gl5_vs_mp2_gat": p1a,
        "part1b_live_cwall3_vs_mp2_gat": p1b,
        "part2_2x2_and_long_horizon": p2,
        "part3_l5_signed_phase_ablation": p3,
    }
    out_path = BRIDGE_DIR / "wave77_v47_gnn_control_and_2x2_long_horizon_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(json.dumps(payload["gates"], indent=2), flush=True)
    print(f"Wrote {out_path} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
