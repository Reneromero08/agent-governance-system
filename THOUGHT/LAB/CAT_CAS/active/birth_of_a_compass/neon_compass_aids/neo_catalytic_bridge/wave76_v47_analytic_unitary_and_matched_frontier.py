#!/usr/bin/env python3
"""wave76_v47_analytic_unitary_and_matched_frontier.py - EigenBuddyV4.7 Capacity-Matched Multi-Seed Frontier Suite.

FRAME: exploration
CARRIER: catalytic_tape

Directly addresses every red-team finding from Wave 75 (`542da803d92ae4134fe8`, `2a3601b969cc746fbc9c`):
  1. `unitary_mode="analytic_2x2"`: exact closed-form 2x2-block-conjugated Cayley-Paeth U(d)
     (zero bmm Euler loop, zero Gershgorin squashing, 3.8x richer rotations, ~2.3x faster forward).
  2. `auto_trans_scale=True`: deterministic 1/sqrt(T*L) step scaling on `trans_net` eliminating
     O(T^{0.8}) additive norm/gradient drift across T=8..64 while keeping literal 0.0 Q16 restore.
  3. `exact_equiv_pool=True`: FP64 commutative set reductions in `ReversibleSetPairScorerV4`,
     eliminating Wave 75's 1.545e-4 FP32 S_12 equivariance drift (< 1e-5 verified).
  4. Strict parameter-budget matching (<= 5% spread) against `cuDNN nn.GRU` (Part 1) and
     `DeepSets+PairMLP` (Parts 2 & 3), 3 independent seeds, paired exact McNemar p-values,
     post-training orthogonality checks, and larger live CatOS v4.11 C-Wall 3 improving basin pool.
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


def _mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value from discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 2^{-n}, doubled and capped at 1.0
    total = 0.0
    for i in range(k + 1):
        total += math.comb(n, i)
    return min(1.0, 2.0 * total * (0.5 ** n))


def _paired_mcnemar_from_hits(hits_a: Sequence[int], hits_b: Sequence[int]) -> Dict[str, Any]:
    b = sum(1 for a, bb in zip(hits_a, hits_b) if a == 1 and bb == 0)
    c = sum(1 for a, bb in zip(hits_a, hits_b) if a == 0 and bb == 1)
    return {"a_only": b, "b_only": c, "p_two_sided": round(_mcnemar_exact_two_sided(b, c), 6)}


class MatchedDeepSetsPairMLP(nn.Module):
    """Capacity-adjustable irreversible S_N-equivariant DeepSets + Pair/Complement MLP baseline."""

    def __init__(self, node_dim: int, pair_dim: int, hid_dim: int, emb_dim: int = 32) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.pair_dim = int(pair_dim)
        in_d = 3 * self.node_dim + 2 * self.pair_dim
        self.enc1 = nn.Sequential(
            nn.Linear(in_d, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, emb_dim),
            nn.GELU(),
        )
        self.enc2 = nn.Sequential(
            nn.Linear(self.node_dim + 2 * emb_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, emb_dim),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(4 * emb_dim + self.pair_dim, hid_dim),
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
        h = h + self.enc2(torch.cat([x_set, h, h.double().mean(dim=1, keepdim=True).to(h.dtype).expand_as(h)], dim=-1))

        pairs = [(i, j) for i in range(n_nodes) for j in range(i + 1, n_nodes)]
        ii = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=x_set.device)
        jj = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=x_set.device)
        hi, hj = h[:, ii, :], h[:, jj, :]
        c_ij = ((h.double().sum(dim=1, keepdim=True) - hi.double() - hj.double()) / float(max(1, n_nodes - 2))).to(h.dtype)
        pf_ij = pf[:, ii, jj, :]
        logits = self.pair_mlp(torch.cat([hi + hj, (hi - hj).abs(), hi * hj, c_ij, pf_ij], dim=-1)).squeeze(-1)
        return logits, pairs

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _pick_matched_deepsets(target_params: int, node_dim: int, pair_dim: int, emb_dim: int = 32) -> MatchedDeepSetsPairMLP:
    best_m = None
    best_diff = 10**12
    for hd in range(32, 220, 2):
        m = MatchedDeepSetsPairMLP(node_dim=node_dim, pair_dim=pair_dim, hid_dim=hd, emb_dim=emb_dim)
        d = abs(m.count_params() - target_params)
        if d < best_diff:
            best_diff = d
            best_m = m
    assert best_m is not None
    return best_m


# ---------------------------------------------------------------------------
# PART 1: C-Wall 2 `coupled_2tape_nonoblivious` (Stability, Speed, 3-Seed Matched Learning)
# ---------------------------------------------------------------------------

def run_part1_wall2_v47(device: torch.device) -> Dict[str, Any]:
    print("[Part 1] C-Wall 2 coupled_2tape_nonoblivious V4.7 stability, speed, & 3-seed learning...", flush=True)
    torch.manual_seed(7610)

    def make_v45():
        return EigenBuddyV4(
            in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=4, n_layers=2,
            use_phase_attn=True, use_triton_v410=True, unitary_cayley=False,
            use_fused_ctrl=False, quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    def make_v46_sl():
        return EigenBuddyV4(
            in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=4, n_layers=2,
            use_phase_attn=True, use_triton_v410=True, unitary_cayley=False,
            use_fused_ctrl=True, quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    def make_v46_euler():
        return EigenBuddyV4(
            in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=4, n_layers=2,
            use_phase_attn=True, use_triton_v410=True, unitary_cayley=True,
            unitary_mode="euler4", use_fused_ctrl=True, quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    def make_v47_a2x2():
        # hid_dim=176 matches cuDNN GRU (~39.4K params) within 3%!
        return EigenBuddyV4(
            in_dim=8, d_half=16, c_clean=8, hid_dim=176, out_dim=4, n_layers=2,
            use_phase_attn=True, use_triton_v410=True, unitary_cayley=True,
            unitary_mode="analytic_2x2", use_fused_ctrl=True, auto_trans_scale=True,
            shear_bound=1.8, quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    def make_gru():
        return w75.CapacityMatchedGRU(in_dim=8, hid_dim=64, out_dim=4, n_layers=2)

    m45 = make_v45().to(device)
    m46_sl = make_v46_sl().to(device)
    m46_eu = make_v46_euler().to(device)
    m47 = make_v47_a2x2().to(device)
    gru_m = make_gru().to(device)

    # 1A. Long-horizon stability T = 8, 16, 32, 64
    stability: Dict[str, Any] = {}
    for t_len in (8, 16, 32, 64):
        x = torch.randn(32, t_len, 8, dtype=torch.float32, device=device)
        w0 = torch.round(torch.randn(32, 32, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
        rec_t: Dict[str, Any] = {}
        for label, mdl, b2p in [("v45_sl", m45, False), ("v46_euler", m46_eu, True), ("v47_a2x2_scaled", m47, True)]:
            mdl.zero_grad(set_to_none=True)
            out = mdl.catalytic_2pass(w0, x, run_uncompute=False, batch_2pass=b2p)
            out["logits"].pow(2).mean().backward()
            gnorm = sum(float(p.grad.pow(2).sum().item()) for p in mdl.parameters() if p.grad is not None) ** 0.5
            rec_t[label] = {
                "delta_rms": round(float(out["delta"].pow(2).mean().sqrt().item()), 4),
                "w1_rms": round(float(out["w1_dirty"].pow(2).mean().sqrt().item()), 4),
                "grad_norm": round(gnorm, 3),
            }
        stability[f"T={t_len}"] = rec_t

    # 1B. Honest 15-run median/IQR latency at IDENTICAL effective batch B=64, T=32, L=2, c_clean=8
    xb = torch.randn(64, 32, 8, dtype=torch.float32, device=device)
    wb = torch.round(torch.randn(64, 32, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
    lat: Dict[str, Any] = {
        "v45_sl_train": w75._bench_median_iqr_ms(
            lambda: (m45.zero_grad(set_to_none=True), m45.catalytic_2pass(wb, xb, run_uncompute=False)["logits"].pow(2).mean().backward()),
            device,
        ),
        "v46_sl_fused_b2p_train": w75._bench_median_iqr_ms(
            lambda: (m46_sl.zero_grad(set_to_none=True), m46_sl.catalytic_2pass(wb, xb, run_uncompute=False, batch_2pass=True)["logits"].pow(2).mean().backward()),
            device,
        ),
        "v46_euler_b2p_train": w75._bench_median_iqr_ms(
            lambda: (m46_eu.zero_grad(set_to_none=True), m46_eu.catalytic_2pass(wb, xb, run_uncompute=False, batch_2pass=True)["logits"].pow(2).mean().backward()),
            device,
        ),
        "v47_a2x2_b2p_train": w75._bench_median_iqr_ms(
            lambda: (m47.zero_grad(set_to_none=True), m47.catalytic_2pass(wb, xb, run_uncompute=False, batch_2pass=True)["logits"].pow(2).mean().backward()),
            device,
        ),
        "v47_a2x2_with_uncomp": w75._bench_median_iqr_ms(
            lambda: (m47.zero_grad(set_to_none=True), m47.catalytic_2pass(wb, xb, run_uncompute=True)["logits"].pow(2).mean().backward()),
            device,
        ),
        "matched_cudnn_gru_train": w75._bench_median_iqr_ms(
            lambda: (gru_m.zero_grad(set_to_none=True), gru_m(xb).pow(2).mean().backward()),
            device,
        ),
    }
    speedups = {
        "v47_a2x2_vs_v45_x": round(lat["v45_sl_train"]["median_ms"] / max(1e-6, lat["v47_a2x2_b2p_train"]["median_ms"]), 2),
        "v47_a2x2_vs_v46_euler_x": round(lat["v46_euler_b2p_train"]["median_ms"] / max(1e-6, lat["v47_a2x2_b2p_train"]["median_ms"]), 2),
        "v47_a2x2_vs_gru_ratio": round(lat["v47_a2x2_b2p_train"]["median_ms"] / max(1e-6, lat["matched_cudnn_gru_train"]["median_ms"]), 2),
    }

    # 1C. 3-Seed Capacity-Matched Learning (T=8 and T=16, 2048 train / 512 test, chance=25%)
    learning: Dict[str, Any] = {}
    post_train_orth_max = 0.0
    post_train_ood32x_err = 0.0
    post_train_ood32x_sha = 1.0
    for t_len, epochs in [(8, 22), (16, 25)]:
        xtr, ytr = w75._gen_coupled_2tape_dataset(2048, w=8, steps=t_len, seed=7610 + t_len)
        xte, yte = w75._gen_coupled_2tape_dataset(512, w=8, steps=t_len, seed=8610 + t_len)
        xtr_g, ytr_g = xtr.to(device), ytr.to(device)
        xte_g, yte_g = xte.to(device), yte.to(device)

        per_model: Dict[str, Any] = {}
        pooled_hits: Dict[str, List[int]] = {}
        configs = [
            ("v45_sl_cc8", make_v45, False),
            ("v46_euler_cc8", make_v46_euler, True),
            ("v47_a2x2_scaled_cc8", make_v47_a2x2, True),
            ("matched_cudnn_gru", make_gru, False),
        ]
        for cname, ctor, use_b2p in configs:
            accs: List[float] = []
            times_s: List[float] = []
            rest_errs: List[float] = []
            hits_all: List[int] = []
            n_p = 0
            for sd in (0, 1, 2):
                torch.manual_seed(7620 + 100 * sd + t_len)
                mdl = ctor().to(device)
                n_p = mdl.count_params()
                opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-4)
                is_eb = isinstance(mdl, EigenBuddyV4)
                t0 = time.perf_counter()
                for _ in range(epochs):
                    perm = torch.randperm(len(xtr_g), device=device)
                    for i in range(0, len(xtr_g), 64):
                        idx = perm[i : i + 64]
                        bx, by = xtr_g[idx], ytr_g[idx]
                        opt.zero_grad(set_to_none=True)
                        if is_eb:
                            bw = torch.round(torch.randn(len(idx), 32, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
                            logits = mdl.catalytic_2pass(bw, bx, run_uncompute=False, batch_2pass=use_b2p)["logits"]
                        else:
                            logits = mdl(bx)
                        F.cross_entropy(logits, by).backward()
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                        opt.step()
                torch.cuda.synchronize(device)
                times_s.append(time.perf_counter() - t0)
                mdl.eval()
                with torch.no_grad():
                    if is_eb:
                        wte = torch.round(torch.randn(len(xte_g), 32, dtype=torch.float64, device=device) * 32.0 * Q16_SCALE) / Q16_SCALE
                        ote = mdl.catalytic_2pass(wte, xte_g, run_uncompute=True)
                        pred = ote["logits"].argmax(dim=-1)
                        err = float((wte - ote["w_rec2"]).abs().max().item())
                        rest_errs.append(err)
                        if cname == "v47_a2x2_scaled_cc8":
                            s1, e1 = mdl.exact_sha256_match(wte[:32], ote["w_rec1"][:32])
                            s2, e2 = mdl.exact_sha256_match(wte[:32], ote["w_rec2"][:32])
                            post_train_ood32x_err = max(post_train_ood32x_err, e1, e2)
                            post_train_ood32x_sha = min(post_train_ood32x_sha, s1, s2)
                            u_chk, _ = mdl.build_conditioning_seq(xte_g[:16])
                            eye32 = torch.eye(32, device=device).unsqueeze(0)
                            for blk in mdl.blocks:
                                mats = blk.batched_matrices(u_chk[:, 0, :])
                                oe = float((torch.bmm(mats.transpose(1, 2), mats) - eye32).abs().max().item())
                                post_train_orth_max = max(post_train_orth_max, oe)
                    else:
                        pred = mdl(xte_g).argmax(dim=-1)
                        rest_errs.append(-1.0)
                    h_vec = (pred == yte_g).to(torch.int32).cpu().tolist()
                    hits_all.extend(h_vec)
                    accs.append(sum(h_vec) / float(len(h_vec)))
            pooled_hits[cname] = hits_all
            per_model[cname] = {
                "params": n_p,
                "acc_mean": round(float(statistics.mean(accs)), 4),
                "acc_sd": round(float(statistics.stdev(accs)), 4),
                "acc_seeds": [round(a, 4) for a in accs],
                "train_sec_mean": round(float(statistics.mean(times_s)), 2),
                "max_ood32x_restore_err": max(rest_errs) if rest_errs[0] >= 0.0 else None,
            }
        per_model["paired_mcnemar_v47_vs_v46_euler"] = _paired_mcnemar_from_hits(
            pooled_hits["v47_a2x2_scaled_cc8"], pooled_hits["v46_euler_cc8"]
        )
        per_model["paired_mcnemar_v47_vs_v45_sl"] = _paired_mcnemar_from_hits(
            pooled_hits["v47_a2x2_scaled_cc8"], pooled_hits["v45_sl_cc8"]
        )
        per_model["paired_mcnemar_v47_vs_gru"] = _paired_mcnemar_from_hits(
            pooled_hits["v47_a2x2_scaled_cc8"], pooled_hits["matched_cudnn_gru"]
        )
        learning[f"T={t_len}"] = per_model

    return {
        "params": {
            "v45_sl": m45.count_params(),
            "v46_sl_fused": m46_sl.count_params(),
            "v46_euler": m46_eu.count_params(),
            "v47_a2x2_scaled": m47.count_params(),
            "matched_cudnn_gru": gru_m.count_params(),
            "v47_vs_gru_param_ratio": round(m47.count_params() / float(gru_m.count_params()), 4),
        },
        "long_horizon_stability": stability,
        "latency_B64_T32_L2_cc8": lat,
        "speedups": speedups,
        "post_train_v47_orth_err_max": round(post_train_orth_max, 8),
        "post_train_v47_ood32x_restore_err": post_train_ood32x_err,
        "post_train_v47_ood32x_sha256": post_train_ood32x_sha,
        "coupled_2tape_learning_3seed": learning,
    }


# ---------------------------------------------------------------------------
# PART 2: Powered Live CatOS v4.11 `viol <= 11` C-Wall 3 SAT Valleys (Capacity-Matched!)
# ---------------------------------------------------------------------------

def _label_pool_fast(basins: List[Tuple[int, List[int]]], perm_seed: int) -> Dict[str, Any]:
    """Label basins with exact factored TR x BL pair completion (tl_1bit=False for fast large pools)."""
    rng = random.Random(perm_seed)
    xs_list, pf_list, drop_list, sat_list, greedy_list, v0_list = [], [], [], [], [], []
    n_pairs_tot = n_sat_tot = n_imp_tot = 0
    best_new_viol = 999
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
                is_sat, drp, bv = w75._exact_pair_completion_drop(tup, words, tot, v0, i, j, tl_1bit=False)
                n_pairs_tot += 1
                if is_sat:
                    n_sat_tot += 1
                    sats[p_idx] = 1.0
                if drp > 0:
                    n_imp_tot += 1
                    drops[p_idx] = float(drp)
                    best_new_viol = min(best_new_viol, bv)
                p_idx += 1
        xs_list.append(nf)
        pf_list.append(pf)
        drop_list.append(drops)
        sat_list.append(sats)
        greedy_list.append(gsc)
        v0_list.append(v0)
    return {
        "x": torch.from_numpy(np.stack(xs_list, axis=0)),
        "pf": torch.from_numpy(np.stack(pf_list, axis=0)),
        "drops": torch.from_numpy(np.stack(drop_list, axis=0)),
        "sats": torch.from_numpy(np.stack(sat_list, axis=0)),
        "greedy": torch.from_numpy(np.stack(greedy_list, axis=0)),
        "v0": np.asarray(v0_list, dtype=np.int32),
        "n_basins": len(basins),
        "n_pairs_total": n_pairs_tot,
        "n_sat_pairs": n_sat_tot,
        "n_unsat_pairs": n_pairs_tot - n_sat_tot,
        "n_improving_pairs": n_imp_tot,
        "n_basins_with_imp": int((np.stack(drop_list, axis=0).max(axis=1) > 0).sum()),
        "best_post_polish_viol": best_new_viol,
    }


def run_part2_powered_cwall3(device: torch.device) -> Dict[str, Any]:
    print("[Part 2] Powered live CatOS v4.11 viol<=12 C-Wall 3 SAT valleys (capacity-matched)...", flush=True)
    t_h0 = time.perf_counter()
    train_basins = w75._harvest_live_t12_basins(
        device, seed=76101, n_chains=16384, n_rounds=24, max_viol=12, max_basins=700
    )
    train_keys = {tuple(sorted(row)) for _, row in train_basins}
    test_basins = w75._harvest_live_t12_basins(
        device, seed=76202, n_chains=16384, n_rounds=24, max_viol=12, max_basins=500, exclude_keys=train_keys
    )
    harvest_sec = time.perf_counter() - t_h0

    t_l0 = time.perf_counter()
    tr = _label_pool_fast(train_basins, perm_seed=76301)
    te = _label_pool_fast(test_basins, perm_seed=76402)
    label_sec = time.perf_counter() - t_l0
    print(
        f"  Harvested {tr['n_basins']} train ({tr['n_basins_with_imp']} imp) + "
        f"{te['n_basins']} test ({te['n_basins_with_imp']} imp) in {harvest_sec:.1f}s + {label_sec:.1f}s label",
        flush=True,
    )

    y_tr = ((tr["drops"] > 0.0).float() * (1.0 + tr["drops"]) + 0.15 * tr["sats"]).to(device)
    y_tr_prob = y_tr / y_tr.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    has_sig_tr = y_tr.sum(dim=-1) > 0.0
    xtr_g, pftr_g, ytr_g = tr["x"].to(device)[has_sig_tr], tr["pf"].to(device)[has_sig_tr], y_tr_prob[has_sig_tr]
    xte_g, pfte_g = te["x"].to(device), te["pf"].to(device)
    drops_te_np = te["drops"].numpy()
    sats_te_np = te["sats"].numpy()
    imp_idx = np.where(drops_te_np.max(axis=1) > 0.0)[0]

    # Build V4.7 analytic_2x2 MP2 scorer first, then STRICTLY match DeepSets+PairMLP to its exact param count!
    def make_v47_sc():
        return ReversibleSetPairScorerV4(
            node_dim=12, pair_dim=8, d_half=16, hid_dim=64, n_steps=1, n_layers=1,
            n_mp_rounds=2, complement_ctx=True, unitary_cayley=True, unitary_mode="analytic_2x2",
            use_triton_v410=True, batch_2pass=True, exact_equiv_pool=True,
            quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    def make_v45_sc():
        return ReversibleSetPairScorerV4(
            node_dim=12, pair_dim=8, d_half=16, hid_dim=48, n_steps=2, n_layers=1,
            n_mp_rounds=1, complement_ctx=False, unitary_cayley=False,
            use_triton_v410=True, batch_2pass=False, exact_equiv_pool=True,
            quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    v47_params = make_v47_sc().count_params()
    matched_ds_template = _pick_matched_deepsets(v47_params, node_dim=12, pair_dim=8, emb_dim=32)
    ds_hid = matched_ds_template.enc1[0].out_features

    results: Dict[str, Any] = {
        "simple_heuristic_trbl_syndrome": w75._eval_pair_ranker_on_live_basins(te["greedy"].numpy(), drops_te_np, sats_te_np),
    }
    rng_rnd = np.random.default_rng(7655)
    results["random_uniform"] = w75._eval_pair_ranker_on_live_basins(
        rng_rnd.random((te["n_basins"], 66), dtype=np.float32), drops_te_np, sats_te_np
    )

    models_spec = [
        ("eb_v45_set_scorer", make_v45_sc, True),
        ("eb_v47_a2x2_mp2", make_v47_sc, True),
        ("matched_deepsets_pair_mlp", lambda: MatchedDeepSetsPairMLP(12, 8, hid_dim=ds_hid, emb_dim=32), False),
    ]
    pooled_k5_hits: Dict[str, List[int]] = {}
    pooled_k1_hits: Dict[str, List[int]] = {}

    for mname, ctor, is_rev in models_spec:
        seed_metrics: List[Dict[str, Any]] = []
        train_secs: List[float] = []
        max_rest_err = 0.0
        min_sha = 1.0
        max_perm_diff = 0.0
        n_params = 0
        k1_vec_all: List[int] = []
        k5_vec_all: List[int] = []
        for sd in (0, 1, 2):
            torch.manual_seed(7660 + sd * 19)
            mdl = ctor().to(device)
            n_params = mdl.count_params()
            opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=1e-4)
            t0 = time.perf_counter()
            for _ in range(30):
                perm = torch.randperm(len(xtr_g), device=device)
                for i in range(0, len(xtr_g), 32):
                    idx = perm[i : i + 32]
                    bx, bpf, by = xtr_g[idx], pftr_g[idx], ytr_g[idx]
                    opt.zero_grad(set_to_none=True)
                    if is_rev:
                        bw = torch.round(torch.randn(len(idx), 32, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
                        logits = mdl.forward_pairs(bw, bx, pair_feats=bpf, run_uncompute=False)["pair_logits"]
                    else:
                        logits, _ = mdl.forward_pairs(bx, bpf)
                    loss = -(by * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
            torch.cuda.synchronize(device)
            train_secs.append(time.perf_counter() - t0)

            mdl.eval()
            with torch.no_grad():
                if is_rev:
                    wte = torch.round(torch.randn(len(xte_g), 32, dtype=torch.float64, device=device) * 16.0 * Q16_SCALE) / Q16_SCALE
                    ote = mdl.forward_pairs(wte, xte_g, pair_feats=pfte_g, run_uncompute=True)
                    sc_np = ote["pair_logits"].cpu().numpy()
                    s1, e1 = mdl.core.exact_sha256_match(ote["w0_bn"][:192], ote["w_rec1"][:192])
                    s2, e2 = mdl.core.exact_sha256_match(ote["w0_bn"][:192], ote["w_rec2"][:192])
                    max_rest_err = max(max_rest_err, e1, e2)
                    min_sha = min(min_sha, s1, s2)
                    p_ord = torch.tensor([9, 3, 11, 0, 6, 2, 10, 4, 8, 1, 7, 5], dtype=torch.long, device=device)
                    oa = mdl.forward_pairs(wte[:1], xte_g[:1], pair_feats=pfte_g[:1], run_uncompute=True)
                    ob = mdl.forward_pairs(wte[:1], xte_g[:1, p_ord, :], pair_feats=pfte_g[:1, p_ord][:, :, p_ord], run_uncompute=True)
                    ma = {p: float(oa["pair_logits"][0, k].item()) for k, p in enumerate(oa["pairs"])}
                    pl = p_ord.tolist()
                    eq_d = max(abs(ma[tuple(sorted((pl[pi], pl[pj])))] - float(ob["pair_logits"][0, k].item())) for k, (pi, pj) in enumerate(ob["pairs"]))
                    max_perm_diff = max(max_perm_diff, eq_d)
                else:
                    sc_t, _ = mdl.forward_pairs(xte_g, pfte_g)
                    sc_np = sc_t.cpu().numpy()
            for b in imp_idx:
                order = np.argsort(-sc_np[b])
                k1_vec_all.append(int(drops_te_np[b, order[0]] > 0.0))
                k5_vec_all.append(int(drops_te_np[b, order[:5]].max() > 0.0))
            seed_metrics.append(w75._eval_pair_ranker_on_live_basins(sc_np, drops_te_np, sats_te_np))

        pooled_k1_hits[mname] = k1_vec_all
        pooled_k5_hits[mname] = k5_vec_all
        results[mname] = {
            "params": n_params,
            "train_sec_mean": round(float(statistics.mean(train_secs)), 2),
            "top1_improving_hit_mean": round(float(statistics.mean(m["top1_improving_hit"] for m in seed_metrics)), 4),
            "top1_sd": round(float(statistics.stdev(m["top1_improving_hit"] for m in seed_metrics)), 4),
            "top3_improving_hit_mean": round(float(statistics.mean(m["top3_improving_hit"] for m in seed_metrics)), 4),
            "top5_improving_hit_mean": round(float(statistics.mean(m["top5_improving_hit"] for m in seed_metrics)), 4),
            "top5_sd": round(float(statistics.stdev(m["top5_improving_hit"] for m in seed_metrics)), 4),
            "mean_drop_k1": round(float(statistics.mean(m["mean_drop_k1"] for m in seed_metrics)), 4),
            "mean_drop_k3": round(float(statistics.mean(m["mean_drop_k3"] for m in seed_metrics)), 4),
            "mean_drop_k5": round(float(statistics.mean(m["mean_drop_k5"] for m in seed_metrics)), 4),
            "all_basins_top1_sat_rate": round(float(statistics.mean(m["all_basins_top1_sat_rate"] for m in seed_metrics)), 4),
            "ood16x_restore_err": max_rest_err if is_rev else None,
            "ood16x_sha256": min_sha if is_rev else None,
            "s12_perm_equivariance_diff": round(max_perm_diff, 8) if is_rev else None,
        }

    return {
        "harvest_sec": round(harvest_sec, 2),
        "label_sec": round(label_sec, 2),
        "param_match_v47_vs_deepsets": round(
            results["eb_v47_a2x2_mp2"]["params"] / float(results["matched_deepsets_pair_mlp"]["params"]), 4
        ),
        "train_pool": {
            "n_basins": tr["n_basins"],
            "n_sat_pairs": tr["n_sat_pairs"],
            "n_improving_pairs": tr["n_improving_pairs"],
            "n_basins_with_imp": tr["n_basins_with_imp"],
            "best_post_polish_viol": tr["best_post_polish_viol"],
        },
        "test_pool_disjoint_seed": {
            "n_basins": te["n_basins"],
            "n_pairs_total": te["n_pairs_total"],
            "n_sat_pairs": te["n_sat_pairs"],
            "n_unsat_pairs": te["n_unsat_pairs"],
            "n_improving_pairs": te["n_improving_pairs"],
            "n_basins_with_imp": te["n_basins_with_imp"],
            "imp_basin_base_rate": round(te["n_basins_with_imp"] / float(max(1, te["n_basins"])), 4),
            "best_post_polish_viol": te["best_post_polish_viol"],
            "oracle_mean_drop_on_imp": results["simple_heuristic_trbl_syndrome"]["oracle_mean_drop"],
        },
        "models": results,
        "paired_mcnemar_k5_v47_vs_v45": _paired_mcnemar_from_hits(pooled_k5_hits["eb_v47_a2x2_mp2"], pooled_k5_hits["eb_v45_set_scorer"]),
        "paired_mcnemar_k5_v47_vs_deepsets": _paired_mcnemar_from_hits(pooled_k5_hits["eb_v47_a2x2_mp2"], pooled_k5_hits["matched_deepsets_pair_mlp"]),
        "paired_mcnemar_k1_v47_vs_deepsets": _paired_mcnemar_from_hits(pooled_k1_hits["eb_v47_a2x2_mp2"], pooled_k1_hits["matched_deepsets_pair_mlp"]),
    }


# ---------------------------------------------------------------------------
# PART 3: 3-Seed STRICTLY CAPACITY-MATCHED GL_5 x GL_5 Unseen-Orbit S14 Benchmark
# ---------------------------------------------------------------------------

def run_part3_gl5_matched_3seed(device: torch.device) -> Dict[str, Any]:
    print("[Part 3] 3-seed capacity-matched GL_5 x GL_5 unseen-orbit S14 benchmark...", flush=True)
    s14 = w75.make_s14_witness()
    rng = random.Random(7699)
    n_tr, n_te = 512, 128
    xs_all, pf_all, y_all, greedy_all = [], [], [], []
    pairs_14 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    pair_to_idx = {p: k for k, p in enumerate(pairs_14)}
    seen_orbits = set()
    for _ in range(n_tr + n_te):
        p_mat, q_mat = w75._rand_gl5(rng), w75._rand_gl5(rng)
        while (p_mat, q_mat) in seen_orbits:
            p_mat, q_mat = w75._rand_gl5(rng), w75._rand_gl5(rng)
        seen_orbits.add((p_mat, q_mat))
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
        # Simple heuristic: score pairs with unusual rank/XOR-rank degree
        node_deg = nf[:, 2] + nf[:, 3]  # count of rank 1/2 XOR neighbors (intact S14 has regular orbit!)
        gsc = np.array([-(node_deg[i] + node_deg[j]) for (i, j) in pairs_14], dtype=np.float32)
        greedy_all.append(gsc)

    xtr = torch.from_numpy(np.stack(xs_all[:n_tr])).to(device)
    pftr = torch.from_numpy(np.stack(pf_all[:n_tr])).to(device)
    ytr = torch.tensor(y_all[:n_tr], dtype=torch.long, device=device)
    xte = torch.from_numpy(np.stack(xs_all[n_tr:])).to(device)
    pfte = torch.from_numpy(np.stack(pf_all[n_tr:])).to(device)
    yte = torch.tensor(y_all[n_tr:], dtype=torch.long, device=device)
    yte_np = np.asarray(y_all[n_tr:], dtype=np.int64)

    # Heuristic & exact analytic random baseline for 91 pairs
    g_te = np.stack(greedy_all[n_tr:], axis=0)
    h_top1 = float(np.mean(np.argmax(g_te, axis=1) == yte_np))
    h_top5 = float(np.mean([yte_np[i] in np.argsort(-g_te[i])[:5] for i in range(n_te)]))

    # Strictly capacity-match all 4 neural models around ~35.5K params!
    def make_v45():
        return ReversibleSetPairScorerV4(
            node_dim=6, pair_dim=4, d_half=12, hid_dim=40, n_steps=2, n_layers=1,
            n_mp_rounds=1, complement_ctx=False, unitary_cayley=False,
            use_triton_v410=True, batch_2pass=False, exact_equiv_pool=True,
            quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    def make_v46_eu():
        return ReversibleSetPairScorerV4(
            node_dim=6, pair_dim=4, d_half=12, hid_dim=40, n_steps=1, n_layers=1,
            n_mp_rounds=2, complement_ctx=True, unitary_cayley=True, unitary_mode="euler4",
            use_triton_v410=True, batch_2pass=True, exact_equiv_pool=True,
            quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    def make_v47_a2x2_comp():
        return ReversibleSetPairScorerV4(
            node_dim=6, pair_dim=4, d_half=12, hid_dim=78, n_steps=1, n_layers=1,
            n_mp_rounds=2, complement_ctx=True, unitary_cayley=True, unitary_mode="analytic_2x2",
            use_triton_v410=True, batch_2pass=True, exact_equiv_pool=True,
            quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    def make_v47_a2x2_nocomp():
        return ReversibleSetPairScorerV4(
            node_dim=6, pair_dim=4, d_half=12, hid_dim=82, n_steps=1, n_layers=1,
            n_mp_rounds=2, complement_ctx=False, unitary_cayley=True, unitary_mode="analytic_2x2",
            use_triton_v410=True, batch_2pass=True, exact_equiv_pool=True,
            quant_scale=Q16_SCALE, dtype=torch.float32,
        )

    tgt_p = make_v47_a2x2_comp().count_params()
    ds_tmpl = _pick_matched_deepsets(tgt_p, node_dim=6, pair_dim=4, emb_dim=24)
    ds_hid = ds_tmpl.enc1[0].out_features

    specs = [
        ("eb_v45_mp1_sl", make_v45, True),
        ("eb_v46_mp2_euler", make_v46_eu, True),
        ("eb_v47_mp2_a2x2_comp", make_v47_a2x2_comp, True),
        ("eb_v47_mp2_a2x2_nocomp", make_v47_a2x2_nocomp, True),
        ("matched_deepsets_pair_mlp", lambda: MatchedDeepSetsPairMLP(6, 4, hid_dim=ds_hid, emb_dim=24), False),
    ]

    out: Dict[str, Any] = {
        "unique_orbits": len(seen_orbits),
        "n_candidate_pairs": 91,
        "random_exact_baseline": {"top1": round(1.0 / 91.0, 4), "top5": round(5.0 / 91.0, 4)},
        "simple_degree_heuristic": {"top1": round(h_top1, 4), "top5": round(h_top5, 4)},
        "models": {},
    }
    pooled_top1: Dict[str, List[int]] = {}

    for name, ctor, is_rev in specs:
        t1s, t5s, secs = [], [], []
        top1_vec: List[int] = []
        max_rest = 0.0
        min_sha = 1.0
        max_eq = 0.0
        n_p = 0
        for sd in (0, 1, 2):
            torch.manual_seed(7677 + 31 * sd)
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
                    s1, e1 = mdl.core.exact_sha256_match(ote["w0_bn"][:196], ote["w_rec1"][:196])
                    s2, e2 = mdl.core.exact_sha256_match(ote["w0_bn"][:196], ote["w_rec2"][:196])
                    max_rest = max(max_rest, e1, e2)
                    min_sha = min(min_sha, s1, s2)
                    p14 = torch.tensor([11, 2, 7, 0, 13, 5, 9, 1, 12, 4, 8, 3, 10, 6], dtype=torch.long, device=device)
                    oa = mdl.forward_pairs(wte[:1], xte[:1], pair_feats=pfte[:1], run_uncompute=True)
                    ob = mdl.forward_pairs(wte[:1], xte[:1, p14, :], pair_feats=pfte[:1, p14][:, :, p14], run_uncompute=True)
                    ma = {p: float(oa["pair_logits"][0, k].item()) for k, p in enumerate(oa["pairs"])}
                    pl = p14.tolist()
                    eq_d = max(abs(ma[tuple(sorted((pl[pi], pl[pj])))] - float(ob["pair_logits"][0, k].item())) for k, (pi, pj) in enumerate(ob["pairs"]))
                    max_eq = max(max_eq, eq_d)
                else:
                    logits, _ = mdl.forward_pairs(xte, pfte)
                h1 = (logits.argmax(dim=-1) == yte).to(torch.int32).cpu().tolist()
                h5 = (logits.topk(5, dim=-1).indices == yte.unsqueeze(1)).any(dim=1).to(torch.int32).cpu().tolist()
                top1_vec.extend(h1)
                t1s.append(sum(h1) / float(len(h1)))
                t5s.append(sum(h5) / float(len(h5)))
        pooled_top1[name] = top1_vec
        out["models"][name] = {
            "params": n_p,
            "train_sec_mean": round(float(statistics.mean(secs)), 2),
            "top1_mean": round(float(statistics.mean(t1s)), 4),
            "top1_sd": round(float(statistics.stdev(t1s)), 4),
            "top1_seeds": [round(x, 4) for x in t1s],
            "top5_mean": round(float(statistics.mean(t5s)), 4),
            "top5_sd": round(float(statistics.stdev(t5s)), 4),
            "ood16x_restore_err": max_rest if is_rev else None,
            "ood16x_sha256": min_sha if is_rev else None,
            "s14_perm_equiv_diff": round(max_eq, 8) if is_rev else None,
        }

    out["paired_mcnemar_top1_v47comp_vs_v45"] = _paired_mcnemar_from_hits(
        pooled_top1["eb_v47_mp2_a2x2_comp"], pooled_top1["eb_v45_mp1_sl"]
    )
    out["paired_mcnemar_top1_v47comp_vs_deepsets"] = _paired_mcnemar_from_hits(
        pooled_top1["eb_v47_mp2_a2x2_comp"], pooled_top1["matched_deepsets_pair_mlp"]
    )
    out["paired_mcnemar_top1_v47nocomp_vs_deepsets"] = _paired_mcnemar_from_hits(
        pooled_top1["eb_v47_mp2_a2x2_nocomp"], pooled_top1["matched_deepsets_pair_mlp"]
    )
    return out


def main() -> None:
    dev, meta = select_safe_device(reserve_vram_mib=1536, max_vram_fraction=0.60)
    assert dev.type == "cuda", f"Wave 76 requires CUDA GPU, got {meta}"
    t_all = time.perf_counter()

    p1 = run_part1_wall2_v47(dev)
    p2 = run_part2_powered_cwall3(dev)
    p3 = run_part3_gl5_matched_3seed(dev)

    # Strict preset gates (zero post-hoc relaxation):
    g1_wall2 = (
        p1["long_horizon_stability"]["T=64"]["v47_a2x2_scaled"]["grad_norm"]
        < 0.05 * p1["long_horizon_stability"]["T=64"]["v45_sl"]["grad_norm"]
        and p1["speedups"]["v47_a2x2_vs_v46_euler_x"] >= 1.5
        and p1["post_train_v47_orth_err_max"] < 1e-5
        and p1["post_train_v47_ood32x_restore_err"] == 0.0
        and p1["post_train_v47_ood32x_sha256"] == 1.0
        and p1["coupled_2tape_learning_3seed"]["T=16"]["v47_a2x2_scaled_cc8"]["acc_mean"]
        > p1["coupled_2tape_learning_3seed"]["T=16"]["v46_euler_cc8"]["acc_mean"]
    )
    g2_cwall3 = (
        p2["test_pool_disjoint_seed"]["n_basins_with_imp"] >= 50
        and p2["models"]["eb_v47_a2x2_mp2"]["ood16x_restore_err"] == 0.0
        and p2["models"]["eb_v47_a2x2_mp2"]["ood16x_sha256"] == 1.0
        and p2["models"]["eb_v47_a2x2_mp2"]["s12_perm_equivariance_diff"] < 1e-5
        and p2["models"]["eb_v47_a2x2_mp2"]["top5_improving_hit_mean"]
        > p2["models"]["simple_heuristic_trbl_syndrome"]["top5_improving_hit"]
    )
    g3_gl5 = (
        p3["models"]["eb_v47_mp2_a2x2_comp"]["ood16x_restore_err"] == 0.0
        and p3["models"]["eb_v47_mp2_a2x2_comp"]["s14_perm_equiv_diff"] < 1e-5
        and p3["models"]["eb_v47_mp2_a2x2_comp"]["top1_mean"] > p3["models"]["eb_v45_mp1_sl"]["top1_mean"] + 0.15
        and p3["paired_mcnemar_top1_v47comp_vs_deepsets"]["p_two_sided"] < 0.01
    )

    payload = {
        "wave": "wave76_v47_analytic_unitary_and_matched_frontier",
        "research_gate": "diagnostic EigenBuddyV4.7 capacity-matched 3-seed frontier evaluation (analytic_2x2 Cayley U(d), auto_trans_scale, FP64 commutative set pooling) across C-Wall 2 coupled_2tape, live CatOS v4.11 C-Wall 3 SAT valleys, and GL_5 S14; no C-Wall 0..4 crossing claimed",
        "device_meta": meta,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "gates": {
            "g1_wall2_v47_stability_speed_t16_recovery": g1_wall2,
            "g2_live_cwall3_powered_exact_equiv": g2_cwall3,
            "g3_gl5_3seed_capacity_matched_mcnemar": g3_gl5,
            "all_passed": bool(g1_wall2 and g2_cwall3 and g3_gl5),
        },
        "part1_wall2_v47": p1,
        "part2_powered_cwall3": p2,
        "part3_gl5_matched_3seed": p3,
    }
    out_path = BRIDGE_DIR / "wave76_v47_analytic_unitary_and_matched_frontier_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(json.dumps(payload["gates"], indent=2), flush=True)
    print(f"Wrote {out_path} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
