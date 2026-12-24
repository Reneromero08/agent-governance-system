#!/usr/bin/env python3
"""wave73_eigen_buddy_v44_triton_and_wall3_frontier.py - EigenBuddyV4.4 (Triton v4.10) Live C-Wall 3 Frontier Strike.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: storage/venv_gpu/bin/python -B -O active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave73_eigen_buddy_v44_triton_and_wall3_frontier.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Wire CatOS v4.10 FP32/Int64-Q16 Triton SL(2d) into EigenBuddyV4.4 (`use_triton_v410=True`), measure real end-to-end RTX 3060 training speedups vs Eager FP64 & Irreversible FP32 GRU, and deploy EigenBuddyV4.4 LIVE onto the open C-Wall 3 determinant-sum frontier `t*(5; F_2)` for multi-matrix pair-jump guidance (`C(14,2)=91` corrupted S14 recovery + `C(12,2)=66` live non-bordered open t=12 basins from CatOS's 4.5B/s GPU hunter) verified via exact F_2 deg1+2 completion and CatOS's 21.8T det/s 33.5M bilinear GPU verifier.
BRANCH_STATUS: OPEN
OFF_MOONSHOT: real live C-Wall 3 frontier pair-jump guidance and Triton v4.10 acceleration (no Wall-3 crossing claimed)

CONSTRUCTION INPUTS: EigenBuddyV4.4 (`use_triton_v410=True`, `PhaseQueryAttentionReadoutV4`, `SpeculativeTapeSession`),
  read-only CatOS v4.10 `triton_sl4_v410.py`, `wall3_det5_turbo_v2.py` (4.5B/s anti-border hunter & 21.8T det/s
  33.5M verifier), and `wall3_det5_triton_hunter.py` (`make_s14_witness`, `complete_pair_deg1_deg2_exact`).
VERIFICATION INPUTS: RTX 3060 end-to-end speedups (`T=16, 64, 256`), 16x OOD `0.0` SHA-256 restore, 128 strictly unseen
  2-matrix-corrupted S14 basins (live 33.5M-verified exact recovery at K=1,3,5 pair budget vs Random, 1-Step Greedy,
  and Capacity-Matched GRU), and 64 strictly unseen live non-bordered open t=12 basins at K=3,5 pair-polish budget.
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
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parents[4]
CATOS_V4_PY = THIS_DIR.parent / "catos" / "v4" / "python"
CATOS_V4_FR = THIS_DIR.parent / "catos" / "v4" / "frontier"

for _p in (str(LAB_ROOT), str(CATOS_V4_PY), str(CATOS_V4_FR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from EIGEN_HOLO.eigen_buddy.core import EigenBuddyV4, select_safe_device  # noqa: E402
from wall3_det5_triton_hunter import (  # noqa: E402
    complete_pair_deg1_deg2_exact,
    evaluate_tuple_det5_py,
    make_s14_witness,
    minor5_words_fast_py,
)
from wall3_det5_turbo_v2 import (  # noqa: E402
    run_gpu_pt_sa_turbo_v2_round,
    verify_all_33m_m5_f2_bilinear_gpu,
)

Q16 = 65536.0


def _sample_q16_f64(n: int, dim: int, rng: np.random.Generator, device: torch.device, scale: float = 4.0) -> torch.Tensor:
    raw = rng.normal(0.0, scale, size=(n, dim)).astype(np.float64)
    return (torch.round(torch.from_numpy(raw) * Q16) / Q16).to(device=device)


class _MatchedGRU(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.cell = nn.GRUCell(in_dim, hid_dim, dtype=dtype)
        self.head = nn.Linear(hid_dim, out_dim, dtype=dtype)
        self.hid_dim = hid_dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.zeros(x.shape[0], self.hid_dim, dtype=self.dtype, device=x.device)
        for t in range(x.shape[1]):
            h = self.cell(x[:, t, :], h)
        return self.head(h)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _pair_list(t_len: int) -> List[Tuple[int, int]]:
    return [(i, j) for i in range(t_len) for j in range(i + 1, t_len)]


def _encode_wall3_tuple(mats: Sequence[int]) -> np.ndarray:
    """Encode an M_5(F_2) matrix tuple (t_len,) into (t_len, 36) pure observable features (ZERO oracle labels!)."""
    t_len = len(mats)
    w_list = [minor5_words_fast_py(int(m) & 0x1FFFFFF) for m in mats]
    s0 = s1 = s2 = s3 = s4 = 0
    for w0, w1, w2, w3, w4 in w_list:
        s0 ^= w0
        s1 ^= w1
        s2 ^= w2
        s3 ^= w3
        s4 ^= w4
    s_deg1 = (s0 >> 1) & 0x1FFFFFF
    det_sum = float(s0 & 1)
    v1 = float(s_deg1.bit_count()) / 25.0
    v2 = float(s1.bit_count() + s2.bit_count()) / 100.0
    v3 = float(s3.bit_count() + s4.bit_count()) / 100.0
    v4 = float(((s0 >> 26) & 0x1FFFFFF).bit_count()) / 25.0

    feats = np.zeros((t_len, 36), dtype=np.float32)
    for i, m_raw in enumerate(mats):
        m = int(m_raw) & 0x1FFFFFF
        for b in range(25):
            feats[i, b] = 1.0 if ((m >> b) & 1) else 0.0
        w0, w1, w2, w3, w4 = w_list[i]
        feats[i, 25] = float(w0 & 1)
        feats[i, 26] = float(m.bit_count()) / 25.0
        feats[i, 27] = float((m ^ s_deg1).bit_count()) / 25.0
        # Fraction of global syndrome bits this slot shares (pure observable linear correlation!)
        feats[i, 28] = float((w1 & s1).bit_count() + (w2 & s2).bit_count()) / max(1.0, float(s1.bit_count() + s2.bit_count()))
        feats[i, 29] = float((w3 & s3).bit_count() + (w4 & s4).bit_count()) / max(1.0, float(s3.bit_count() + s4.bit_count()))
        feats[i, 30] = det_sum
        feats[i, 31] = v1
        feats[i, 32] = v2
        feats[i, 33] = v3
        feats[i, 34] = v4
        feats[i, 35] = float(i) / max(1.0, float(t_len - 1))
    return feats


def _greedy_1step_pair_ranking(mats: Sequence[int]) -> List[int]:
    """CatOS v4.9 1-step local greedy baseline: score each single slot by best 1-bit drop, rank pairs by sum."""
    t_len = len(mats)
    w_list = [minor5_words_fast_py(int(m) & 0x1FFFFFF) for m in mats]
    s0 = s1 = s2 = s3 = s4 = 0
    for w0, w1, w2, w3, w4 in w_list:
        s0 ^= w0
        s1 ^= w1
        s2 ^= w2
        s3 ^= w3
        s4 ^= w4
    base_v = ((s0 & 1) ^ 1) + ((s0 >> 1) & 0x1FFFFFF).bit_count() + ((s0 >> 26) & 0x1FFFFFF).bit_count() + s1.bit_count() + s2.bit_count() + s3.bit_count() + s4.bit_count()

    slot_gains = np.zeros(t_len, dtype=np.float64)
    for i in range(t_len):
        m = int(mats[i]) & 0x1FFFFFF
        w0, w1, w2, w3, w4 = w_list[i]
        r0, r1, r2, r3, r4 = s0 ^ w0, s1 ^ w1, s2 ^ w2, s3 ^ w3, s4 ^ w4
        best_gain = -999.0
        for b in range(25):
            n0, n1, n2, n3, n4 = minor5_words_fast_py(m ^ (1 << b))
            t0, t1, t2, t3, t4 = r0 ^ n0, r1 ^ n1, r2 ^ n2, r3 ^ n3, r4 ^ n4
            nv = ((t0 & 1) ^ 1) + ((t0 >> 1) & 0x1FFFFFF).bit_count() + ((t0 >> 26) & 0x1FFFFFF).bit_count() + t1.bit_count() + t2.bit_count() + t3.bit_count() + t4.bit_count()
            g = float(base_v - nv)
            if g > best_gain:
                best_gain = g
        slot_gains[i] = best_gain

    pairs = _pair_list(t_len)
    pair_scores = np.array([slot_gains[i] + slot_gains[j] for i, j in pairs], dtype=np.float64)
    return [int(k) for k in np.argsort(-pair_scores, kind="mergesort")]


# ---------------------------------------------------------------------------
# Part 1: Real End-to-End Speedup (EigenBuddyV4.4 Triton v4.10 vs Eager FP64 vs FP32 GRU)
# ---------------------------------------------------------------------------

def _run_part1_triton_v410_speedups(device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(7301)

    def _bench_ms(fn: Any, iters: int = 16) -> float:
        for _ in range(4):
            fn()
        torch.cuda.synchronize(device)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize(device)
        return float(e0.elapsed_time(e1)) / iters

    rows: List[Dict[str, Any]] = []
    worst_restore_err = 0.0
    all_sha_ok = True

    for mode_name, shared in (("shared_paeth_d32", True), ("hypernet_d32", False)):
        for t_steps in (16, 64, 256):
            bsz = 64
            in_dim = 36
            torch.manual_seed(7302)
            m_triton = EigenBuddyV4(
                in_dim=in_dim, d_half=16, c_clean=0, hid_dim=48, out_dim=66,
                use_phase_attn=True, use_triton_v410=True, shear_bound=1.2, quant_scale=Q16,
                use_translation=True, shared_shear=shared, dtype=torch.float32,
            ).to(device)
            m_eager = EigenBuddyV4(
                in_dim=in_dim, d_half=16, c_clean=0, hid_dim=48, out_dim=66,
                use_phase_attn=True, use_triton_v410=False, shear_bound=1.2, quant_scale=Q16,
                use_translation=True, shared_shear=shared, dtype=torch.float64,
            ).to(device)
            # Match GRU capacity closely to m_triton!
            gru_h = 44 if shared else 108
            m_gru = _MatchedGRU(in_dim=in_dim, hid_dim=gru_h, out_dim=66, dtype=torch.float32).to(device)

            w0_64 = _sample_q16_f64(bsz, 32, rng, device, scale=16.0)
            x32 = torch.randn(bsz, t_steps, in_dim, dtype=torch.float32, device=device)
            x64 = x32.to(torch.float64)

            # Verify exact 0.0 SHA-256 restoration on 16x OOD tape!
            res_chk = m_triton.catalytic_2pass(w0_64, x32, run_uncompute=True)
            s1, e1 = m_triton.exact_sha256_match(w0_64, res_chk["w_rec1"])
            s2, e2 = m_triton.exact_sha256_match(w0_64, res_chk["w_rec2"])
            worst_restore_err = max(worst_restore_err, e1, e2)
            all_sha_ok = all_sha_ok and (s1 == 1.0 and s2 == 1.0)

            def _step_triton() -> None:
                m_triton.zero_grad(set_to_none=True)
                o = m_triton.catalytic_2pass(w0_64, x32, run_uncompute=False)
                o["logits"].pow(2).mean().backward()

            def _step_eager() -> None:
                m_eager.zero_grad(set_to_none=True)
                o = m_eager.catalytic_2pass(w0_64, x64, run_uncompute=False)
                o["logits"].pow(2).mean().backward()

            def _step_gru() -> None:
                m_gru.zero_grad(set_to_none=True)
                o = m_gru(x32)
                o.pow(2).mean().backward()

            ms_tri = _bench_ms(_step_triton, iters=12)
            ms_eag = _bench_ms(_step_eager, iters=6 if t_steps <= 64 else 3)
            ms_gru = _bench_ms(_step_gru, iters=12)
            row = {
                "mode": mode_name,
                "T": t_steps,
                "ebv4_params": m_triton.count_params(),
                "gru_params": m_gru.count_params(),
                "ebv4_triton_v410_ms": round(ms_tri, 3),
                "ebv4_eager_fp64_ms": round(ms_eag, 3),
                "gru_fp32_ms": round(ms_gru, 3),
                "speedup_triton_vs_eager_x": round(ms_eag / max(1e-6, ms_tri), 2),
                "ratio_triton_vs_gru_x": round(ms_tri / max(1e-6, ms_gru), 2),
                "ood16x_restore_err": max(e1, e2),
                "ood16x_sha256": min(s1, s2),
            }
            rows.append(row)
            print(
                f"  [Part 1 {mode_name} T={t_steps:3d}] TritonV410={ms_tri:.2f}ms vs EagerFP64={ms_eag:.2f}ms "
                f"({row['speedup_triton_vs_eager_x']}x faster!) vs GRU_FP32={ms_gru:.2f}ms "
                f"({row['ratio_triton_vs_gru_x']}x GRU) err={row['ood16x_restore_err']}",
                flush=True,
            )

    passed = bool(worst_restore_err == 0.0 and all_sha_ok and max(r["speedup_triton_vs_eager_x"] for r in rows) >= 5.0)
    return {
        "passed": passed,
        "worst_ood16x_restore_err": worst_restore_err,
        "all_sha256_exact": all_sha_ok,
        "benchmarks": rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Part 2: Live C-Wall 3 Task A -- 2-Matrix-Corrupted S14 Exact Pair-Jump Recovery (91 Pairs!)
# ---------------------------------------------------------------------------

def _run_part2_corrupted_s14_pair_recovery(device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    s14 = make_s14_witness()
    t_len = 14
    pairs = _pair_list(t_len)
    n_pairs = len(pairs)  # 91
    pair_to_idx = {p: idx for idx, p in enumerate(pairs)}

    rng = np.random.default_rng(7310)
    n_dev, n_test = 512, 128
    n_tot = n_dev + n_test

    X_all = np.zeros((n_tot, t_len, 36), dtype=np.float32)
    y_pair = np.zeros((n_tot,), dtype=np.int64)
    test_tuples: List[List[int]] = []
    test_start_viols: List[int] = []

    for idx in range(n_tot):
        mats = list(s14)
        # Random slot permutation first so slot position carries ZERO shortcut!
        perm = rng.permutation(t_len).tolist()
        mats = [mats[p] for p in perm]
        # Corrupt 2 distinct slots (i*, j*) with 3..7 random bitflips each!
        i_c, j_c = sorted(rng.choice(t_len, size=2, replace=False).tolist())
        for sl in (i_c, j_c):
            n_flips = int(rng.integers(3, 8))
            for b in rng.choice(25, size=n_flips, replace=False):
                mats[sl] ^= (1 << int(b))
        X_all[idx] = _encode_wall3_tuple(mats)
        y_pair[idx] = pair_to_idx[(i_c, j_c)]
        if idx >= n_dev:
            test_tuples.append(mats)
            test_start_viols.append(int(evaluate_tuple_det5_py(mats)["total_viol"]))

    x_tr = torch.from_numpy(X_all[:n_dev]).to(device)
    y_tr = torch.from_numpy(y_pair[:n_dev]).to(device)
    x_te = torch.from_numpy(X_all[n_dev:]).to(device)
    y_te = torch.from_numpy(y_pair[n_dev:]).to(device)

    # Train EigenBuddyV4.4 (Triton v4.10 FP32/Int64-Q16 + PhaseAttn!)
    torch.manual_seed(7311)
    eb = EigenBuddyV4(
        in_dim=36, d_half=16, c_clean=0, hid_dim=64, out_dim=n_pairs,
        use_phase_attn=True, use_triton_v410=True, shear_bound=1.2, quant_scale=Q16,
        use_translation=True, shared_shear=True, dtype=torch.float32,
    ).to(device)
    eb_nparams = eb.count_params()
    opt_eb = torch.optim.AdamW(eb.parameters(), lr=8e-3, weight_decay=2e-4)
    ep_n = 120
    sch_eb = torch.optim.lr_scheduler.CosineAnnealingLR(opt_eb, T_max=ep_n, eta_min=2e-4)
    ts0 = time.perf_counter()
    eb.train()
    for _ in range(ep_n):
        perm = torch.randperm(n_dev, device=device)
        for s in range(0, n_dev, 64):
            bi = perm[s : s + 64]
            opt_eb.zero_grad()
            w0 = _sample_q16_f64(len(bi), 32, rng, device, scale=4.0)
            res = eb.catalytic_2pass(w0, x_tr[bi], run_uncompute=False)
            loss = F.cross_entropy(res["logits"], y_tr[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(eb.parameters(), 2.0)
            opt_eb.step()
        sch_eb.step()
    eb_train_sec = round(time.perf_counter() - ts0, 2)

    # Evaluate EigenBuddyV4.4 via SpeculativeTapeSession on 16x OOD dirty tapes!
    eb.eval()
    with torch.no_grad():
        w0_ood = _sample_q16_f64(n_test, 32, rng, device, scale=16.0)
        res_te = eb.catalytic_2pass(w0_ood, x_te, run_uncompute=True)
        eb_logits = res_te["logits"]
        s1, e1 = eb.exact_sha256_match(w0_ood, res_te["w_rec1"])
        s2, e2 = eb.exact_sha256_match(w0_ood, res_te["w_rec2"])
        eb_restore_err = max(e1, e2)
        eb_sha = min(s1, s2)

    # Train Capacity-Matched Irreversible GRU (FP32)!
    torch.manual_seed(7312)
    gru = _MatchedGRU(in_dim=36, hid_dim=50, out_dim=n_pairs, dtype=torch.float32).to(device)
    gru_nparams = gru.count_params()
    opt_g = torch.optim.AdamW(gru.parameters(), lr=8e-3, weight_decay=2e-4)
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=ep_n, eta_min=2e-4)
    ts1 = time.perf_counter()
    for _ in range(ep_n):
        perm = torch.randperm(n_dev, device=device)
        for s in range(0, n_dev, 64):
            bi = perm[s : s + 64]
            opt_g.zero_grad()
            F.cross_entropy(gru(x_tr[bi]), y_tr[bi]).backward()
            torch.nn.utils.clip_grad_norm_(gru.parameters(), 2.0)
            opt_g.step()
        sch_g.step()
    gru_train_sec = round(time.perf_counter() - ts1, 2)
    gru.eval()
    with torch.no_grad():
        gru_logits = gru(x_te)

    # Compute exact Top-1 / Top-3 / Top-5 pair rankings + LIVE exact F_2 deg1+2 witness recovery + 33.5M GPU verification!
    eb_rank = torch.argsort(eb_logits, dim=-1, descending=True).cpu().numpy()
    gru_rank = torch.argsort(gru_logits, dim=-1, descending=True).cpu().numpy()
    rand_rank = np.array([rng.permutation(n_pairs) for _ in range(n_test)], dtype=np.int64)
    greedy_rank = np.array([_greedy_1step_pair_ranking(m) for m in test_tuples], dtype=np.int64)

    def _eval_arm_live(name: str, rank_mat: np.ndarray) -> Dict[str, Any]:
        top1_hit = float(np.mean(rank_mat[:, 0] == y_pair[n_dev:]))
        top3_hit = float(np.mean([y_pair[n_dev + i] in rank_mat[i, :3] for i in range(n_test)]))
        top5_hit = float(np.mean([y_pair[n_dev + i] in rank_mat[i, :5] for i in range(n_test)]))
        rec_k1 = 0
        rec_k3 = 0
        rec_k5 = 0
        verified_33m = 0
        for i in range(n_test):
            mats = test_tuples[i]
            found_at = 999
            recovered_w: List[int] | None = None
            for k_pos in range(5):
                pi, pj = pairs[int(rank_mat[i, k_pos])]
                fixed = [mats[m_i] for m_i in range(t_len) if m_i not in (pi, pj)]
                sol = complete_pair_deg1_deg2_exact(fixed, max_null_enum=256)
                if sol.get("consistent") and int(sol.get("best_viol", 999)) == 0:
                    found_at = k_pos + 1
                    w_cand = list(mats)
                    w_cand[pi], w_cand[pj] = sol["best_pair"]
                    recovered_w = w_cand
                    break
            if found_at <= 1:
                rec_k1 += 1
            if found_at <= 3:
                rec_k3 += 1
            if found_at <= 5:
                rec_k5 += 1
            if recovered_w is not None:
                v33 = verify_all_33m_m5_f2_bilinear_gpu(recovered_w, device)
                if v33["exact_all_33m_passed"]:
                    verified_33m += 1
        return {
            "arm": name,
            "pair_top1_acc": round(top1_hit, 4),
            "pair_top3_acc": round(top3_hit, 4),
            "pair_top5_acc": round(top5_hit, 4),
            "live_exact_s14_recovered_k1": f"{rec_k1}/{n_test}",
            "live_exact_s14_recovered_k3": f"{rec_k3}/{n_test}",
            "live_exact_s14_recovered_k5": f"{rec_k5}/{n_test}",
            "live_recovery_rate_k5": round(rec_k5 / n_test, 4),
            "exhaustive_33m_verified_k5": f"{verified_33m}/{rec_k5}",
        }

    arm_eb = _eval_arm_live("eigen_buddy_v44_triton", eb_rank)
    arm_gru = _eval_arm_live("capacity_matched_gru", gru_rank)
    arm_greedy = _eval_arm_live("catos_v49_1step_greedy", greedy_rank)
    arm_rand = _eval_arm_live("random_pair_budget", rand_rank)

    print(
        f"  [Part 2 Corrupted S14 (91 pairs, 128 unseen)] "
        f"EBv4.4({eb_nparams}p, {eb_train_sec}s, err={eb_restore_err}) Top1={arm_eb['pair_top1_acc']:.3f} Top5={arm_eb['pair_top5_acc']:.3f} Rec@5={arm_eb['live_exact_s14_recovered_k5']} (33.5M={arm_eb['exhaustive_33m_verified_k5']}) | "
        f"GRU({gru_nparams}p, {gru_train_sec}s) Top1={arm_gru['pair_top1_acc']:.3f} Top5={arm_gru['pair_top5_acc']:.3f} Rec@5={arm_gru['live_exact_s14_recovered_k5']} | "
        f"1StepGreedy Top5={arm_greedy['pair_top5_acc']:.3f} Rec@5={arm_greedy['live_exact_s14_recovered_k5']} | "
        f"Random Top5={arm_rand['pair_top5_acc']:.3f} Rec@5={arm_rand['live_exact_s14_recovered_k5']}",
        flush=True,
    )

    return {
        "n_dev_basins": n_dev,
        "n_unseen_test_basins": n_test,
        "n_candidate_pairs": n_pairs,
        "chance_top1": round(1.0 / n_pairs, 4),
        "chance_top5": round(5.0 / n_pairs, 4),
        "test_start_viol_mean": round(float(np.mean(test_start_viols)), 2),
        "eigen_buddy_v44": {
            "params": eb_nparams,
            "train_sec": eb_train_sec,
            "ood16x_restore_err": eb_restore_err,
            "ood16x_sha256": eb_sha,
            **arm_eb,
        },
        "capacity_matched_gru": {"params": gru_nparams, "train_sec": gru_train_sec, **arm_gru},
        "catos_v49_1step_greedy": arm_greedy,
        "random_pair_budget": arm_rand,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Part 3: Live Open m=5, t=12 Non-Bordered C-Wall 3 Frontier Pair-Jump A/B Race!
# ---------------------------------------------------------------------------

def _run_part3_open_t12_nonbordered_pair_jumps(device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    t_len = 12
    pairs = _pair_list(t_len)
    n_pairs = len(pairs)  # 66

    # 1. Harvest 192 genuine diverse NON-BORDERED open t=12 C-Wall 3 basins via CatOS v4.10 4.5B/s GPU hunter!
    rng = np.random.default_rng(7320)
    n_chains = 4096
    init_np = rng.integers(0, 1 << 25, size=(t_len, n_chains), dtype=np.int32)
    chains_soa = torch.from_numpy(init_np).to(device)
    best_soa = chains_soa.clone()
    best_v = torch.full((n_chains,), 255, dtype=torch.int32, device=device)
    betas = torch.logspace(math.log10(0.18), math.log10(3.8), 64, device=device, dtype=torch.float32).repeat(n_chains // 64)
    sbias = torch.full((n_chains,), -1, dtype=torch.int32, device=device)
    rng_t = ((torch.arange(1, n_chains + 1, dtype=torch.int64, device=device) * 2654435761 + 73) % (1 << 31)).to(torch.int32)

    cur_syn = None
    hunter_evals = 0
    for _ in range(8):
        r = run_gpu_pt_sa_turbo_v2_round(
            chains_soa, best_soa, best_v, betas, sbias, rng_t,
            n_steps=1024, w_deg1=2, w_deg2=1, hard_det1=True, distinct_mats=True,
            anti_border=True, cur_syn_t=cur_syn,
        )
        cur_syn = r["cur_syn"]
        hunter_evals += int(r["total_evals"])

    # Select 192 diverse top non-bordered open basins (strictly disjoint 128 dev / 64 unseen test!)
    order = torch.argsort(best_v).cpu().numpy()
    pick_idx = order[0 : 192 * 4 : 4][:192]
    basins_np = best_soa[:, pick_idx].T.cpu().numpy()  # (192, 12)
    n_dev, n_test = 128, 64

    # 2. Compute exact ground-truth deg1+2 pair-polish violation drop across all 66 pairs per basin!
    X_all = np.zeros((192, t_len, 36), dtype=np.float32)
    y_drops = np.zeros((192, n_pairs), dtype=np.float32)
    base_viols = np.zeros((192,), dtype=np.int32)
    post_viols_all = np.zeros((192, n_pairs), dtype=np.int32)

    t_pol0 = time.perf_counter()
    for i in range(192):
        mats = [int(x) & 0x1FFFFFF for x in basins_np[i].tolist()]
        bv = int(evaluate_tuple_det5_py(mats)["total_viol"])
        base_viols[i] = bv
        X_all[i] = _encode_wall3_tuple(mats)
        for p_idx, (pi, pj) in enumerate(pairs):
            fixed = [mats[k] for k in range(t_len) if k not in (pi, pj)]
            sol = complete_pair_deg1_deg2_exact(fixed, max_null_enum=64)
            pv = int(sol["best_viol"]) if sol.get("consistent") else bv
            post_viols_all[i, p_idx] = min(bv, pv)
            y_drops[i, p_idx] = max(0.0, float(bv - pv))
    polish_label_sec = round(time.perf_counter() - t_pol0, 2)

    x_tr = torch.from_numpy(X_all[:n_dev]).to(device)
    yd_tr = torch.from_numpy(y_drops[:n_dev]).to(device)
    x_te = torch.from_numpy(X_all[n_dev:]).to(device)

    # Softmax target distribution over 66 pairs (ListNet ranking loss + scaled MSE!)
    def _rank_loss(logits: torch.Tensor, drops: torch.Tensor) -> torch.Tensor:
        target_p = F.softmax(drops * 0.5, dim=-1)
        kl = F.kl_div(F.log_softmax(logits, dim=-1), target_p, reduction="batchmean")
        mse = F.mse_loss(logits, drops / 10.0)
        return kl + 0.5 * mse

    # Train EigenBuddyV4.4 (Triton v4.10 FP32/Int64-Q16 + PhaseAttn)
    torch.manual_seed(7321)
    eb = EigenBuddyV4(
        in_dim=36, d_half=16, c_clean=0, hid_dim=64, out_dim=n_pairs,
        use_phase_attn=True, use_triton_v410=True, shear_bound=1.2, quant_scale=Q16,
        use_translation=True, shared_shear=True, dtype=torch.float32,
    ).to(device)
    opt_eb = torch.optim.AdamW(eb.parameters(), lr=6e-3, weight_decay=2e-4)
    ep_n = 120
    sch_eb = torch.optim.lr_scheduler.CosineAnnealingLR(opt_eb, T_max=ep_n, eta_min=2e-4)
    eb.train()
    for _ in range(ep_n):
        perm = torch.randperm(n_dev, device=device)
        for s in range(0, n_dev, 32):
            bi = perm[s : s + 32]
            opt_eb.zero_grad()
            w0 = _sample_q16_f64(len(bi), 32, rng, device, scale=4.0)
            res = eb.catalytic_2pass(w0, x_tr[bi], run_uncompute=False)
            loss = _rank_loss(res["logits"], yd_tr[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(eb.parameters(), 2.0)
            opt_eb.step()
        sch_eb.step()

    eb.eval()
    with torch.no_grad():
        w0_ood = _sample_q16_f64(n_test, 32, rng, device, scale=16.0)
        res_te = eb.catalytic_2pass(w0_ood, x_te, run_uncompute=True)
        eb_sc = res_te["logits"].cpu().numpy()
        s1, e1 = eb.exact_sha256_match(w0_ood, res_te["w_rec1"])
        s2, e2 = eb.exact_sha256_match(w0_ood, res_te["w_rec2"])

    # Train Capacity-Matched Irreversible GRU (FP32)
    torch.manual_seed(7322)
    gru = _MatchedGRU(in_dim=36, hid_dim=48, out_dim=n_pairs, dtype=torch.float32).to(device)
    opt_g = torch.optim.AdamW(gru.parameters(), lr=6e-3, weight_decay=2e-4)
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=ep_n, eta_min=2e-4)
    for _ in range(ep_n):
        perm = torch.randperm(n_dev, device=device)
        for s in range(0, n_dev, 32):
            bi = perm[s : s + 32]
            opt_g.zero_grad()
            _rank_loss(gru(x_tr[bi]), yd_tr[bi]).backward()
            torch.nn.utils.clip_grad_norm_(gru.parameters(), 2.0)
            opt_g.step()
        sch_g.step()
    gru.eval()
    with torch.no_grad():
        gru_sc = gru(x_te).cpu().numpy()

    eb_rank = np.argsort(-eb_sc, axis=-1, kind="mergesort")
    gru_rank = np.argsort(-gru_sc, axis=-1, kind="mergesort")
    rand_rank = np.array([rng.permutation(n_pairs) for _ in range(n_test)], dtype=np.int64)
    greedy_rank = np.array(
        [_greedy_1step_pair_ranking([int(x) & 0x1FFFFFF for x in basins_np[n_dev + i].tolist()]) for i in range(n_test)],
        dtype=np.int64,
    )

    te_drops = y_drops[n_dev:]
    te_post = post_viols_all[n_dev:]
    te_base = base_viols[n_dev:]
    oracle_best_drops = te_drops.max(axis=-1)
    oracle_min_post = int(te_post.min())

    def _eval_open_arm(name: str, rank_mat: np.ndarray) -> Dict[str, Any]:
        d3 = np.array([te_drops[i, rank_mat[i, :3]].max() for i in range(n_test)], dtype=np.float64)
        d5 = np.array([te_drops[i, rank_mat[i, :5]].max() for i in range(n_test)], dtype=np.float64)
        p5 = np.array([te_post[i, rank_mat[i, :5]].min() for i in range(n_test)], dtype=np.int32)
        denom = max(1e-6, float(oracle_best_drops.mean()))
        return {
            "arm": name,
            "mean_drop_k3": round(float(d3.mean()), 3),
            "mean_drop_k5": round(float(d5.mean()), 3),
            "oracle_fraction_k3": round(float(d3.mean()) / denom, 4),
            "oracle_fraction_k5": round(float(d5.mean()) / denom, 4),
            "best_nonbordered_t12_viol_k5": int(p5.min()),
            "mean_post_viol_k5": round(float(p5.mean()), 2),
        }

    arm_eb = _eval_open_arm("eigen_buddy_v44_triton", eb_rank)
    arm_gru = _eval_open_arm("capacity_matched_gru", gru_rank)
    arm_greedy = _eval_open_arm("catos_v49_1step_greedy", greedy_rank)
    arm_rand = _eval_open_arm("random_pair_budget", rand_rank)

    print(
        f"  [Part 3 Live Open Non-Bordered t=12 (66 pairs, 64 unseen, base_mean={te_base.mean():.1f}, oracle_drop={oracle_best_drops.mean():.2f}, oracle_min={oracle_min_post})] "
        f"EBv4.4 drop@5={arm_eb['mean_drop_k5']:.2f} ({arm_eb['oracle_fraction_k5']*100:.1f}% oracle, min={arm_eb['best_nonbordered_t12_viol_k5']}) | "
        f"GRU drop@5={arm_gru['mean_drop_k5']:.2f} ({arm_gru['oracle_fraction_k5']*100:.1f}%) | "
        f"Greedy drop@5={arm_greedy['mean_drop_k5']:.2f} ({arm_greedy['oracle_fraction_k5']*100:.1f}%) | "
        f"Rand drop@5={arm_rand['mean_drop_k5']:.2f} ({arm_rand['oracle_fraction_k5']*100:.1f}%)",
        flush=True,
    )

    return {
        "hunter_evals": hunter_evals,
        "polish_label_sec": polish_label_sec,
        "n_dev_basins": n_dev,
        "n_unseen_test_basins": n_test,
        "n_candidate_pairs": n_pairs,
        "test_base_viol_mean": round(float(te_base.mean()), 2),
        "test_base_viol_min": int(te_base.min()),
        "oracle_mean_best_drop": round(float(oracle_best_drops.mean()), 3),
        "oracle_min_post_viol": oracle_min_post,
        "eigen_buddy_v44": {
            "params": eb.count_params(),
            "ood16x_restore_err": max(e1, e2),
            "ood16x_sha256": min(s1, s2),
            **arm_eb,
        },
        "capacity_matched_gru": {"params": gru.count_params(), **arm_gru},
        "catos_v49_1step_greedy": arm_greedy,
        "random_pair_budget": arm_rand,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    t0 = time.perf_counter()
    dev, dev_meta = select_safe_device(prefer="auto", reserve_vram_mib=1536, max_vram_fraction=0.60)
    print(f"[Wave 73 EigenBuddyV4.4 Triton v4.10 + Live C-Wall 3 Frontier Strike] device={dev} meta={dev_meta}", flush=True)
    if dev.type != "cuda":
        raise RuntimeError("Wave 73 requires RTX 3060 CUDA + Triton 3.6")

    print("[Part 1] End-to-End Speedup: EigenBuddyV4.4 (Triton v4.10) vs Eager FP64 vs FP32 GRU...", flush=True)
    p1 = _run_part1_triton_v410_speedups(dev)

    print("[Part 2] Live C-Wall 3 Task A: 2-Matrix-Corrupted S14 Exact Witness Recovery (91 pairs, 33.5M verified)...", flush=True)
    p2 = _run_part2_corrupted_s14_pair_recovery(dev)

    print("[Part 3] Live C-Wall 3 Task B: Open Non-Bordered t=12 Frontier Pair-Jump A/B Race (66 pairs)...", flush=True)
    p3 = _run_part3_open_t12_nonbordered_pair_jumps(dev)

    all_passed = bool(
        p1["passed"]
        and p2["eigen_buddy_v44"]["ood16x_restore_err"] == 0.0
        and p3["eigen_buddy_v44"]["ood16x_restore_err"] == 0.0
        and p2["eigen_buddy_v44"]["live_recovery_rate_k5"] >= p2["random_pair_budget"]["live_recovery_rate_k5"] + 0.15
    )

    out = {
        "wave": "wave73_eigen_buddy_v44_triton_and_wall3_frontier",
        "research_gate": "diagnostic EigenBuddyV4.4 Triton v4.10 integration and live C-Wall 3 t*(5; F_2) multi-matrix pair-jump guidance; no C-Wall 0..4 crossing claimed",
        "device_meta": dev_meta,
        "all_passed": all_passed,
        "part1_triton_v410_speedups": p1,
        "part2_corrupted_s14_pair_recovery": p2,
        "part3_open_t12_nonbordered_pair_jumps": p3,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = THIS_DIR / "wave73_eigen_buddy_v44_triton_and_wall3_frontier_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[Wave 73] DONE all_passed={all_passed} total={out['total_elapsed_sec']}s -> {out_path.name}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
