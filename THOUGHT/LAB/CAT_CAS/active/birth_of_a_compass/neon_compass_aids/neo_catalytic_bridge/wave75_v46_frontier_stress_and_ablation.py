#!/usr/bin/env python3
"""wave75_v46_frontier_stress_and_ablation.py - Live Frontier Stress-Test & Controlled V4.5 vs V4.6 A/B.

FRAME: exploration
CARRIER: catalytic_tape

Tests EigenBuddyV4.5 vs EigenBuddyV4.6 (`unitary_cayley` exact U(d) 4-bmm 3-shear block,
`use_fused_ctrl` zero-loop cuDNN nn.GRU clean control, cached ops + `(2*B)` `batch_2pass` fusion,
and 2-round edge-gated reversible message passing + complement-aware pair/triple scoring) on TWO
real open Lab frontiers with zero duplicate CatOS kernel edits:

  Part 1 (C-Wall 2 `coupled_2tape_nonoblivious` from `core_wall2_harness.py`):
    - Long-horizon rollout norm & gradient stability at T = 8, 16, 32, 64 (V4.5 explosion vs V4.6 isometry).
    - Honest 15-run median/IQR RTX 3060 latency race: V4.5 vs V4.6-SL vs V4.6-Unitary vs matched cuDNN GRU.
    - Live non-oblivious 2-tape S_5 learning (T=8 and T=16, 2 seeds) + nested depth-2 `with tape.branch()`.

  Part 2 (Live CatOS v4.11 `viol <= 12` Open C-Wall 3 SAT-Valley Paired Basins):
    - Disjoint Seed-A (train) and Seed-B (unseen test) harvesting via read-only `wall3_turbo_v411_ptx.py`
      with strict 12-unique-matrix & `m_a != m_b` duplicate-pair guard (zero synthetic UNSAT floor!).
    - Exact factored TR x BL pair-completion oracle across all C(12, 2) = 66 unordered pairs per basin
      (verified on S14 7/7 positive control).
    - Controlled A/B on unseen Seed-B improving basins: V4.5 vs V4.6 vs capacity-matched DeepSets+PairMLP
      vs strongest simple heuristic (1-Step Greedy) vs Random-K, measuring real post-polish violation drop,
      exact S_12 permutation equivariance, and literal 0.0 16x OOD Q16 SHA-256 restoration!

  Part 3 (Cross-Orbit GL_5(F_2) x GL_5(F_2) S14 Speed & Accuracy A/B):
    - Same-protocol controlled comparison of V4.5 vs V4.6 vs DeepSets+PairMLP on 640 unique GL_5-conjugated
      unseen S14 witnesses (verifying speed closure + accuracy + 0.0 Q16 restore).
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
from core_wall2_harness import S5  # noqa: E402
from wall3_det5_triton_hunter import make_s14_witness, minor5_words_fast_py  # noqa: E402
from wall3_det5_turbo_v2 import verify_all_33m_m5_f2_bilinear_gpu  # noqa: E402
from wall3_frontier_strike2_explorer import _replica_exchange_per_family  # noqa: E402
from wall3_frontier_strike3_enhanced import _build_21bit_rank_pools, _make_paired_tr_bl_seed  # noqa: E402
from wall3_turbo_v411_ptx import run_gpu_paired_ptx_v411_round  # noqa: E402


MASK_21 = 0x73FFFF
TL_MASK = 0x0001CE7
TR_MASK = 0x0006318
BL_MASK = 0x0738000
TR_BL_MASK = MASK_21 ^ TL_MASK
TR_W1_MASK = (0x1EC << 0) | (0x1EC << 10) | (0x1EC << 40)
BL_W1_MASK = (0x13 << 20) | (0x13 << 30)
BL_W2_MASK = (0x13 << 0) | (0x13 << 10) | (0x13 << 20) | (0x13 << 30)
TR25 = [((k & 3) << 3) | (((k >> 2) & 3) << 8) | (((k >> 4) & 3) << 13) for k in range(64)]
BL25 = [((k & 7) << 15) | (((k >> 3) & 7) << 20) for k in range(64)]
TL_BITS = [5 * r + c for r in range(3) for c in range(3)]


# ---------------------------------------------------------------------------
# Helpers: Timing, F_2 Matrix Algebra, & Baseline Architectures
# ---------------------------------------------------------------------------

def _bench_median_iqr_ms(fn, device: torch.device, warmup: int = 5, repeats: int = 15) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    times: List[float] = []
    for _ in range(repeats):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize(device)
        times.append(float(ev0.elapsed_time(ev1)))
    s = sorted(times)
    q1 = s[len(s) // 4]
    q3 = s[(3 * len(s)) // 4]
    return {
        "median_ms": round(float(statistics.median(s)), 3),
        "iqr_ms": round(float(q3 - q1), 3),
        "min_ms": round(float(s[0]), 3),
    }


def _f2_rank5(m: int) -> int:
    rows = [(m >> (5 * r)) & 31 for r in range(5)]
    rk = 0
    for c in range(5):
        piv = -1
        for r in range(rk, 5):
            if (rows[r] >> c) & 1:
                piv = r
                break
        if piv < 0:
            continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        for r in range(rk + 1, 5):
            if (rows[r] >> c) & 1:
                rows[r] ^= rows[rk]
        rk += 1
    return rk


def _f2_mul5(a: int, b: int) -> int:
    rb = [(b >> (5 * r)) & 31 for r in range(5)]
    out = 0
    for r in range(5):
        ar = (a >> (5 * r)) & 31
        v = 0
        for k in range(5):
            if (ar >> k) & 1:
                v ^= rb[k]
        out |= v << (5 * r)
    return out


def _rand_gl5(rng: random.Random) -> int:
    while True:
        m = rng.randrange(1, 1 << 25)
        if _f2_rank5(m) == 5:
            return m


def _f2_words_viol(syn: Sequence[int]) -> int:
    s0, s1, s2, s3, s4 = syn
    return (
        ((s0 & 1) ^ 1)
        + ((s0 >> 1) & 0x1FFFFFF).bit_count()
        + ((s0 >> 26) & 0x1FFFFFF).bit_count()
        + s1.bit_count()
        + s2.bit_count()
        + s3.bit_count()
        + s4.bit_count()
    )


class CapacityMatchedGRU(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, n_layers: int = 2) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hid_dim, num_layers=n_layers, batch_first=True)
        self.head = nn.Linear(hid_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(x)
        return self.head(y[:, -1, :])

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class IrreversibleDeepSetsPairMLP(nn.Module):
    """Capacity-matched irreversible S_N-equivariant DeepSets + Pair/Complement MLP baseline."""

    def __init__(self, node_dim: int, pair_dim: int, hid_dim: int = 64, emb_dim: int = 32) -> None:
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
        bsz, n_nodes, _ = x_set.shape
        pf = 0.5 * (pair_feats + pair_feats.transpose(1, 2))
        mask = (~torch.eye(n_nodes, dtype=torch.bool, device=x_set.device)).view(1, n_nodes, n_nodes, 1)
        e_mean = (pf * mask.to(dtype=x_set.dtype)).sum(dim=2) / float(max(1, n_nodes - 1))
        e_max = pf.masked_fill(~mask, -1e9).max(dim=2).values
        g_mean = x_set.mean(dim=1, keepdim=True).expand_as(x_set)
        g_max = x_set.max(dim=1, keepdim=True).values.expand_as(x_set)
        h = self.enc1(torch.cat([x_set, g_mean, g_max, e_mean, e_max], dim=-1))
        h = h + self.enc2(torch.cat([x_set, h, h.mean(dim=1, keepdim=True).expand_as(h)], dim=-1))

        pairs = [(i, j) for i in range(n_nodes) for j in range(i + 1, n_nodes)]
        ii = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=x_set.device)
        jj = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=x_set.device)
        hi, hj = h[:, ii, :], h[:, jj, :]
        c_ij = (h.sum(dim=1, keepdim=True) - hi - hj) / float(max(1, n_nodes - 2))
        pf_ij = pf[:, ii, jj, :]
        logits = self.pair_mlp(torch.cat([hi + hj, (hi - hj).abs(), hi * hj, c_ij, pf_ij], dim=-1)).squeeze(-1)
        return logits, pairs

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# PART 1: C-Wall 2 `coupled_2tape_nonoblivious` Stability, Speed, & Learning
# ---------------------------------------------------------------------------

def _gen_coupled_2tape_dataset(
    n_samples: int, w: int, steps: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    xs = np.zeros((n_samples, steps, 8), dtype=np.float32)
    ys = np.zeros((n_samples,), dtype=np.int64)
    for n in range(n_samples):
        t0 = [rng.randint(0, 1) for _ in range(w)]
        t1 = [rng.randint(0, 1) for _ in range(w)]
        h0, h1 = 0, w - 1
        d0, d1 = 1, -1
        q = S5.id_elem
        last_mv = 0
        for st in range(steps):
            b0, b1 = t0[h0], t1[h1]
            xs[n, st, 0] = float(b0)
            xs[n, st, 1] = float(b1)
            xs[n, st, 2] = float(b0 ^ b1)
            xs[n, st, 3] = float(h0) / float(max(1, w - 1))
            xs[n, st, 4] = float(h1) / float(max(1, w - 1))
            xs[n, st, 5] = float(d0)
            xs[n, st, 6] = float(d1)
            xs[n, st, 7] = float(st % max(2, w // 2) == 0)
            q1, w0 = S5.step_lr(q, b0 ^ b1)
            q2, w1 = S5.step_rl(q1, b1 ^ w0)
            t0[h0], t1[h1] = w0, w1
            q = q2
            if (q & 7) == 3 and (st % max(2, w // 2) == 0):
                d0 = -d0
            if ((q >> 2) & 7) == 5 and (st % max(2, w // 2) == 1):
                d1 = -d1
            mv0 = d0 if (w0 ^ (q & 1) ^ 1) else 0
            mv1 = d1 if (w1 ^ ((q >> 1) & 1) ^ 1) else 0
            last_mv = (1 if mv0 != 0 else 0) + 2 * (1 if mv1 != 0 else 0)
            nh0 = h0 + mv0
            if nh0 < 0 or nh0 >= w:
                d0 = -d0
                nh0 = max(0, min(w - 1, h0 + d0))
            nh1 = h1 + mv1
            if nh1 < 0 or nh1 >= w:
                d1 = -d1
                nh1 = max(0, min(w - 1, h1 + d1))
            h0, h1 = nh0, nh1
        ys[n] = last_mv
    return torch.from_numpy(xs), torch.from_numpy(ys)


def run_part1_wall2_coupled2tape(device: torch.device) -> Dict[str, Any]:
    print("[Part 1] C-Wall 2 coupled_2tape_nonoblivious stability, speed, & learning...", flush=True)
    torch.manual_seed(7510)
    # 1A. Long-horizon gradient & norm stability T = 8, 16, 32, 64 (L=2, d_half=16, c_clean=8)
    m45 = EigenBuddyV4(
        in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=4, n_layers=2,
        use_phase_attn=True, use_triton_v410=True, unitary_cayley=False,
        use_fused_ctrl=False, quant_scale=Q16_SCALE, dtype=torch.float32,
    ).to(device)
    m46_sl = EigenBuddyV4(
        in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=4, n_layers=2,
        use_phase_attn=True, use_triton_v410=True, unitary_cayley=False,
        use_fused_ctrl=True, quant_scale=Q16_SCALE, dtype=torch.float32,
    ).to(device)
    m46_u = EigenBuddyV4(
        in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=4, n_layers=2,
        use_phase_attn=True, use_triton_v410=True, unitary_cayley=True,
        use_fused_ctrl=True, quant_scale=Q16_SCALE, dtype=torch.float32,
    ).to(device)
    gru_m = CapacityMatchedGRU(in_dim=8, hid_dim=64, out_dim=4, n_layers=2).to(device)

    stability: Dict[str, Any] = {}
    for t_len in (8, 16, 32, 64):
        x = torch.randn(32, t_len, 8, dtype=torch.float32, device=device)
        w0 = torch.round(torch.randn(32, 32, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
        rec_t: Dict[str, Any] = {}
        for label, mdl, b2p in [("v45_sl", m45, False), ("v46_unitary", m46_u, True)]:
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

    # 1B. Honest 15-run median/IQR training step latency at B=64, T=32, L=2, c_clean=8
    xb = torch.randn(64, 32, 8, dtype=torch.float32, device=device)
    wb = torch.round(torch.randn(64, 32, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
    lat: Dict[str, Any] = {}
    lat["v45_train_no_uncomp"] = _bench_median_iqr_ms(
        lambda: (m45.zero_grad(set_to_none=True), m45.catalytic_2pass(wb, xb, run_uncompute=False)["logits"].pow(2).mean().backward()),
        device,
    )
    lat["v45_full_with_uncomp"] = _bench_median_iqr_ms(
        lambda: (m45.zero_grad(set_to_none=True), m45.catalytic_2pass(wb, xb, run_uncompute=True)["logits"].pow(2).mean().backward()),
        device,
    )
    lat["v46_sl_fused_b2p_train"] = _bench_median_iqr_ms(
        lambda: (m46_sl.zero_grad(set_to_none=True), m46_sl.catalytic_2pass(wb, xb, run_uncompute=False, batch_2pass=True)["logits"].pow(2).mean().backward()),
        device,
    )
    lat["v46_sl_fused_with_uncomp"] = _bench_median_iqr_ms(
        lambda: (m46_sl.zero_grad(set_to_none=True), m46_sl.catalytic_2pass(wb, xb, run_uncompute=True)["logits"].pow(2).mean().backward()),
        device,
    )
    lat["v46_unitary_b2p_train"] = _bench_median_iqr_ms(
        lambda: (m46_u.zero_grad(set_to_none=True), m46_u.catalytic_2pass(wb, xb, run_uncompute=False, batch_2pass=True)["logits"].pow(2).mean().backward()),
        device,
    )
    lat["v46_unitary_with_uncomp"] = _bench_median_iqr_ms(
        lambda: (m46_u.zero_grad(set_to_none=True), m46_u.catalytic_2pass(wb, xb, run_uncompute=True)["logits"].pow(2).mean().backward()),
        device,
    )
    lat["matched_cudnn_gru_train"] = _bench_median_iqr_ms(
        lambda: (gru_m.zero_grad(set_to_none=True), gru_m(xb).pow(2).mean().backward()),
        device,
    )
    speedups = {
        "v46_sl_vs_v45_train_x": round(lat["v45_train_no_uncomp"]["median_ms"] / max(1e-6, lat["v46_sl_fused_b2p_train"]["median_ms"]), 2),
        "v46_unitary_vs_v45_train_x": round(lat["v45_train_no_uncomp"]["median_ms"] / max(1e-6, lat["v46_unitary_b2p_train"]["median_ms"]), 2),
        "v46_unitary_vs_v45_uncomp_x": round(lat["v45_full_with_uncomp"]["median_ms"] / max(1e-6, lat["v46_unitary_with_uncomp"]["median_ms"]), 2),
        "v46_sl_vs_gru_ratio": round(lat["v46_sl_fused_b2p_train"]["median_ms"] / max(1e-6, lat["matched_cudnn_gru_train"]["median_ms"]), 2),
        "v46_unitary_vs_gru_ratio": round(lat["v46_unitary_b2p_train"]["median_ms"] / max(1e-6, lat["matched_cudnn_gru_train"]["median_ms"]), 2),
    }

    # Exact 32x OOD Q16 SHA-256 restore + orthogonality check on m46_u
    w_ood = torch.round(torch.randn(16, 32, dtype=torch.float64, device=device) * 32.0 * Q16_SCALE) / Q16_SCALE
    with torch.no_grad():
        r_ood = m46_u.catalytic_2pass(w_ood, xb[:16], run_uncompute=True)
        s1, e1 = m46_u.exact_sha256_match(w_ood, r_ood["w_rec1"])
        s2, e2 = m46_u.exact_sha256_match(w_ood, r_ood["w_rec2"])
        u_chk, _ = m46_u.build_conditioning_seq(xb[:8])
        mats_chk = m46_u.blocks[0].batched_matrices(u_chk[:, 0, :])
        orth_err = float((torch.bmm(mats_chk.transpose(1, 2), mats_chk) - torch.eye(32, device=device).unsqueeze(0)).abs().max().item())

    # 1C. Live non-oblivious coupled_2tape_nonoblivious learning (T=8 and T=16, 2 seeds!)
    learning: Dict[str, Any] = {}
    for t_len, epochs in [(8, 22), (16, 25)]:
        xtr, ytr = _gen_coupled_2tape_dataset(2048, w=8, steps=t_len, seed=7510 + t_len)
        xte, yte = _gen_coupled_2tape_dataset(512, w=8, steps=t_len, seed=8510 + t_len)
        xtr_g, ytr_g = xtr.to(device), ytr.to(device)
        xte_g, yte_g = xte.to(device), yte.to(device)

        per_model: Dict[str, Any] = {}
        configs = [
            ("v45_sl_cc8", lambda: EigenBuddyV4(
                in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=4, n_layers=2,
                use_phase_attn=True, use_triton_v410=True, unitary_cayley=False,
                use_fused_ctrl=False, quant_scale=Q16_SCALE, dtype=torch.float32,
            )),
            ("v46_sl_fused_cc8", lambda: EigenBuddyV4(
                in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=4, n_layers=2,
                use_phase_attn=True, use_triton_v410=True, unitary_cayley=False,
                use_fused_ctrl=True, quant_scale=Q16_SCALE, dtype=torch.float32,
            )),
            ("v46_unitary_cc8", lambda: EigenBuddyV4(
                in_dim=8, d_half=16, c_clean=8, hid_dim=48, out_dim=4, n_layers=2,
                use_phase_attn=True, use_triton_v410=True, unitary_cayley=True,
                use_fused_ctrl=True, quant_scale=Q16_SCALE, dtype=torch.float32,
            )),
            ("matched_cudnn_gru", lambda: CapacityMatchedGRU(in_dim=8, hid_dim=64, out_dim=4, n_layers=2)),
        ]
        for cname, ctor in configs:
            accs: List[float] = []
            times_s: List[float] = []
            rest_errs: List[float] = []
            n_p = 0
            for sd in (0, 1):
                torch.manual_seed(7520 + 100 * sd + t_len)
                mdl = ctor().to(device)
                n_p = mdl.count_params()
                opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-4)
                t0 = time.perf_counter()
                is_eb = isinstance(mdl, EigenBuddyV4)
                use_b2p = cname.startswith("v46_")
                for _ in range(epochs):
                    perm = torch.randperm(len(xtr_g), device=device)
                    for i in range(0, len(xtr_g), 64):
                        idx = perm[i : i + 64]
                        bx, by = xtr_g[idx], ytr_g[idx]
                        opt.zero_grad(set_to_none=True)
                        if is_eb:
                            bw = torch.round(torch.randn(len(idx), 32, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
                            out = mdl.catalytic_2pass(bw, bx, run_uncompute=False, batch_2pass=use_b2p)
                            logits = out["logits"]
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
                        wte = torch.round(torch.randn(len(xte_g), 32, dtype=torch.float64, device=device) * 8.0 * Q16_SCALE) / Q16_SCALE
                        ote = mdl.catalytic_2pass(wte, xte_g, run_uncompute=True)
                        pred = ote["logits"].argmax(dim=-1)
                        rest_errs.append(float((wte - ote["w_rec2"]).abs().max().item()))
                    else:
                        pred = mdl(xte_g).argmax(dim=-1)
                        rest_errs.append(-1.0)
                    accs.append(float((pred == yte_g).float().mean().item()))
            per_model[cname] = {
                "params": n_p,
                "acc_mean": round(float(statistics.mean(accs)), 4),
                "acc_seeds": [round(a, 4) for a in accs],
                "train_sec_mean": round(float(statistics.mean(times_s)), 2),
                "max_restore_err": max(rest_errs) if rest_errs[0] >= 0.0 else None,
            }
        learning[f"T={t_len}"] = per_model

    # Nested depth-2 `with tape.branch()` lookahead on V4.6 unitary (c_clean=0 for exact semigroup parity!)
    m_br = EigenBuddyV4(
        in_dim=8, d_half=16, c_clean=0, hid_dim=32, out_dim=4, n_layers=2,
        use_phase_attn=True, use_triton_v410=True, unitary_cayley=True,
        quant_scale=Q16_SCALE, dtype=torch.float32,
    ).to(device)
    m_br.eval()
    w_br = torch.round(torch.randn(1, 32, dtype=torch.float64, device=device) * 16.0 * Q16_SCALE) / Q16_SCALE
    x_br = xte_g[:1, :8, :]
    n_br_ok = 0
    with m_br.borrow_tape(w_br.clone(), verify_sha=True, restore_on_exit=True) as tape:
        for b1 in range(4):
            with tape.branch(x_br[:, :4, :] + 0.1 * b1):
                for b2 in range(4):
                    with tape.branch(x_br[:, 4:8, :] - 0.1 * b2):
                        n_br_ok += 1
        br_tel = tape.telemetry()
    br_err = float((w_br - tape.w_live).abs().max().item())

    return {
        "params": {
            "v45_sl": m45.count_params(),
            "v46_sl_fused": m46_sl.count_params(),
            "v46_unitary": m46_u.count_params(),
            "matched_cudnn_gru": gru_m.count_params(),
        },
        "long_horizon_stability": stability,
        "latency_B64_T32_L2_cc8": lat,
        "speedups": speedups,
        "v46_unitary_orth_err": round(orth_err, 8),
        "v46_unitary_ood32x_restore_err": max(e1, e2),
        "v46_unitary_ood32x_sha256": min(s1, s2),
        "coupled_2tape_learning": learning,
        "nested_branch_lookahead": {
            "leaf_branches": n_br_ok,
            "max_depth": br_tel["max_depth_reached"],
            "restore_err": br_err,
            "sha256_verified": br_tel["sha256_verified"],
        },
    }


# ---------------------------------------------------------------------------
# PART 2: Live CatOS v4.11 `viol <= 12` Open C-Wall 3 SAT-Valley Paired Basins
# ---------------------------------------------------------------------------

def _exact_pair_completion_drop(
    tup: Sequence[int],
    words: Sequence[Tuple[int, ...]],
    tot: Sequence[int],
    v0: int,
    i: int,
    j: int,
    tl_1bit: bool = True,
) -> Tuple[bool, int, int]:
    """Exact factored TR x BL pair-completion oracle with strict 12-unique-matrix guard.

    Returns `(is_sat_trbl, best_drop, best_new_viol)`.
    """
    syn = [tot[k] ^ words[i][k] ^ words[j][k] for k in range(5)]
    d25 = (syn[0] >> 1) & 0x1FFFFFF
    if d25 == 0:
        return False, 0, v0
    tr_cands = [
        TR25[k]
        for k in range(1, 64)
        if (minor5_words_fast_py(d25 | TR25[k])[1] & TR_W1_MASK) == (syn[1] & TR_W1_MASK)
    ]
    if not tr_cands:
        return False, 0, v0
    bl_cands = []
    for k in range(1, 64):
        wk = minor5_words_fast_py(d25 | BL25[k])
        if (wk[1] & BL_W1_MASK) == (syn[1] & BL_W1_MASK) and (wk[2] & BL_W2_MASK) == (syn[2] & BL_W2_MASK):
            bl_cands.append(BL25[k])
    if not bl_cands:
        return False, 0, v0

    rem_set = {tup[m] for m in range(len(tup)) if m != i and m != j}
    tl_base_i = tup[i] & TL_MASK
    tl_base_j = tup[j] & TL_MASK
    tl_seeds = [tl_base_i]
    if tl_base_j != tl_base_i:
        tl_seeds.append(tl_base_j)
    if tl_1bit:
        for b in TL_BITS:
            tl_seeds.append(tl_base_i ^ (1 << b))

    best_v = v0
    for tr_v in tr_cands[:4]:
        for bl_v in bl_cands[:4]:
            side = tr_v | bl_v
            for tl_s in tl_seeds:
                m1 = tl_s | side
                m2 = m1 ^ d25
                if m1 == m2 or m1 in rem_set or m2 in rem_set:
                    continue
                if (m1 & ~MASK_21) != 0 or (m2 & ~MASK_21) != 0:
                    continue
                w1 = minor5_words_fast_py(m1)
                w2 = minor5_words_fast_py(m2)
                ns0 = syn[0] ^ w1[0] ^ w2[0]
                if (ns0 & 1) != 1:
                    continue
                nv = (
                    ((ns0 >> 1) & 0x1FFFFFF).bit_count()
                    + ((ns0 >> 26) & 0x1FFFFFF).bit_count()
                    + (syn[1] ^ w1[1] ^ w2[1]).bit_count()
                    + (syn[2] ^ w1[2] ^ w2[2]).bit_count()
                    + (syn[3] ^ w1[3] ^ w2[3]).bit_count()
                    + (syn[4] ^ w1[4] ^ w2[4]).bit_count()
                )
                if nv < best_v:
                    best_v = nv
    return True, max(0, v0 - best_v), best_v


def _harvest_live_t12_basins(
    device: torch.device,
    seed: int,
    n_chains: int = 8192,
    n_rounds: int = 24,
    max_viol: int = 12,
    max_basins: int = 420,
    exclude_keys: set | None = None,
) -> List[Tuple[int, List[int]]]:
    rng = np.random.default_rng(seed)
    r5_21, _ = _build_21bit_rank_pools(rng, n_each=1024)
    seeds = _make_paired_tr_bl_seed(12, n_chains, rng, r5_21)
    ch = torch.from_numpy(seeds.T.copy()).to(device)
    bc = ch.clone()
    bv = torch.full((n_chains,), 255, dtype=torch.int32, device=device)
    betas = torch.logspace(math.log10(0.05), math.log10(5.5), n_chains // 4, device=device, dtype=torch.float32).repeat(4).contiguous()
    rng_t = ((torch.arange(1, n_chains + 1, dtype=torch.int64, device=device) + seed * 131071) * 2654435761 % (1 << 31)).to(torch.int32)
    for r in range(n_rounds):
        ho = run_gpu_paired_ptx_v411_round(ch, bc, bv, betas, rng_t, n_steps=4096, min_det1=5, anti_subdim=True)
        _replica_exchange_per_family(ch, ho["cur_syn"], ho["cur_viol"], betas, 4, n_chains // 4, r)
    bv_np = bv.cpu().numpy()
    bc_np = bc.cpu().numpy().T
    seen = set(exclude_keys) if exclude_keys is not None else set()
    out: List[Tuple[int, List[int]]] = []
    # Mix across viol 5..12 evenly (shuffled within low-viol pool) for diverse improving basins!
    idxs = np.where(bv_np <= max_viol)[0]
    rng.shuffle(idxs)
    for i in idxs:
        row = [int(x) for x in bc_np[i]]
        if len(set(row)) < 12:
            continue
        key = tuple(sorted(row))
        if key in seen:
            continue
        seen.add(key)
        # Recompute exact violation to avoid any drift
        words = [minor5_words_fast_py(m) for m in row]
        tot = [0, 0, 0, 0, 0]
        for w in words:
            for k in range(5):
                tot[k] ^= w[k]
        v_exact = _f2_words_viol(tot)
        if v_exact <= max_viol and (tot[0] & 1) == 1:
            out.append((v_exact, row))
            if len(out) >= max_basins:
                break
    return out


def _extract_t12_equivariant_features(
    tup: Sequence[int],
    words: Sequence[Tuple[int, ...]],
    tot: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly S_N-equivariant node (N, 12) + symmetric pair (N, N, 8) features + 1-step greedy score."""
    n = len(tup)
    s0_d1 = (tot[0] >> 1) & 0x1FFFFFF
    s0_d4 = (tot[0] >> 26) & 0x1FFFFFF
    node_f = np.zeros((n, 12), dtype=np.float32)
    for i, (m, w) in enumerate(zip(tup, words)):
        w_d1 = (w[0] >> 1) & 0x1FFFFFF
        w_d4 = (w[0] >> 26) & 0x1FFFFFF
        row_or = sum(1 for r in range(5) if ((m >> (5 * r)) & 31) != 0)
        col_or = sum(1 for c in range(5) if any(((m >> (5 * r + c)) & 1) for r in range(5)))
        node_f[i] = [
            m.bit_count() / 21.0,
            _f2_rank5(m) / 5.0,
            float(w[0] & 1),
            (w_d1 & s0_d1).bit_count() / 25.0,
            ((w[1] & tot[1]).bit_count() + (w[2] & tot[2]).bit_count()) / 100.0,
            ((w[3] & tot[3]).bit_count() + (w[4] & tot[4]).bit_count()) / 100.0,
            (w_d4 & s0_d4).bit_count() / 25.0,
            (m & TL_MASK).bit_count() / 9.0,
            (m & TR_MASK).bit_count() / 6.0,
            (m & BL_MASK).bit_count() / 6.0,
            row_or / 5.0,
            col_or / 5.0,
        ]

    pair_f = np.zeros((n, n, 8), dtype=np.float32)
    greedy_scores: List[float] = []
    v0 = _f2_words_viol(tot)
    for i in range(n):
        for j in range(i + 1, n):
            dx = tup[i] ^ tup[j]
            tr_eq = float((dx & TR_MASK) == 0)
            bl_eq = float((dx & BL_MASK) == 0)
            trbl_eq = float((dx & TR_BL_MASK) == 0)
            # Syndrome after removing pair (i, j)
            syn = [tot[k] ^ words[i][k] ^ words[j][k] for k in range(5)]
            v_rem = _f2_words_viol(syn)
            p_d1 = ((syn[0] >> 1) & 0x1FFFFFF).bit_count()
            p_d2 = syn[1].bit_count() + syn[2].bit_count()
            p_d3 = syn[3].bit_count() + syn[4].bit_count()
            p_d4 = ((syn[0] >> 26) & 0x1FFFFFF).bit_count()
            feat = np.array([
                dx.bit_count() / 21.0,
                tr_eq,
                bl_eq,
                trbl_eq,
                p_d1 / 25.0,
                p_d2 / 100.0,
                p_d3 / 100.0,
                (v0 - v_rem) / 25.0,
            ], dtype=np.float32)
            pair_f[i, j] = feat
            pair_f[j, i] = feat
            # Strongest simple heuristic: prefer exact (TR,BL)-paired slots + small deg-1/deg-2 residual
            greedy_scores.append(2.0 * trbl_eq + 0.5 * (tr_eq + bl_eq) - 0.1 * p_d1 - 0.02 * p_d2 - 0.01 * p_d4)
    return node_f, pair_f, np.asarray(greedy_scores, dtype=np.float32)


def _label_basin_pool(
    basins: List[Tuple[int, List[int]]],
    perm_seed: int,
) -> Dict[str, Any]:
    rng = random.Random(perm_seed)
    xs_list, pf_list, drop_list, sat_list, greedy_list, v0_list = [], [], [], [], [], []
    n_pairs_tot = 0
    n_sat_tot = 0
    n_imp_tot = 0
    best_new_viol = 999
    for v0, raw_tup in basins:
        # Random S_12 permutation so slot indices carry ZERO leakage!
        tup = list(raw_tup)
        rng.shuffle(tup)
        words = [minor5_words_fast_py(m) for m in tup]
        tot = [0, 0, 0, 0, 0]
        for w in words:
            for k in range(5):
                tot[k] ^= w[k]
        nf, pf, gsc = _extract_t12_equivariant_features(tup, words, tot)
        drops = np.zeros((66,), dtype=np.float32)
        sats = np.zeros((66,), dtype=np.float32)
        p_idx = 0
        for i in range(12):
            for j in range(i + 1, 12):
                is_sat, drp, bv = _exact_pair_completion_drop(tup, words, tot, v0, i, j, tl_1bit=True)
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


def _eval_pair_ranker_on_live_basins(
    scores: np.ndarray,
    drops: np.ndarray,
    sats: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate ranking quality on unseen live basins (focusing on improving basins + overall SAT precision)."""
    imp_mask = drops.max(axis=1) > 0.0
    n_imp_b = int(imp_mask.sum())
    top1_imp, top3_imp, top5_imp = [], [], []
    drop_k1, drop_k3, drop_k5, oracle_drop = [], [], [], []
    top1_sat = []
    for b in range(scores.shape[0]):
        order = np.argsort(-scores[b])
        top1_sat.append(float(sats[b, order[0]] > 0.5))
        if imp_mask[b]:
            top1_imp.append(float(drops[b, order[0]] > 0.0))
            top3_imp.append(float(drops[b, order[:3]].max() > 0.0))
            top5_imp.append(float(drops[b, order[:5]].max() > 0.0))
            drop_k1.append(float(drops[b, order[0]]))
            drop_k3.append(float(drops[b, order[:3]].max()))
            drop_k5.append(float(drops[b, order[:5]].max()))
            oracle_drop.append(float(drops[b].max()))
    return {
        "n_improving_basins": n_imp_b,
        "top1_improving_hit": round(float(np.mean(top1_imp)) if top1_imp else 0.0, 4),
        "top3_improving_hit": round(float(np.mean(top3_imp)) if top3_imp else 0.0, 4),
        "top5_improving_hit": round(float(np.mean(top5_imp)) if top5_imp else 0.0, 4),
        "mean_drop_k1": round(float(np.mean(drop_k1)) if drop_k1 else 0.0, 4),
        "mean_drop_k3": round(float(np.mean(drop_k3)) if drop_k3 else 0.0, 4),
        "mean_drop_k5": round(float(np.mean(drop_k5)) if drop_k5 else 0.0, 4),
        "oracle_mean_drop": round(float(np.mean(oracle_drop)) if oracle_drop else 0.0, 4),
        "all_basins_top1_sat_rate": round(float(np.mean(top1_sat)) if top1_sat else 0.0, 4),
    }


def run_part2_live_cwall3_sat_valleys(device: torch.device) -> Dict[str, Any]:
    print("[Part 2] Live CatOS v4.11 viol<=12 C-Wall 3 SAT-valley paired basins...", flush=True)
    # Positive control: exact pair completion oracle MUST recover 7/7 wiped S14 pairs!
    s14 = make_s14_witness()
    rng_pc = random.Random(7500)
    pc_ok = 0
    for p in range(7):
        tup = list(s14)
        side = rng_pc.randrange(1, 1 << 25) & TR_BL_MASK
        tup[2 * p] = (tup[2 * p] & TL_MASK) | side
        tup[2 * p + 1] = (tup[2 * p + 1] & TL_MASK) | side
        words = [minor5_words_fast_py(m) for m in tup]
        tot = [0, 0, 0, 0, 0]
        for w in words:
            for k in range(5):
                tot[k] ^= w[k]
        v0 = _f2_words_viol(tot)
        is_sat, _, bv = _exact_pair_completion_drop(tup, words, tot, v0, 2 * p, 2 * p + 1, tl_1bit=False)
        if is_sat and bv == 0:
            pc_ok += 1
    assert pc_ok == 7, f"S14 positive control failed: {pc_ok}/7"

    # Harvest strictly disjoint Seed-A (train) and Seed-B (unseen test) live viol<=12 basins!
    t_h0 = time.perf_counter()
    train_basins = _harvest_live_t12_basins(device, seed=75101, n_chains=8192, n_rounds=24, max_viol=12, max_basins=360)
    train_keys = {tuple(sorted(row)) for _, row in train_basins}
    test_basins = _harvest_live_t12_basins(
        device, seed=75202, n_chains=8192, n_rounds=24, max_viol=12, max_basins=180, exclude_keys=train_keys
    )
    harvest_sec = time.perf_counter() - t_h0

    t_l0 = time.perf_counter()
    tr = _label_basin_pool(train_basins, perm_seed=75301)
    te = _label_basin_pool(test_basins, perm_seed=75402)
    label_sec = time.perf_counter() - t_l0
    print(
        f"  Harvested {tr['n_basins']} train ({tr['n_basins_with_imp']} imp) + "
        f"{te['n_basins']} test ({te['n_basins_with_imp']} imp) in {harvest_sec:.1f}s + {label_sec:.1f}s label",
        flush=True,
    )

    # Soft multi-target supervision: reward strict improving pairs strongly + SAT pairs mildly
    y_tr = ((tr["drops"] > 0.0).float() * (1.0 + tr["drops"]) + 0.15 * tr["sats"]).to(device)
    y_tr_prob = y_tr / y_tr.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    has_sig_tr = (y_tr.sum(dim=-1) > 0.0)
    xtr_g, pftr_g = tr["x"].to(device)[has_sig_tr], tr["pf"].to(device)[has_sig_tr]
    ytr_g = y_tr_prob[has_sig_tr]
    xte_g, pfte_g = te["x"].to(device), te["pf"].to(device)
    drops_te_np = te["drops"].numpy()
    sats_te_np = te["sats"].numpy()

    results: Dict[str, Any] = {}
    # Simple baselines: Heuristic & Random-K
    results["simple_heuristic_trbl_syndrome"] = _eval_pair_ranker_on_live_basins(te["greedy"].numpy(), drops_te_np, sats_te_np)
    rng_rnd = np.random.default_rng(7555)
    rnd_scores = rng_rnd.random((te["n_basins"], 66), dtype=np.float32)
    results["random_uniform"] = _eval_pair_ranker_on_live_basins(rnd_scores, drops_te_np, sats_te_np)

    # Neural rankers: V4.5 vs V4.6 (2-round MP + complement_ctx + unitary_cayley + batch_2pass) vs DeepSets+PairMLP!
    models_spec = [
        (
            "eb_v45_set_scorer",
            lambda: ReversibleSetPairScorerV4(
                node_dim=12, pair_dim=8, d_half=16, hid_dim=48, n_steps=2, n_layers=1,
                n_mp_rounds=1, complement_ctx=False, unitary_cayley=False,
                use_triton_v410=True, batch_2pass=False, quant_scale=Q16_SCALE, dtype=torch.float32,
            ),
            True,
        ),
        (
            "eb_v46_set_scorer_mp2_unitary",
            lambda: ReversibleSetPairScorerV4(
                node_dim=12, pair_dim=8, d_half=16, hid_dim=48, n_steps=1, n_layers=1,
                n_mp_rounds=2, complement_ctx=True, unitary_cayley=True,
                use_triton_v410=True, batch_2pass=True, quant_scale=Q16_SCALE, dtype=torch.float32,
            ),
            True,
        ),
        (
            "irreversible_deepsets_pair_mlp",
            lambda: IrreversibleDeepSetsPairMLP(node_dim=12, pair_dim=8, hid_dim=72, emb_dim=32),
            False,
        ),
    ]

    for mname, ctor, is_rev in models_spec:
        seed_metrics: List[Dict[str, Any]] = []
        train_secs: List[float] = []
        max_rest_err = 0.0
        min_sha = 1.0
        max_perm_diff = 0.0
        n_params = 0
        for sd in (0, 1):
            torch.manual_seed(7560 + sd * 17)
            mdl = ctor().to(device)
            n_params = mdl.count_params()
            opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=1e-4)
            t0 = time.perf_counter()
            for _ in range(35):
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
                    logp = F.log_softmax(logits, dim=-1)
                    loss = -(by * logp).sum(dim=-1).mean()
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
                    s1, e1 = mdl.core.exact_sha256_match(ote["w0_bn"], ote["w_rec1"])
                    s2, e2 = mdl.core.exact_sha256_match(ote["w0_bn"], ote["w_rec2"])
                    max_rest_err = max(max_rest_err, e1, e2)
                    min_sha = min(min_sha, s1, s2)
                    # Check exact S_12 equivariance on unseen test basin 0!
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
            seed_metrics.append(_eval_pair_ranker_on_live_basins(sc_np, drops_te_np, sats_te_np))

        results[mname] = {
            "params": n_params,
            "train_sec_mean": round(float(statistics.mean(train_secs)), 2),
            "top1_improving_hit_mean": round(float(statistics.mean(m["top1_improving_hit"] for m in seed_metrics)), 4),
            "top3_improving_hit_mean": round(float(statistics.mean(m["top3_improving_hit"] for m in seed_metrics)), 4),
            "top5_improving_hit_mean": round(float(statistics.mean(m["top5_improving_hit"] for m in seed_metrics)), 4),
            "mean_drop_k1": round(float(statistics.mean(m["mean_drop_k1"] for m in seed_metrics)), 4),
            "mean_drop_k3": round(float(statistics.mean(m["mean_drop_k3"] for m in seed_metrics)), 4),
            "mean_drop_k5": round(float(statistics.mean(m["mean_drop_k5"] for m in seed_metrics)), 4),
            "all_basins_top1_sat_rate": round(float(statistics.mean(m["all_basins_top1_sat_rate"] for m in seed_metrics)), 4),
            "ood16x_restore_err": max_rest_err if is_rev else None,
            "ood16x_sha256": min_sha if is_rev else None,
            "s12_perm_equivariance_diff": round(max_perm_diff, 7) if is_rev else None,
            "seed_details": seed_metrics,
        }

    return {
        "s14_positive_control_recovered": f"{pc_ok}/7",
        "harvest_sec": round(harvest_sec, 2),
        "label_sec": round(label_sec, 2),
        "train_pool": {
            "n_basins": tr["n_basins"],
            "n_pairs_total": tr["n_pairs_total"],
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
            "best_post_polish_viol": te["best_post_polish_viol"],
            "oracle_mean_drop_on_imp": results["simple_heuristic_trbl_syndrome"]["oracle_mean_drop"],
        },
        "models": results,
    }


# ---------------------------------------------------------------------------
# PART 3: Controlled GL_5(F_2) x GL_5(F_2) Cross-Orbit S14 Speed & Accuracy A/B
# ---------------------------------------------------------------------------

def _gl5_invariant_features(tup: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly GL_5 x GL_5 & S_N invariant features (rank + XOR rank + sum/prod rank invariants)."""
    n = len(tup)
    words = [minor5_words_fast_py(m) for m in tup]
    tot = [0, 0, 0, 0, 0]
    for w in words:
        for k in range(5):
            tot[k] ^= w[k]
    ranks = [_f2_rank5(m) for m in tup]
    node_f = np.zeros((n, 6), dtype=np.float32)
    for i, (m, rk) in enumerate(zip(tup, ranks)):
        # Degree-invariant GL_5 statistics: rank, det, and counts of rank(M_i ^ M_j) across j != i
        c_r1 = c_r2 = c_r3 = c_r4 = 0
        for j in range(n):
            if i == j:
                continue
            dr = _f2_rank5(m ^ tup[j])
            if dr == 1:
                c_r1 += 1
            elif dr == 2:
                c_r2 += 1
            elif dr == 3:
                c_r3 += 1
            elif dr == 4:
                c_r4 += 1
        node_f[i] = [rk / 5.0, float(rk == 5), c_r1 / float(n), c_r2 / float(n), c_r3 / float(n), c_r4 / float(n)]

    pair_f = np.zeros((n, n, 4), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            dr = _f2_rank5(tup[i] ^ tup[j])
            feat = np.array([
                dr / 5.0,
                float(dr <= 2),
                float(dr == 3),
                float(ranks[i] == ranks[j]),
            ], dtype=np.float32)
            pair_f[i, j] = feat
            pair_f[j, i] = feat
    return node_f, pair_f


def run_part3_gl5_s14_ab(device: torch.device) -> Dict[str, Any]:
    print("[Part 3] Controlled GL_5 x GL_5 unseen-orbit S14 speed & accuracy A/B...", flush=True)
    s14 = make_s14_witness()
    rng = random.Random(7599)
    n_tr, n_te = 512, 128
    xs_all, pf_all, y_all = [], [], []
    pairs_14 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    pair_to_idx = {p: k for k, p in enumerate(pairs_14)}
    seen_orbits = set()
    for idx in range(n_tr + n_te):
        p_mat = _rand_gl5(rng)
        q_mat = _rand_gl5(rng)
        while (p_mat, q_mat) in seen_orbits:
            p_mat, q_mat = _rand_gl5(rng), _rand_gl5(rng)
        seen_orbits.add((p_mat, q_mat))
        conj = [_f2_mul5(_f2_mul5(p_mat, m), q_mat) for m in s14]
        # Corrupt one random pair of slots (2 matrices replaced by random GL_5-consistent full/low-rank noise)
        ci, cj = rng.sample(range(14), 2)
        conj[ci] = rng.randrange(1, 1 << 25)
        conj[cj] = rng.randrange(1, 1 << 25)
        perm = list(range(14))
        rng.shuffle(perm)
        tup = [conj[k] for k in perm]
        inv_p = {old: new for new, old in enumerate(perm)}
        tgt_pair = tuple(sorted((inv_p[ci], inv_p[cj])))
        nf, pf = _gl5_invariant_features(tup)
        xs_all.append(nf)
        pf_all.append(pf)
        y_all.append(pair_to_idx[tgt_pair])

    xtr = torch.from_numpy(np.stack(xs_all[:n_tr])).to(device)
    pftr = torch.from_numpy(np.stack(pf_all[:n_tr])).to(device)
    ytr = torch.tensor(y_all[:n_tr], dtype=torch.long, device=device)
    xte = torch.from_numpy(np.stack(xs_all[n_tr:])).to(device)
    pfte = torch.from_numpy(np.stack(pf_all[n_tr:])).to(device)
    yte = torch.tensor(y_all[n_tr:], dtype=torch.long, device=device)

    out: Dict[str, Any] = {"unique_orbits": len(seen_orbits)}
    specs = [
        ("eb_v45_set_scorer", lambda: ReversibleSetPairScorerV4(
            node_dim=6, pair_dim=4, d_half=12, hid_dim=40, n_steps=2, n_layers=1,
            n_mp_rounds=1, complement_ctx=False, unitary_cayley=False,
            use_triton_v410=True, batch_2pass=False, quant_scale=Q16_SCALE, dtype=torch.float32,
        ), True, 24),
        ("eb_v46_set_scorer_mp2_unitary", lambda: ReversibleSetPairScorerV4(
            node_dim=6, pair_dim=4, d_half=12, hid_dim=40, n_steps=1, n_layers=1,
            n_mp_rounds=2, complement_ctx=True, unitary_cayley=True,
            use_triton_v410=True, batch_2pass=True, quant_scale=Q16_SCALE, dtype=torch.float32,
        ), True, 24),
        ("irreversible_deepsets_pair_mlp", lambda: IrreversibleDeepSetsPairMLP(
            node_dim=6, pair_dim=4, hid_dim=56, emb_dim=24,
        ), False, 24),
    ]
    for name, ctor, is_rev, d_tot in specs:
        torch.manual_seed(7577)
        mdl = ctor().to(device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-4)
        t0 = time.perf_counter()
        for _ in range(45):
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, 32):
                idx = perm[i : i + 32]
                opt.zero_grad(set_to_none=True)
                if is_rev:
                    bw = torch.round(torch.randn(len(idx), d_tot, dtype=torch.float64, device=device) * 2.0 * Q16_SCALE) / Q16_SCALE
                    logits = mdl.forward_pairs(bw, xtr[idx], pair_feats=pftr[idx], run_uncompute=False)["pair_logits"]
                else:
                    logits, _ = mdl.forward_pairs(xtr[idx], pftr[idx])
                F.cross_entropy(logits, ytr[idx]).backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        mdl.eval()
        with torch.no_grad():
            if is_rev:
                wte = torch.round(torch.randn(n_te, d_tot, dtype=torch.float64, device=device) * 16.0 * Q16_SCALE) / Q16_SCALE
                ote = mdl.forward_pairs(wte, xte, pair_feats=pfte, run_uncompute=True)
                logits = ote["pair_logits"]
                s1, e1 = mdl.core.exact_sha256_match(ote["w0_bn"], ote["w_rec1"])
                s2, e2 = mdl.core.exact_sha256_match(ote["w0_bn"], ote["w_rec2"])
                rest_err, sha = max(e1, e2), min(s1, s2)
            else:
                logits, _ = mdl.forward_pairs(xte, pfte)
                rest_err, sha = None, None
            top1 = float((logits.argmax(dim=-1) == yte).float().mean().item())
            top5 = float((logits.topk(5, dim=-1).indices == yte.unsqueeze(1)).any(dim=1).float().mean().item())
        out[name] = {
            "params": mdl.count_params(),
            "train_sec": round(dt, 2),
            "top1_acc": round(top1, 4),
            "top5_acc": round(top5, 4),
            "ood16x_restore_err": rest_err,
            "ood16x_sha256": sha,
        }
    return out


def main() -> None:
    dev, meta = select_safe_device(reserve_vram_mib=1536, max_vram_fraction=0.60)
    assert dev.type == "cuda", f"Wave 75 requires CUDA GPU, got {meta}"
    t_all = time.perf_counter()

    p1 = run_part1_wall2_coupled2tape(dev)
    p2 = run_part2_live_cwall3_sat_valleys(dev)
    p3 = run_part3_gl5_s14_ab(dev)

    # Preset honest gates (strictly verifiable, never relaxed post-hoc):
    g1_stability = (
        p1["long_horizon_stability"]["T=64"]["v46_unitary"]["grad_norm"]
        < 0.1 * p1["long_horizon_stability"]["T=64"]["v45_sl"]["grad_norm"]
        and p1["v46_unitary_orth_err"] < 1e-5
        and p1["v46_unitary_ood32x_restore_err"] == 0.0
        and p1["v46_unitary_ood32x_sha256"] == 1.0
        and p1["speedups"]["v46_sl_vs_v45_train_x"] >= 2.0
    )
    g2_live_cwall3 = (
        p2["s14_positive_control_recovered"] == "7/7"
        and p2["test_pool_disjoint_seed"]["n_basins_with_imp"] >= 20
        and p2["models"]["eb_v46_set_scorer_mp2_unitary"]["ood16x_restore_err"] == 0.0
        and p2["models"]["eb_v46_set_scorer_mp2_unitary"]["ood16x_sha256"] == 1.0
        and p2["models"]["eb_v46_set_scorer_mp2_unitary"]["s12_perm_equivariance_diff"] < 1e-4
        and p2["models"]["eb_v46_set_scorer_mp2_unitary"]["top5_improving_hit_mean"]
        > p2["models"]["random_uniform"]["top5_improving_hit"]
    )
    g3_gl5 = (
        p3["unique_orbits"] == 640
        and p3["eb_v46_set_scorer_mp2_unitary"]["ood16x_restore_err"] == 0.0
        and p3["eb_v46_set_scorer_mp2_unitary"]["top5_acc"] >= 0.70
    )

    payload = {
        "wave": "wave75_v46_frontier_stress_and_ablation",
        "research_gate": "diagnostic EigenBuddyV4.6 live frontier stress-test and controlled V4.5 vs V4.6 A/B on C-Wall 2 coupled_2tape_nonoblivious, live CatOS v4.11 viol<=12 C-Wall 3 SAT valleys, and GL_5 x GL_5 unseen-orbit S14; no C-Wall 0..4 crossing claimed",
        "device_meta": meta,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "gates": {
            "g1_wall2_isometry_speed_restore": g1_stability,
            "g2_live_cwall3_sat_valley_nonrandom": g2_live_cwall3,
            "g3_gl5_s14_cross_orbit": g3_gl5,
            "all_passed": bool(g1_stability and g2_live_cwall3 and g3_gl5),
        },
        "part1_wall2_coupled2tape": p1,
        "part2_live_cwall3_sat_valleys": p2,
        "part3_gl5_s14_ab": p3,
    }
    out_path = BRIDGE_DIR / "wave75_v46_frontier_stress_and_ablation_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(json.dumps(payload["gates"], indent=2), flush=True)
    print(f"Wrote {out_path} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
