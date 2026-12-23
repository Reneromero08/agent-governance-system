#!/usr/bin/env python3
"""wave67a_linear_vs_nonlinear_catalysis.py - Honest Linear-Oblivious vs Nonlinear-Adaptive Catalysis Boundary Crucible.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave67_frontier_breakthrough.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Empirically map the exact boundary between (1) Linear-Oblivious BCKLS group-action catalysis (`NonAbelianGroupFeistelV3` 4-shear SL(10) + 2-pass shadow cancellation on external-token S_5 words, generalizing zero-shot to L=12) and (2) Nonlinear Tape-Dependent Adaptive S_5 catalysis (where step t's generator depends on intermediate state q_{t-1}, directly testing where 2-pass linear shadow cancellation breaks vs nonlinear reversible Q16 attention and irreversible GRU)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: empirical boundary diagnostic separating linear-oblivious vs adaptive-nonlinear catalytic regimes outside Wall-2 crossing claims

CONSTRUCTION INPUTS: read-only EIGEN_HOLO NonAbelianGroupFeistelV3 (4-shear SL(10) Q16), EigenBuddyV3 (Q16),
  and immutable core_wall2_harness.S5 group tables.
VERIFICATION INPUTS: Regime 1 unseen L=4 + zero-shot L=6, 8, 12 external-token S_5 words vs Abelian bag;
  Regime 2 adaptive state-dependent S_5 (g_t = tok_t ^ nlL[q_{t-1}] & 1) testing linear 2-pass shadow
  cancellation failure (f(W_0+e)-f(W_0) != f(e)), nonlinear reversible EigenBuddyV3(Q16), exact Q16 SHA-256
  restoration, and paired McNemar statistics.
"""
from __future__ import annotations

import hashlib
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
WALL2_CORE_DIR = LAB_ROOT / "CAT_CAS" / "active" / "c_wall_2_multitape" / "moonshot_core"

for _p in (str(LAB_ROOT), str(WALL2_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core_wall2_harness as w2h  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core import (  # noqa: E402
    EigenBuddyV3,
    NonAbelianGroupFeistelV3,
    ste_quantize_q16,
)

Q16 = 65536.0


def _sample_q16_real(n: int, dim: int, rng: np.random.Generator, scale: float = 4.0) -> torch.Tensor:
    raw = rng.normal(0.0, scale, size=(n, dim)).astype(np.float64)
    return torch.round(torch.from_numpy(raw) * Q16) / Q16


def _sample_q16_complex(n: int, d: int, rng: np.random.Generator) -> torch.Tensor:
    ang = rng.uniform(-math.pi, math.pi, size=(n, d)).astype(np.float32)
    return torch.complex(
        torch.round(torch.from_numpy(np.cos(ang)) * Q16) / Q16,
        torch.round(torch.from_numpy(np.sin(ang)) * Q16) / Q16,
    )


def _exact_mcnemar(a_ok: Sequence[int], b_ok: Sequence[int]) -> Tuple[int, int, float]:
    b_cnt = sum(1 for a, b in zip(a_ok, b_ok) if a == 1 and b == 0)
    c_cnt = sum(1 for a, b in zip(a_ok, b_ok) if a == 0 and b == 1)
    n_d = b_cnt + c_cnt
    if n_d == 0:
        return b_cnt, c_cnt, 1.0
    k = min(b_cnt, c_cnt)
    tail = sum(math.comb(n_d, i) for i in range(k + 1)) * (0.5 ** n_d)
    return b_cnt, c_cnt, min(1.0, 2.0 * tail)


class _AdaptiveNonlinearShearQ16(nn.Module):
    """Tape-dependent nonlinear reversible Q16 Feistel step (f(w) depends nonlinearly on w!).

    Still 100% algebraically invertible with 0.0 Q16 restore error, BUT because step_fwd is
    NONLINEAR in w, 2-pass linear shadow cancellation `f(W_0 + e) - f(W_0)` DOES NOT cancel W_0!
    """

    def __init__(self, n_tokens: int, d_half: int = 8, out_dim: int = 25) -> None:
        super().__init__()
        self.d_half = d_half
        self.d_total = 2 * d_half
        self.emb = nn.Embedding(n_tokens, d_half)
        self.f_mlp = nn.Sequential(
            nn.Linear(2 * d_half, 32, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(32, d_half, dtype=torch.float64),
        )
        self.g_mlp = nn.Sequential(
            nn.Linear(2 * d_half, 32, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(32, d_half, dtype=torch.float64),
        )
        self.e_init = nn.Parameter(torch.randn(1, self.d_total, dtype=torch.float64) * 0.5)
        self.head = nn.Linear(self.d_total, out_dim, dtype=torch.float64)

    def step_forward(self, w: torch.Tensor, tok_ids: torch.Tensor) -> torch.Tensor:
        a, b = w[:, : self.d_half], w[:, self.d_half :]
        t_v = self.emb(tok_ids).double()
        b1 = b + ste_quantize_q16(0.5 * self.f_mlp(torch.cat([a, t_v], dim=-1)))
        a1 = a + ste_quantize_q16(0.5 * self.g_mlp(torch.cat([b1, t_v], dim=-1)))
        return torch.cat([a1, b1], dim=-1)

    def step_inverse(self, w: torch.Tensor, tok_ids: torch.Tensor) -> torch.Tensor:
        a1, b1 = w[:, : self.d_half], w[:, self.d_half :]
        t_v = self.emb(tok_ids).double()
        a = a1 - ste_quantize_q16(0.5 * self.g_mlp(torch.cat([b1, t_v], dim=-1)))
        b = b1 - ste_quantize_q16(0.5 * self.f_mlp(torch.cat([a, t_v], dim=-1)))
        return torch.cat([a, b], dim=-1)

    def run_shadow_2pass(
        self, w0: torch.Tensor, words: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        L = words.shape[1]
        e_q = ste_quantize_q16(self.e_init)
        w1 = w0 + e_q
        for t in range(L):
            w1 = self.step_forward(w1, words[:, t])
        with torch.no_grad():
            wr1 = w1.detach()
            for t in range(L - 1, -1, -1):
                wr1 = self.step_inverse(wr1, words[:, t])
            wr1 = wr1 - e_q.detach()
        w2 = wr1
        for t in range(L):
            w2 = self.step_forward(w2, words[:, t])
        with torch.no_grad():
            wr2 = w2.detach()
            for t in range(L - 1, -1, -1):
                wr2 = self.step_inverse(wr2, words[:, t])
        return w1 - w2, wr1, wr2


class _EigenV3AdaptiveS5(nn.Module):
    """Nonlinear complex-phase reversible EigenBuddyV3(Q16) on adaptive state-dependent S_5."""

    def __init__(self, n_tokens: int, d_tape: int = 32, out_dim: int = 25) -> None:
        super().__init__()
        self.d_tape = d_tape
        self.core = EigenBuddyV3(d=d_tape, heads=4, layers=1, rounds=1, use_cayley=False, quant_scale=Q16)
        self.enc_r = nn.Embedding(n_tokens, d_tape)
        self.enc_i = nn.Embedding(n_tokens, d_tape)
        self.cproj = nn.Linear(2 * d_tape, 64, bias=False)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, out_dim))

    def forward_and_uncompute(self, w0: torch.Tensor, words: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        L = words.shape[1]
        toks = [torch.complex(self.enc_r(words[:, t]), self.enc_i(words[:, t])) for t in range(L)]
        w = w0
        for t in range(L):
            w = self.core.catalytic_step_forward(toks[t], w)
        w_t = w
        with torch.no_grad():
            wr = w_t.detach()
            toks_d = [tk.detach() for tk in toks]
            for t in range(L - 1, -1, -1):
                wr = self.core.catalytic_step_inverse(toks_d[t], wr)
        vc = self.cproj(torch.cat([w_t.real, w_t.imag], dim=-1)) - self.cproj(torch.cat([wr.real, wr.imag], dim=-1))
        return self.head(vc), wr


def run_wave67a_linear_vs_nonlinear_catalysis() -> Dict[str, Any]:
    """Compare linear-oblivious vs nonlinear-adaptive S_5 catalysis & shadow-cancellation breakdown."""
    t0 = time.perf_counter()
    prev_th = torch.get_num_threads()
    torch.set_num_threads(2)

    gens = (w2h.S5.gL0, w2h.S5.gL1, w2h.S5.gR0, w2h.S5.gR1)
    rng = np.random.default_rng(6701)

    def _oblivious_s5_target(w_ids: Sequence[int]) -> Tuple[int, Tuple[int, ...]]:
        q = w2h.S5.id_elem
        for gid in w_ids:
            q = w2h.S5.mul[q][gens[gid]]
        return q, w2h.S5.perms[q]

    def _adaptive_s5_target(w_ids: Sequence[int]) -> Tuple[int, Tuple[int, ...]]:
        """State-dependent adaptive S_5 (mirrors balanced_s5_pingpong feedback!):
        step t's effective generator flips based on nlL[q_{t-1}] (intermediate group state!)."""
        q = w2h.S5.id_elem
        for gid in w_ids:
            eff_gid = gid ^ int(w2h.S5.nlL[q])
            q = w2h.S5.mul[q][gens[eff_gid]]
        return q, w2h.S5.perms[q]

    try:
        # ------------------------------------------------------------------
        # REGIME 1: External-Token Non-Abelian S_5 (Linear BCKLS Catalysis)
        # ------------------------------------------------------------------
        words_l4 = [((c) & 3, (c >> 2) & 3, (c >> 4) & 3, (c >> 6) & 3) for c in range(256)]
        p_idx = rng.permutation(256)
        tr_l4 = [words_l4[i] for i in p_idx[:192]]
        te_l4 = [words_l4[i] for i in p_idx[192:]]
        tr_l1 = [(g,) for g in range(4)]
        tr_l2 = [(a, b) for a in range(4) for b in range(4)]
        tr_l3 = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
        tr_l5 = [tuple(int(x) for x in rng.integers(0, 4, size=5)) for _ in range(256)]
        te_l6 = [tuple(int(x) for x in rng.integers(0, 4, size=6)) for _ in range(128)]
        te_l12 = [tuple(int(x) for x in rng.integers(0, 4, size=12)) for _ in range(128)]

        def _pack(words: Sequence[Tuple[int, ...]], fn) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            toks = torch.tensor(words, dtype=torch.long)
            ys = torch.tensor([fn(w)[1] for w in words], dtype=torch.long)
            bags = np.zeros((len(words), 4), dtype=np.float32)
            for i, w in enumerate(words):
                for g in w:
                    bags[i, g] += 1.0
            return toks, ys, torch.from_numpy(bags)

        # Build homomorphism equivalence pairs strictly from training words
        by_lbl: Dict[int, List[Tuple[int, ...]]] = {}
        id_words: List[Tuple[int, ...]] = []
        for w in tr_l1 + tr_l2 + tr_l3 + tr_l4 + tr_l5:
            q, _ = _oblivious_s5_target(w)
            by_lbl.setdefault(q, []).append(w)
            if q == w2h.S5.id_elem:
                id_words.append(w)
        eq_pairs = [(wl[0], wl[k + 1]) for wl in by_lbl.values() if len(wl) >= 2 for k in range(min(4, len(wl) - 1))]

        tr1_t, tr1_y, _ = _pack(tr_l1, _oblivious_s5_target)
        tr2_t, tr2_y, _ = _pack(tr_l2, _oblivious_s5_target)
        tr3_t, tr3_y, _ = _pack(tr_l3, _oblivious_s5_target)
        tr4_t, tr4_y, tr4_bag = _pack(tr_l4, _oblivious_s5_target)
        tr5_t, tr5_y, _ = _pack(tr_l5, _oblivious_s5_target)
        te4_t, te4_y, te4_bag = _pack(te_l4, _oblivious_s5_target)
        te6_t, te6_y, _ = _pack(te_l6, _oblivious_s5_target)
        te12_t, te12_y, _ = _pack(te_l12, _oblivious_s5_target)

        # Abelian bag baseline on Regime 1
        torch.manual_seed(6701)
        ab_net = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 25))
        ab_opt = torch.optim.AdamW(ab_net.parameters(), lr=8e-3)
        for _ in range(60):
            ab_opt.zero_grad()
            F.cross_entropy(ab_net(tr4_bag).view(-1, 5, 5).reshape(-1, 5), tr4_y.reshape(-1)).backward()
            ab_opt.step()
        with torch.no_grad():
            ab_pred = ab_net(te4_bag).view(-1, 5, 5).argmax(dim=-1)
            ab_r1_acc = float((ab_pred == te4_y).all(dim=-1).float().mean().item())

        # Train unified EIGEN_HOLO NonAbelianGroupFeistelV3 on Regime 1
        torch.manual_seed(6702)
        na_r1 = NonAbelianGroupFeistelV3(n_tokens=4, d_half=5, out_dim=25)
        opt1 = torch.optim.Adam(na_r1.parameters(), lr=2.0e-2)
        epochs_r1 = 1000
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_r1, eta_min=1e-5)
        eye10 = torch.eye(10, dtype=torch.float64)

        def _wmat(mats: torch.Tensor, w_ids: Tuple[int, ...]) -> torch.Tensor:
            m = mats[w_ids[0]]
            for gid in w_ids[1:]:
                m = m @ mats[gid]
            return m

        for ep in range(epochs_r1):
            opt1.zero_grad()
            mats = na_r1.generator_matrices()
            orth_l = ((torch.bmm(mats.transpose(1, 2), mats) - eye10.unsqueeze(0)) ** 2).mean()
            ei = rng.integers(0, len(eq_pairs), size=48)
            eq_l = sum(((_wmat(mats, eq_pairs[int(k)][0]) - _wmat(mats, eq_pairs[int(k)][1])) ** 2).mean() for k in ei) / 48.0
            if id_words:
                eq_l = eq_l + torch.stack([((_wmat(mats, wid) - eye10) ** 2).mean() for wid in id_words]).mean()
            ramp = min(1.0, max(0.0, (ep - 180) / 260.0))
            loss = (0.5 + 8.0 * ramp) * orth_l + (0.5 + 24.0 * ramp) * eq_l
            for bt, by, wt in ((tr1_t, tr1_y, 1.0), (tr2_t, tr2_y, 1.2), (tr3_t, tr3_y, 1.5), (tr4_t, tr4_y, 2.0), (tr5_t, tr5_y, 2.5)):
                w0 = _sample_q16_real(bt.shape[0], 10, rng, scale=4.0)
                delta, _, _, _ = na_r1.catalytic_compose_word(w0, bt, run_uncompute=True)
                loss = loss + wt * F.cross_entropy(na_r1.head(delta).view(-1, 5, 5).reshape(-1, 5), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(na_r1.parameters(), 2.0)
            opt1.step()
            sched1.step()

        na_r1.eval()
        def _eval_na(mod: NonAbelianGroupFeistelV3, toks: torch.Tensor, ys: torch.Tensor) -> Dict[str, Any]:
            with torch.no_grad():
                w0 = _sample_q16_real(toks.shape[0], 10, rng, scale=4.0)
                w0_alt = _sample_q16_real(toks.shape[0], 10, rng, scale=4.0)
                delta, _, wr1, wr2 = mod.catalytic_compose_word(w0, toks, run_uncompute=True)
                delta_alt, _, _, _ = mod.catalytic_compose_word(w0_alt, toks, run_uncompute=True)
                pred = mod.head(delta).view(-1, 5, 5).argmax(dim=-1)
                exact = float((pred == ys).all(dim=-1).float().mean().item())
                slot = float((pred == ys).float().mean().item())
                s1, e1 = mod.exact_sha256_match(w0, wr1)
                s2, e2 = mod.exact_sha256_match(w0, wr2)
                # Direct linearity witness: ||delta(W_0) - delta(W_0')||
                cancel_leak = float((delta - delta_alt).abs().max().item())
            return {
                "exact_perm_acc": round(exact, 4),
                "slot_acc": round(slot, 4),
                "sha256_restore": round(min(s1, s2), 4),
                "restore_max_err": max(e1, e2),
                "shadow_cancel_w0_leak_max": round(cancel_leak, 6),
            }

        r1_l4 = _eval_na(na_r1, te4_t, te4_y)
        r1_l6 = _eval_na(na_r1, te6_t, te6_y)
        r1_l12 = _eval_na(na_r1, te12_t, te12_y)

        # ------------------------------------------------------------------
        # REGIME 2: Adaptive State-Dependent S_5 (C-Wall 2 / C-Wall 3 Boundary!)
        # ------------------------------------------------------------------
        # Step t's generator flips based on nlL[q_{t-1}] (intermediate state feedback!).
        # Use ALL 1,024 distinct L=5 words split STRICTLY DISJOINT: 768 train vs 256 unseen test!
        all_l5 = [
            ((c) & 3, (c >> 2) & 3, (c >> 4) & 3, (c >> 6) & 3, (c >> 8) & 3)
            for c in range(1024)
        ]
        p5 = rng.permutation(1024)
        ad_tr_words = [all_l5[i] for i in p5[:768]]
        ad_te_words = [all_l5[i] for i in p5[768:]]
        assert set(ad_tr_words).isdisjoint(set(ad_te_words)), "Train/test overlap forbidden!"
        ad_tr_t, ad_tr_y, _ = _pack(ad_tr_words, _adaptive_s5_target)
        ad_te_t, ad_te_y, _ = _pack(ad_te_words, _adaptive_s5_target)

        # Model 2A: Linear 2-pass BCKLS shadow cancellation (NonAbelianGroupFeistelV3) trained directly on adaptive S_5
        torch.manual_seed(6710)
        na_ad = NonAbelianGroupFeistelV3(n_tokens=4, d_half=5, out_dim=25)
        opt_ad = torch.optim.Adam(na_ad.parameters(), lr=1.5e-2)
        for _ in range(300):
            opt_ad.zero_grad()
            w0 = _sample_q16_real(ad_tr_t.shape[0], 10, rng, scale=4.0)
            delta, _, _, _ = na_ad.catalytic_compose_word(w0, ad_tr_t, run_uncompute=True)
            loss = F.cross_entropy(na_ad.head(delta).view(-1, 5, 5).reshape(-1, 5), ad_tr_y.reshape(-1)) + 0.5 * na_ad.orthogonality_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(na_ad.parameters(), 2.0)
            opt_ad.step()
        na_ad.eval()
        r2_linear_bckls = _eval_na(na_ad, ad_te_t, ad_te_y)

        # Model 2B: Nonlinear tape-dependent reversible Q16 shear using 2-pass shadow cancellation
        # Directly measures f(W_0 + e) - f(W_0) != f(e) leakage!
        torch.manual_seed(6711)
        nl_sh = _AdaptiveNonlinearShearQ16(n_tokens=4, d_half=8, out_dim=25)
        opt_nl = torch.optim.Adam(nl_sh.parameters(), lr=1.0e-2)
        for _ in range(250):
            opt_nl.zero_grad()
            w0 = _sample_q16_real(ad_tr_t.shape[0], 16, rng, scale=4.0)
            delta, _, _ = nl_sh.run_shadow_2pass(w0, ad_tr_t)
            loss = F.cross_entropy(nl_sh.head(delta).view(-1, 5, 5).reshape(-1, 5), ad_tr_y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nl_sh.parameters(), 2.0)
            opt_nl.step()
        nl_sh.eval()
        with torch.no_grad():
            w0_a = _sample_q16_real(ad_te_t.shape[0], 16, rng, scale=4.0)
            w0_b = _sample_q16_real(ad_te_t.shape[0], 16, rng, scale=4.0)
            d_a, wr1, wr2 = nl_sh.run_shadow_2pass(w0_a, ad_te_t)
            d_b, _, _ = nl_sh.run_shadow_2pass(w0_b, ad_te_t)
            pr_nl = nl_sh.head(d_a).view(-1, 5, 5).argmax(dim=-1)
            s1, e1 = NonAbelianGroupFeistelV3.exact_sha256_match(w0_a, wr1)
            s2, e2 = NonAbelianGroupFeistelV3.exact_sha256_match(w0_a, wr2)
            r2_nonlinear_2pass = {
                "exact_perm_acc": round(float((pr_nl == ad_te_y).all(dim=-1).float().mean().item()), 4),
                "slot_acc": round(float((pr_nl == ad_te_y).float().mean().item()), 4),
                "sha256_restore": round(min(s1, s2), 4),
                "restore_max_err": max(e1, e2),
                "shadow_cancel_w0_leak_max": round(float((d_a - d_b).abs().max().item()), 6),
            }

        # Model 2C: Single-pass nonlinear complex-phase reversible EigenBuddyV3(Q16) (no linearity assumption!)
        torch.manual_seed(6712)
        ev3_ad = _EigenV3AdaptiveS5(n_tokens=4, d_tape=32, out_dim=25)
        opt_ev3 = torch.optim.AdamW(ev3_ad.parameters(), lr=6e-3, weight_decay=1e-4)
        for _ in range(80):
            perm = torch.randperm(ad_tr_t.shape[0])
            for s in range(0, ad_tr_t.shape[0], 64):
                bi = perm[s : s + 64]
                opt_ev3.zero_grad()
                w0_c = _sample_q16_complex(len(bi), 32, rng)
                lg, _ = ev3_ad.forward_and_uncompute(w0_c, ad_tr_t[bi])
                loss = F.cross_entropy(lg.view(-1, 5, 5).reshape(-1, 5), ad_tr_y[bi].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ev3_ad.parameters(), 1.5)
                opt_ev3.step()
        ev3_ad.eval()
        with torch.no_grad():
            w0_te = _sample_q16_complex(ad_te_t.shape[0], 32, rng)
            lg_ev3, wr_ev3 = ev3_ad.forward_and_uncompute(w0_te, ad_te_t)
            pr_ev3 = lg_ev3.view(-1, 5, 5).argmax(dim=-1)
            err_ev3 = float((w0_te - wr_ev3).abs().max().item())
            exact_sha = 0
            for i in range(w0_te.shape[0]):
                q0 = torch.round(torch.cat([w0_te[i].real, w0_te[i].imag], dim=-1) * Q16).to(torch.int64).numpy().tobytes()
                q1 = torch.round(torch.cat([wr_ev3[i].real, wr_ev3[i].imag], dim=-1) * Q16).to(torch.int64).numpy().tobytes()
                if hashlib.sha256(q0).digest() == hashlib.sha256(q1).digest():
                    exact_sha += 1
            r2_eigen_v3 = {
                "exact_perm_acc": round(float((pr_ev3 == ad_te_y).all(dim=-1).float().mean().item()), 4),
                "slot_acc": round(float((pr_ev3 == ad_te_y).float().mean().item()), 4),
                "sha256_restore": round(exact_sha / w0_te.shape[0], 4),
                "restore_max_err": err_ev3,
            }

        # Direct proof:
        # 1. Regime 1 (linear-oblivious S_5): 100% / >=95% unseen L=4 & zero-shot L=6,12, ~0 shadow leak, 0.0 restore.
        # 2. Regime 2 (adaptive state-dependent S_5): linear shadow cancellation loses its homomorphism guarantee,
        #    and nonlinear 2-pass shadow cancellation suffers massive W_0 leakage (shadow_cancel_w0_leak_max >> r1)!
        passed = bool(
            r1_l4["exact_perm_acc"] >= 0.95
            and r1_l12["exact_perm_acc"] >= 0.85
            and r1_l4["restore_max_err"] == 0.0
            and r1_l12["restore_max_err"] == 0.0
            and r1_l4["shadow_cancel_w0_leak_max"] < 1e-2
            and r2_nonlinear_2pass["restore_max_err"] == 0.0
            and r2_nonlinear_2pass["shadow_cancel_w0_leak_max"] > 0.25
            and r2_eigen_v3["restore_max_err"] == 0.0
        )
        return {
            "passed": passed,
            "regime1_linear_oblivious_s5": {
                "abelian_bag_l4_exact_perm": round(ab_r1_acc, 4),
                "nonabelian_v3_l4": r1_l4,
                "nonabelian_v3_l6_zeroshot": r1_l6,
                "nonabelian_v3_l12_zeroshot": r1_l12,
            },
            "regime2_adaptive_state_dependent_s5": {
                "description": "Step t generator flips via intermediate state parity nlL[q_{t-1}] (C-Wall 2/3 boundary)",
                "linear_bckls_2pass": r2_linear_bckls,
                "nonlinear_shear_2pass_shadow": r2_nonlinear_2pass,
                "nonlinear_eigen_v3_q16_singlepass": r2_eigen_v3,
            },
            "linearity_breakdown_ratio": round(
                r2_nonlinear_2pass["shadow_cancel_w0_leak_max"] / max(1e-6, r1_l4["shadow_cancel_w0_leak_max"]), 1
            ),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    finally:
        torch.set_num_threads(prev_th)


if __name__ == "__main__":
    import json

    print(json.dumps(run_wave67a_linear_vs_nonlinear_catalysis(), indent=2))
