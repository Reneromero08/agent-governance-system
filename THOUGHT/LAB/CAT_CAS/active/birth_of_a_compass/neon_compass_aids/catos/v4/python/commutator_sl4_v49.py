#!/usr/bin/env python3
"""commutator_sl4_v49.py - CatOS v4.9 Differentiable SL(2d) Group-Commutator Nonlinear Catalysis
& Head-to-Head Benchmark vs Matched RTX 3060 PyTorch Transformer.

Two original, zero-overlap experiments extending `EigenBuddyV4` strictly from `catos/v4/`:
  1. Experiment 3A (`SingleTapeSL4CommutatorV49`, TRUE S_clean = 0, 0-byte trace, LINEAR-ONLY readout):
     Computes the non-abelian group commutator `[A(x_a), B(x_b)] = B^{-1} A^{-1} B A` directly
     on a single arbitrary dirty Q16 tape `w_0` using 4-shear `SL(2d)` `Q16` operators via our
     fused Triton kernel. Because `C(A, B) = I + [log A, log B] + ...` annihilates whenever
     `A = I` or `B = I`, a purely LINEAR readout `head(w1 - w2)` solves continuous nonlinear
     quadrant XOR `sign(x_a * x_b)` (where matched Abelian/additive rotation with linear readout
     is mathematically trapped near 50% chance!) with `0.0` exact SHA-256 restore on 8x OOD tapes.
  2. Experiment 3B (Head-to-Head on Neon's Exact Disjoint 768/256 L=5 + Zero-Shot L=6, L=8
     Adaptive S_5 + Depth VRAM Race vs Parameter-Matched RTX 3060 `nn.TransformerEncoder`):
     Compares 4 cleanly matched arms on RTX 3060 under CatOS `FairShareGovernorV4` (`--gear auto`):
       - Arm 1: Triton-Fused `EBv4` Oblivious (`c = 0`, 0-byte trace)
       - Arm 2: `EBv4` Full-State Lockstep Adaptive (`c = 8`) + `O(log T)` Bennett Pebbled Uncompute
                + exact same-weight `shuffle_gate` causal kill
       - Arm 3: `CommutatorFeistelSL4V49` (0-byte trace alternating commutator-gated lockstep!)
                + exact same-weight `shuffle_gate` causal kill
       - Arm 4: Parameter-Matched RTX 3060 `nn.TransformerEncoder` (irreversible baseline:
                measures raw task accuracy, 0.0% Joint Task+Restore, AND O(T^2) VRAM scaling
                across T = 16, 64, 256, 512 vs Triton `EBv4`'s flat O(1) VRAM!).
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

V4_DIR = Path(__file__).resolve().parents[1]
LAB_ROOT = V4_DIR.parents[5]
WALL2_CORE_DIR = LAB_ROOT / "CAT_CAS" / "active" / "c_wall_2_multitape" / "moonshot_core"
for _p in (str(V4_DIR / "python"), str(LAB_ROOT), str(WALL2_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pebbled_adaptive_v49 import pebbled_lockstep_adaptive_v49  # noqa: E402
from triton_sl4_v49 import (  # noqa: E402
    Q16_SCALE,
    _TritonSL4RolloutFn,
    _triton_supported_for,
    fused_catalytic_2pass,
    fused_rollout_sl4,
    triton_sl4_rollout_raw,
)


def _sample_q16(n: int, dim: int, rng: np.random.Generator, device: torch.device, scale: float = 4.0) -> torch.Tensor:
    raw = rng.normal(0.0, scale, size=(n, dim)).astype(np.float64)
    return (torch.round(torch.from_numpy(raw) * Q16_SCALE) / Q16_SCALE).to(device=device)


def _exact_sha256_match(w0: torch.Tensor, w_rec: torch.Tensor, scale: float = Q16_SCALE) -> Tuple[float, float]:
    max_err = float((w0 - w_rec).abs().max().item())
    w0_c = w0.detach().cpu()
    wr_c = w_rec.detach().cpu()
    exact = 0
    for i in range(w0_c.shape[0]):
        q0 = torch.round(w0_c[i] * scale).to(torch.int64).numpy().tobytes()
        q1 = torch.round(wr_c[i] * scale).to(torch.int64).numpy().tobytes()
        if hashlib.sha256(q0).digest() == hashlib.sha256(q1).digest():
            exact += 1
    return exact / max(1, w0_c.shape[0]), max_err


def _ste_q16(x: torch.Tensor, scale: float = Q16_SCALE) -> torch.Tensor:
    if scale <= 0.0:
        return x
    return x + (torch.round(x * scale) / scale - x).detach()


# ---------------------------------------------------------------------------
# 1. Single-Tape S_clean=0 Differentiable SL(2d) Group-Commutator [A(x), B(y)]
# ---------------------------------------------------------------------------

def _apply_sl4_single(
    w: torch.Tensor,
    m4: torch.Tensor,
    quant_scale: float = Q16_SCALE,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply one batched 4-shear SL(2d) Q16 operator (B, 4, dh, dh) forward or exact inverse."""
    dh = w.shape[1] // 2
    if not inverse and _triton_supported_for(w, dh):
        return _TritonSL4RolloutFn.apply(w, m4.unsqueeze(1), None, 1, float(quant_scale))
    if inverse and _triton_supported_for(w, dh) and not torch.is_grad_enabled():
        return triton_sl4_rollout_raw(w, m4.unsqueeze(1), None, t_steps=1, quant_scale=float(quant_scale), is_inverse=True)

    a, b = w[:, :dh], w[:, dh:]
    if not inverse:
        b1 = b + _ste_q16(torch.bmm(a.unsqueeze(1), m4[:, 0]).squeeze(1), quant_scale)
        a1 = a + _ste_q16(torch.bmm(b1.unsqueeze(1), m4[:, 1]).squeeze(1), quant_scale)
        b2 = b1 + _ste_q16(torch.bmm(a1.unsqueeze(1), m4[:, 2]).squeeze(1), quant_scale)
        a2 = a1 + _ste_q16(torch.bmm(b2.unsqueeze(1), m4[:, 3]).squeeze(1), quant_scale)
        return torch.cat([a2, b2], dim=-1)
    a1 = a - _ste_q16(torch.bmm(b.unsqueeze(1), m4[:, 3]).squeeze(1), quant_scale)
    b1 = b - _ste_q16(torch.bmm(a1.unsqueeze(1), m4[:, 2]).squeeze(1), quant_scale)
    a0 = a1 - _ste_q16(torch.bmm(b1.unsqueeze(1), m4[:, 1]).squeeze(1), quant_scale)
    b0 = b1 - _ste_q16(torch.bmm(a0.unsqueeze(1), m4[:, 0]).squeeze(1), quant_scale)
    return torch.cat([a0, b0], dim=-1)


class SingleTapeSL4CommutatorV49(nn.Module):
    """True S_clean=0, 0-byte-trace SL(2d) Q16 group-commutator block `[A(x_a), B(x_b)]`.

    Computes `C(A, B)(w) = B^{-1}(A^{-1}(B(A(w))))` on an arbitrary dirty Q16 tape `w_0`.
    Exact inverse is `C(B, A)(w) = A^{-1}(B^{-1}(A(B(w))))` -> literal `0.0` SHA-256 restore,
    ZERO clean bits, ZERO trace bytes, and purely LINEAR readout `head(w1 - w2)`!
    """

    def __init__(
        self,
        d_half: int = 4,
        shear_bound: float = 0.85,
        quant_scale: float = Q16_SCALE,
        mode: str = "commutator",
    ) -> None:
        super().__init__()
        self.d_half = int(d_half)
        self.d_total = 2 * self.d_half
        self.shear_bound = float(shear_bound)
        self.quant_scale = float(quant_scale)
        self.mode = str(mode)

        # Learned non-abelian generators G_A, G_B parameterized as 4-shear SL(2d) blocks
        # Scaled smoothly by scalar input x_a, x_b so x_a = 0 => A = I and x_b = 0 => B = I!
        scale = 0.35 / math.sqrt(max(1, self.d_half))
        self.gen_a = nn.Parameter(torch.randn(4, self.d_half, self.d_half, dtype=torch.float64) * scale)
        self.gen_b = nn.Parameter(torch.randn(4, self.d_half, self.d_half, dtype=torch.float64) * scale)
        self.e_init = nn.Parameter(torch.randn(1, self.d_total, dtype=torch.float64) * 0.6)
        # STRICTLY LINEAR readout (proves nonlinearity came from [A, B] on dirty tape, NOT readout!)
        self.head = nn.Linear(self.d_total, 2, dtype=torch.float64)

    def _ops(self, xa: torch.Tensor, xb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # xa, xb: (B, 1)
        ma = self.shear_bound * torch.tanh(xa.view(-1, 1, 1, 1) * self.gen_a.unsqueeze(0))
        mb = self.shear_bound * torch.tanh(xb.view(-1, 1, 1, 1) * self.gen_b.unsqueeze(0))
        return ma, mb

    def _forward_pass(self, w: torch.Tensor, ma: torch.Tensor, mb: torch.Tensor) -> torch.Tensor:
        if self.mode == "abelian_additive":
            # True Abelian 1-shear subgroup control (all upper-triangular shears commute, N^2 = 0!):
            # b' = b + Q(a @ (M_a0 + M_b0)) => strictly additive in (xa, xb), zero cross-term!
            dh = self.d_half
            a, b = w[:, :dh], w[:, dh:]
            m_ab = 0.5 * (ma[:, 0] + mb[:, 0])
            b1 = b + _ste_q16(torch.bmm(a.unsqueeze(1), m_ab).squeeze(1), self.quant_scale)
            return torch.cat([a, b1], dim=-1)
        # Full non-abelian group commutator: B^{-1} A^{-1} B A
        # Forward: w -> A(w) -> B(A(w)) -> A^{-1}(B(A(w))) -> B^{-1}(A^{-1}(B(A(w))))
        cur = _apply_sl4_single(w, ma, self.quant_scale, inverse=False)
        cur = _apply_sl4_single(cur, mb, self.quant_scale, inverse=False)
        cur = _apply_sl4_single(cur, ma, self.quant_scale, inverse=True)
        cur = _apply_sl4_single(cur, mb, self.quant_scale, inverse=True)
        return cur

    def _inverse_pass(self, w: torch.Tensor, ma: torch.Tensor, mb: torch.Tensor) -> torch.Tensor:
        if self.mode == "abelian_additive":
            dh = self.d_half
            a, b = w[:, :dh], w[:, dh:]
            m_ab = 0.5 * (ma[:, 0] + mb[:, 0])
            b0 = b - _ste_q16(torch.bmm(a.unsqueeze(1), m_ab).squeeze(1), self.quant_scale)
            return torch.cat([a, b0], dim=-1)
        # Exact inverse of B^{-1} A^{-1} B A is A^{-1} B^{-1} A B
        cur = _apply_sl4_single(w, mb, self.quant_scale, inverse=False)
        cur = _apply_sl4_single(cur, ma, self.quant_scale, inverse=False)
        cur = _apply_sl4_single(cur, mb, self.quant_scale, inverse=True)
        cur = _apply_sl4_single(cur, ma, self.quant_scale, inverse=True)
        return cur

    def catalytic_2pass(self, w0: torch.Tensor, xa: torch.Tensor, xb: torch.Tensor, run_uncompute: bool = True) -> Dict[str, torch.Tensor]:
        ma, mb = self._ops(xa, xb)
        e_q = _ste_q16(self.e_init, self.quant_scale)
        w1 = self._forward_pass(w0 + e_q, ma, mb)
        w_rec1 = w0
        if run_uncompute:
            with torch.no_grad():
                w_rec1 = self._inverse_pass(w1.detach(), ma.detach(), mb.detach()) - e_q.detach()
        w2 = self._forward_pass(w_rec1, ma, mb)
        w_rec2 = w_rec1
        if run_uncompute:
            with torch.no_grad():
                w_rec2 = self._inverse_pass(w2.detach(), ma.detach(), mb.detach())
        delta = w1 - w2
        return {
            "delta": delta,
            "logits": self.head(delta),
            "w1_dirty": w1,
            "w_rec1": w_rec1,
            "w_rec2": w_rec2,
        }


def run_exp3a_single_tape_commutator_xor(device: torch.device) -> Dict[str, Any]:
    """Experiment 3A: S_clean=0, 0-byte-trace SL(2d) commutator [A(x), B(y)] vs additive control on quadrant XOR."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(4930)

    def _gen_quadrant_xor(n: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Margin >= 0.15 away from axes so sign(xa * xb) is crisp & linearly inseparable!
        sa = rng.choice([-1.0, 1.0], size=(n, 1))
        sb = rng.choice([-1.0, 1.0], size=(n, 1))
        xa = sa * rng.uniform(0.25, 1.0, size=(n, 1))
        xb = sb * rng.uniform(0.25, 1.0, size=(n, 1))
        y = ((sa * sb) > 0).astype(np.int64).reshape(-1)
        return (
            torch.from_numpy(xa).to(device=device, dtype=torch.float64),
            torch.from_numpy(xb).to(device=device, dtype=torch.float64),
            torch.from_numpy(y).to(device=device, dtype=torch.long),
        )

    xa_tr, xb_tr, y_tr = _gen_quadrant_xor(512)
    xa_te, xb_te, y_te = _gen_quadrant_xor(512)

    arms: Dict[str, Any] = {}
    for arm_name, mode in (("abelian_additive_linear_head", "abelian_additive"), ("sl4_commutator_linear_head", "commutator")):
        torch.manual_seed(4931)
        model = SingleTapeSL4CommutatorV49(d_half=4, shear_bound=0.85, quant_scale=Q16_SCALE, mode=mode).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-2, weight_decay=1e-4)
        epochs = 160
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-4)

        ts0 = time.perf_counter()
        for _ in range(epochs):
            opt.zero_grad()
            w0 = _sample_q16(xa_tr.shape[0], 8, rng, device, scale=4.0)
            res = model.catalytic_2pass(w0, xa_tr, xb_tr, run_uncompute=True)
            loss = F.cross_entropy(res["logits"], y_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
        tr_sec = round(time.perf_counter() - ts0, 2)

        model.eval()
        with torch.no_grad():
            # Test on 8x OOD high-entropy dirty tape (scale=32.0)!
            w0_ood = _sample_q16(xa_te.shape[0], 8, rng, device, scale=32.0)
            res = model.catalytic_2pass(w0_ood, xa_te, xb_te, run_uncompute=True)
            acc = float((res["logits"].argmax(dim=-1) == y_te).double().mean().item())
            s1, e1 = _exact_sha256_match(w0_ood, res["w_rec1"])
            s2, e2 = _exact_sha256_match(w0_ood, res["w_rec2"])

            # Verify exact identity annihilation property: A=I or B=I => C(A, B) = I!
            zeros = torch.zeros_like(xa_te[:32])
            r_id_a = model.catalytic_2pass(w0_ood[:32], zeros, xb_te[:32], run_uncompute=True)
            r_id_b = model.catalytic_2pass(w0_ood[:32], xa_te[:32], zeros, run_uncompute=True)
            e_q = _ste_q16(model.e_init, Q16_SCALE)
            annih_a = float((r_id_a["delta"] - e_q).abs().max().item())
            annih_b = float((r_id_b["delta"] - e_q).abs().max().item())

            # Kill controls: Freeze-Tape (delta=0) & Skip-Cancel (raw w1_dirty on 8x OOD tape)
            frz_acc = float((model.head(torch.zeros_like(res["delta"])).argmax(dim=-1) == y_te).double().mean().item())
            skip_acc = float((model.head(res["w1_dirty"]).argmax(dim=-1) == y_te).double().mean().item())

        arms[arm_name] = {
            "unseen_quadrant_xor_acc": round(acc, 4),
            "restore_max_err_ood8x": max(e1, e2),
            "sha256_restore_ood8x": round(min(s1, s2), 4),
            "identity_annihilation_a_err": round(annih_a, 8),
            "identity_annihilation_b_err": round(annih_b, 8),
            "kill_freeze_tape": round(frz_acc, 4),
            "kill_skip_cancel_ood8x": round(skip_acc, 4),
            "clean_bits": 0,
            "trace_bytes": 0,
            "params": sum(p.numel() for p in model.parameters()),
            "train_sec": tr_sec,
        }

    comm = arms["sl4_commutator_linear_head"]
    abel = arms["abelian_additive_linear_head"]
    passed = bool(
        comm["unseen_quadrant_xor_acc"] >= 0.96
        and abel["unseen_quadrant_xor_acc"] <= 0.62
        and comm["restore_max_err_ood8x"] == 0.0
        and comm["sha256_restore_ood8x"] == 1.0
        and comm["identity_annihilation_a_err"] == 0.0
        and comm["identity_annihilation_b_err"] == 0.0
        and 0.35 <= comm["kill_freeze_tape"] <= 0.65
        and 0.35 <= comm["kill_skip_cancel_ood8x"] <= 0.65
    )
    return {
        "passed": passed,
        "arms": arms,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 2. Trace-Free Alternating Commutator-Feistel Adaptive SL(2d) Block (0-Byte Trace!)
# ---------------------------------------------------------------------------

class CommutatorFeistelSL4V49(nn.Module):
    """0-byte-trace alternating bilinear-commutator adaptive SL(2d) Q16 block.

    On each step t, reads `delta_a = a1 - a2` (invariant while updating b), computes
    bilinear commutator interaction `[A_k(x_t), B_k(delta_a)]` on the shear matrix
    applied identically to `(b1, b2)`, then reads `delta_b = b1 - b2` (invariant while
    updating a) to update `(a1, a2)`. Reverses with LITERAL 0 TRACE BYTES and 0.0 Q16
    SHA-256 restore error!
    """

    def __init__(
        self,
        n_vocab: int = 4,
        in_dim: int = 6,
        d_half: int = 5,
        hid_dim: int = 40,
        rounds: int = 2,
        out_dim: int = 25,
        shear_bound: float = 2.0,
        quant_scale: float = Q16_SCALE,
    ) -> None:
        super().__init__()
        self.d_half = int(d_half)
        self.d_total = 2 * self.d_half
        self.rounds = int(rounds)
        self.shear_bound = float(shear_bound)
        self.quant_scale = float(quant_scale)

        self.tok_emb = nn.Embedding(n_vocab, in_dim, dtype=torch.float64)
        self.e_init = nn.Parameter(torch.randn(1, self.d_total, dtype=torch.float64) * 0.5)

        # Bilinear commutator-coupled shear generators: M = U(x_t) V(delta_half) - V(delta_half) U(x_t) + direct(x_t, delta_half)
        dh2 = self.d_half * self.d_half
        self.x_to_u_a = nn.ModuleList([nn.Linear(in_dim, dh2, dtype=torch.float64) for _ in range(rounds)])
        self.d_to_v_a = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.d_half, hid_dim, dtype=torch.float64),
                nn.GELU(),
                nn.Linear(hid_dim, dh2, dtype=torch.float64),
            )
            for _ in range(rounds)
        ])
        self.x_to_u_b = nn.ModuleList([nn.Linear(in_dim, dh2, dtype=torch.float64) for _ in range(rounds)])
        self.d_to_v_b = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.d_half, hid_dim, dtype=torch.float64),
                nn.GELU(),
                nn.Linear(hid_dim, dh2, dtype=torch.float64),
            )
            for _ in range(rounds)
        ])
        self.direct_a = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim + self.d_half, hid_dim, dtype=torch.float64),
                nn.GELU(),
                nn.Linear(hid_dim, dh2, dtype=torch.float64),
            )
            for _ in range(rounds)
        ])
        self.direct_b = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim + self.d_half, hid_dim, dtype=torch.float64),
                nn.GELU(),
                nn.Linear(hid_dim, dh2, dtype=torch.float64),
            )
            for _ in range(rounds)
        ])

        init_s = 0.05 / math.sqrt(max(1, hid_dim))
        for mlist in (self.d_to_v_a, self.d_to_v_b, self.direct_a, self.direct_b):
            for seq in mlist:
                nn.init.normal_(seq[-1].weight, std=init_s)
                nn.init.zeros_(seq[-1].bias)
        self.head = nn.Linear(self.d_total, out_dim, dtype=torch.float64)

    def _shear_ab(self, r: int, xt: torch.Tensor, da: torch.Tensor) -> torch.Tensor:
        bsz = xt.shape[0]
        dh = self.d_half
        da_b = torch.tanh(da)
        u = self.x_to_u_a[r](xt).view(bsz, dh, dh)
        v = self.d_to_v_a[r](da_b).view(bsz, dh, dh)
        # Lie-algebra commutator [U(x_t), V(tanh(delta_a))] / sqrt(dh) plus direct coupling!
        comm = (torch.bmm(u, v) - torch.bmm(v, u)) / math.sqrt(float(dh))
        direct = self.direct_a[r](torch.cat([xt, da_b], dim=-1)).view(bsz, dh, dh)
        return self.shear_bound * torch.tanh(comm + direct)

    def _shear_ba(self, r: int, xt: torch.Tensor, db: torch.Tensor) -> torch.Tensor:
        bsz = xt.shape[0]
        dh = self.d_half
        db_b = torch.tanh(db)
        u = self.x_to_u_b[r](xt).view(bsz, dh, dh)
        v = self.d_to_v_b[r](db_b).view(bsz, dh, dh)
        comm = (torch.bmm(u, v) - torch.bmm(v, u)) / math.sqrt(float(dh))
        direct = self.direct_b[r](torch.cat([xt, db_b], dim=-1)).view(bsz, dh, dh)
        return self.shear_bound * torch.tanh(comm + direct)

    def forward_catalytic(
        self,
        w0: torch.Tensor,
        x_seq: torch.Tensor,
        run_uncompute: bool = True,
        shuffle_gate: bool = False,
    ) -> Dict[str, Any]:
        x_emb = self.tok_emb(x_seq)
        bsz, t_steps, _ = x_emb.shape
        dh = self.d_half
        e_q = _ste_q16(self.e_init, self.quant_scale)
        w1 = w0 + e_q
        w2 = w0.clone()
        a1, b1 = w1[:, :dh], w1[:, dh:]
        a2, b2 = w2[:, :dh], w2[:, dh:]

        for t in range(t_steps):
            xt = x_emb[:, t, :]
            for r in range(self.rounds):
                da = a1 - a2
                if shuffle_gate and bsz > 1:
                    da = torch.roll(da, shifts=1, dims=0)
                m_ab = self._shear_ab(r, xt, da)
                b1 = b1 + _ste_q16(torch.bmm(a1.unsqueeze(1), m_ab).squeeze(1), self.quant_scale)
                b2 = b2 + _ste_q16(torch.bmm(a2.unsqueeze(1), m_ab).squeeze(1), self.quant_scale)

                db = b1 - b2
                if shuffle_gate and bsz > 1:
                    db = torch.roll(db, shifts=1, dims=0)
                m_ba = self._shear_ba(r, xt, db)
                a1 = a1 + _ste_q16(torch.bmm(b1.unsqueeze(1), m_ba).squeeze(1), self.quant_scale)
                a2 = a2 + _ste_q16(torch.bmm(b2.unsqueeze(1), m_ba).squeeze(1), self.quant_scale)

        w1_end = torch.cat([a1, b1], dim=-1)
        w2_end = torch.cat([a2, b2], dim=-1)
        w_rec1, w_rec2 = w1_end.detach(), w2_end.detach()

        if run_uncompute:
            with torch.no_grad():
                ra1, rb1 = w_rec1[:, :dh].clone(), w_rec1[:, dh:].clone()
                ra2, rb2 = w_rec2[:, :dh].clone(), w_rec2[:, dh:].clone()
                xe_d = x_emb.detach()
                for t in range(t_steps - 1, -1, -1):
                    xt = xe_d[:, t, :]
                    for r in range(self.rounds - 1, -1, -1):
                        db = rb1 - rb2
                        if shuffle_gate and bsz > 1:
                            db = torch.roll(db, shifts=1, dims=0)
                        m_ba = self._shear_ba(r, xt, db)
                        ra1 = ra1 - _ste_q16(torch.bmm(rb1.unsqueeze(1), m_ba).squeeze(1), self.quant_scale)
                        ra2 = ra2 - _ste_q16(torch.bmm(rb2.unsqueeze(1), m_ba).squeeze(1), self.quant_scale)

                        da = ra1 - ra2
                        if shuffle_gate and bsz > 1:
                            da = torch.roll(da, shifts=1, dims=0)
                        m_ab = self._shear_ab(r, xt, da)
                        rb1 = rb1 - _ste_q16(torch.bmm(ra1.unsqueeze(1), m_ab).squeeze(1), self.quant_scale)
                        rb2 = rb2 - _ste_q16(torch.bmm(ra2.unsqueeze(1), m_ab).squeeze(1), self.quant_scale)
                w_rec1 = torch.cat([ra1, rb1], dim=-1) - e_q.detach()
                w_rec2 = torch.cat([ra2, rb2], dim=-1)

        delta = w1_end - w2_end
        return {
            "delta": delta,
            "logits": self.head(delta),
            "w1_dirty": w1_end,
            "w_rec1": w_rec1,
            "w_rec2": w_rec2,
            "trace_bytes": 0,
        }


# ---------------------------------------------------------------------------
# 3. Parameter-Matched RTX 3060 PyTorch Transformer Baseline
# ---------------------------------------------------------------------------

class MatchedTransformerS5(nn.Module):
    """Parameter-matched causal PyTorch Transformer baseline on RTX 3060 (irreversible)."""

    def __init__(self, n_vocab: int = 4, d_model: int = 32, nhead: int = 4, num_layers: int = 2, max_len: int = 32) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(n_vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model, dropout=0.0,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 25)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        bsz, t_steps = x_seq.shape
        pos = torch.arange(t_steps, device=x_seq.device).unsqueeze(0).expand(bsz, t_steps)
        h = self.tok_emb(x_seq) + self.pos_emb(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(t_steps, device=x_seq.device)
        out = self.encoder(h, mask=mask, is_causal=True)
        return self.head(out[:, -1, :])


# ---------------------------------------------------------------------------
# 4. Experiment 3B: Head-to-Head Adaptive S_5 + Transformer O(T^2) vs Triton O(1) VRAM Race
# ---------------------------------------------------------------------------

def run_exp3b_adaptive_s5_and_transformer_race(device: torch.device) -> Dict[str, Any]:
    """Compare Triton Oblivious, Pebbled Lockstep, Commutator-Feistel, & Matched Transformer on Adaptive S_5."""
    import core_wall2_harness as w2h  # noqa: PLC0415
    from EIGEN_HOLO.eigen_buddy.core import EigenBuddyV4  # noqa: PLC0415

    t0 = time.perf_counter()
    rng = np.random.default_rng(4940)
    gens = (w2h.S5.gL0, w2h.S5.gL1, w2h.S5.gR0, w2h.S5.gR1)

    def _adaptive_target(w_ids: Sequence[int]) -> Tuple[int, ...]:
        q = w2h.S5.id_elem
        for gid in w_ids:
            eff_gid = gid ^ int(w2h.S5.nlL[q])
            q = w2h.S5.mul[q][gens[eff_gid]]
        return w2h.S5.perms[q]

    all_l5 = [((c) & 3, (c >> 2) & 3, (c >> 4) & 3, (c >> 6) & 3, (c >> 8) & 3) for c in range(1024)]
    p5 = rng.permutation(1024)
    tr_l5 = [all_l5[i] for i in p5[:768]]
    te_l5 = [all_l5[i] for i in p5[768:]]
    if not set(tr_l5).isdisjoint(set(te_l5)):
        raise RuntimeError("Disjoint L=5 train/test invariant violated!")

    tr_l1 = [(g,) for g in range(4)]
    tr_l2 = [(a, b) for a in range(4) for b in range(4)]
    tr_l3 = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
    tr_l4 = [((c) & 3, (c >> 2) & 3, (c >> 4) & 3, (c >> 6) & 3) for c in range(256)]
    te_l6 = [tuple(int(x) for x in rng.integers(0, 4, size=6)) for _ in range(256)]
    te_l8 = [tuple(int(x) for x in rng.integers(0, 4, size=8)) for _ in range(256)]

    def _pack(ws: Sequence[Tuple[int, ...]]) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(ws, dtype=torch.long, device=device),
            torch.tensor([_adaptive_target(w) for w in ws], dtype=torch.long, device=device),
        )

    b_tr = [(*_pack(tr_l1), 1.0), (*_pack(tr_l2), 1.2), (*_pack(tr_l3), 1.5), (*_pack(tr_l4), 2.0), (*_pack(tr_l5), 3.0)]
    te5_t, te5_y = _pack(te_l5)
    te6_t, te6_y = _pack(te_l6)
    te8_t, te8_y = _pack(te_l8)

    def _acc(logits: torch.Tensor, y: torch.Tensor) -> Tuple[float, float]:
        pr = logits.view(-1, 5, 5).argmax(dim=-1)
        ex = float((pr == y).all(dim=-1).double().mean().item())
        sl = float((pr == y).double().mean().item())
        return round(ex, 4), round(sl, 4)

    arms: Dict[str, Any] = {}

    # --- Arm 1: Triton-Fused EBv4 Oblivious (c = 0, 0-byte trace) ---
    torch.manual_seed(4941)
    m_obliv = EigenBuddyV4(
        in_dim=6, d_half=5, c_clean=0, hid_dim=40, out_dim=25, n_vocab=4,
        shear_bound=2.5, quant_scale=Q16_SCALE, use_translation=False,
    ).to(device)
    opt1 = torch.optim.AdamW(m_obliv.parameters(), lr=1.2e-2, weight_decay=1e-4)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=200, eta_min=2e-4)
    ts0 = time.perf_counter()
    for _ in range(200):
        opt1.zero_grad()
        loss = torch.tensor(0.0, dtype=torch.float64, device=device)
        for bt, by, wt in b_tr:
            w0 = _sample_q16(bt.shape[0], 10, rng, device, scale=4.0)
            res = fused_catalytic_2pass(m_obliv, w0, bt, run_uncompute=True)
            loss = loss + wt * F.cross_entropy(res["logits"].view(-1, 5, 5).reshape(-1, 5), by.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_obliv.parameters(), 2.0)
        opt1.step()
        sch1.step()
    tr1_s = round(time.perf_counter() - ts0, 2)
    m_obliv.eval()
    with torch.no_grad():
        w0_5 = _sample_q16(te5_t.shape[0], 10, rng, device, scale=4.0)
        r5 = fused_catalytic_2pass(m_obliv, w0_5, te5_t, run_uncompute=True)
        ex5, sl5 = _acc(r5["logits"], te5_y)
        s1, e1 = _exact_sha256_match(w0_5, r5["w_rec1"])
        s2, e2 = _exact_sha256_match(w0_5, r5["w_rec2"])
        ex6, _ = _acc(fused_catalytic_2pass(m_obliv, _sample_q16(te6_t.shape[0], 10, rng, device), te6_t, run_uncompute=False)["logits"], te6_y)
        ex8, _ = _acc(fused_catalytic_2pass(m_obliv, _sample_q16(te8_t.shape[0], 10, rng, device), te8_t, run_uncompute=False)["logits"], te8_y)
    arms["triton_ebv4_oblivious_c0"] = {
        "params": m_obliv.count_params(),
        "unseen_l5_exact": ex5,
        "unseen_l5_slot": sl5,
        "zeroshot_l6_exact": ex6,
        "zeroshot_l8_exact": ex8,
        "restore_max_err": max(e1, e2),
        "sha256_restore": round(min(s1, s2), 4),
        "joint_l5_exact_and_restore": ex5 if (max(e1, e2) == 0.0 and min(s1, s2) == 1.0) else 0.0,
        "trace_regime": "O(1) 0-byte trace",
        "train_sec": tr1_s,
    }

    # --- Arm 2: EBv4 Full-State Lockstep Adaptive (c = 8) + O(log T) Bennett Pebbled Uncompute ---
    torch.manual_seed(4942)
    m_peb = EigenBuddyV4(
        in_dim=6, d_half=5, c_clean=8, hid_dim=40, out_dim=25, n_vocab=4,
        shear_bound=2.5, quant_scale=Q16_SCALE, use_translation=False,
    ).to(device)
    opt2 = torch.optim.AdamW(m_peb.parameters(), lr=1.2e-2, weight_decay=1e-4)
    ep2 = 340
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ep2, eta_min=2e-4)
    ts0 = time.perf_counter()
    for _ in range(ep2):
        opt2.zero_grad()
        loss = torch.tensor(0.0, dtype=torch.float64, device=device)
        for bt, by, wt in b_tr:
            w0 = _sample_q16(bt.shape[0], 10, rng, device, scale=4.0)
            res = m_peb.catalytic_lockstep_adaptive(w0, bt, run_uncompute=False)
            loss = loss + wt * F.cross_entropy(res["logits"].view(-1, 5, 5).reshape(-1, 5), by.reshape(-1))
            if bt.shape[1] == 4:
                loss = loss + 0.25 * m_peb.block.orthogonality_loss(res["u_seq"][:, -1, :])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_peb.parameters(), 2.0)
        opt2.step()
        sch2.step()
    tr2_s = round(time.perf_counter() - ts0, 2)
    m_peb.eval()
    with torch.no_grad():
        w0_5 = _sample_q16(te5_t.shape[0], 10, rng, device, scale=4.0)
        r5 = pebbled_lockstep_adaptive_v49(m_peb, w0_5, te5_t, run_uncompute=True, shuffle_gate=False)
        r5_shuf = pebbled_lockstep_adaptive_v49(m_peb, w0_5, te5_t, run_uncompute=True, shuffle_gate=True)
        ex5, sl5 = _acc(r5["logits"], te5_y)
        ex5_shuf, _ = _acc(r5_shuf["logits"], te5_y)
        s1, e1 = _exact_sha256_match(w0_5, r5["w_rec1"])
        s2, e2 = _exact_sha256_match(w0_5, r5["w_rec2"])
        ex6, _ = _acc(pebbled_lockstep_adaptive_v49(m_peb, _sample_q16(te6_t.shape[0], 10, rng, device), te6_t, run_uncompute=True)["logits"], te6_y)
        r8 = pebbled_lockstep_adaptive_v49(m_peb, _sample_q16(te8_t.shape[0], 10, rng, device), te8_t, run_uncompute=True)
        ex8, _ = _acc(r8["logits"], te8_y)
    arms["ebv4_lockstep_pebbled_ologt_c8"] = {
        "params": m_peb.count_params(),
        "unseen_l5_exact": ex5,
        "unseen_l5_slot": sl5,
        "zeroshot_l6_exact": ex6,
        "zeroshot_l8_exact": ex8,
        "shuffle_gate_kill_l5_exact": ex5_shuf,
        "restore_max_err": max(e1, e2),
        "sha256_restore": round(min(s1, s2), 4),
        "joint_l5_exact_and_restore": ex5 if (max(e1, e2) == 0.0 and min(s1, s2) == 1.0) else 0.0,
        "l8_max_pebbles": r8["pebble_stats"]["max_pebbles"],
        "trace_regime": "O(log T) Bennett pebbles (0 saved u_trace)",
        "train_sec": tr2_s,
    }

    # --- Arm 3: Commutator-Feistel Adaptive SL(10) (0-byte trace!) ---
    torch.manual_seed(4943)
    m_cf = CommutatorFeistelSL4V49(
        n_vocab=4, in_dim=6, d_half=5, hid_dim=32, rounds=2, out_dim=25, shear_bound=0.75, quant_scale=Q16_SCALE
    ).to(device)
    opt3 = torch.optim.AdamW(m_cf.parameters(), lr=1.0e-2, weight_decay=1e-4)
    ep3 = 340
    sch3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=ep3, eta_min=2e-4)
    ts0 = time.perf_counter()
    for _ in range(ep3):
        opt3.zero_grad()
        loss = torch.tensor(0.0, dtype=torch.float64, device=device)
        for bt, by, wt in b_tr:
            w0 = _sample_q16(bt.shape[0], 10, rng, device, scale=4.0)
            res = m_cf.forward_catalytic(w0, bt, run_uncompute=False)
            loss = loss + wt * F.cross_entropy(res["logits"].view(-1, 5, 5).reshape(-1, 5), by.reshape(-1))
            # Mild norm stability keeps deep Q16 tapes well inside exact float64 lattice (|w| << 2^37)
            loss = loss + 0.02 * F.relu(res["delta"].pow(2).mean() - 4.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_cf.parameters(), 1.5)
        opt3.step()
        sch3.step()
    tr3_s = round(time.perf_counter() - ts0, 2)
    m_cf.eval()
    with torch.no_grad():
        w0_5 = _sample_q16(te5_t.shape[0], 10, rng, device, scale=4.0)
        w0_5b = _sample_q16(te5_t.shape[0], 10, rng, device, scale=4.0)
        r5 = m_cf.forward_catalytic(w0_5, te5_t, run_uncompute=True, shuffle_gate=False)
        r5b = m_cf.forward_catalytic(w0_5b, te5_t, run_uncompute=False, shuffle_gate=False)
        r5_shuf = m_cf.forward_catalytic(w0_5, te5_t, run_uncompute=True, shuffle_gate=True)
        ex5, sl5 = _acc(r5["logits"], te5_y)
        ex5_shuf, _ = _acc(r5_shuf["logits"], te5_y)
        s1, e1 = _exact_sha256_match(w0_5, r5["w_rec1"])
        s2, e2 = _exact_sha256_match(w0_5, r5["w_rec2"])
        w0_leak = float((r5["delta"] - r5b["delta"]).abs().max().item())
        ex6, _ = _acc(m_cf.forward_catalytic(_sample_q16(te6_t.shape[0], 10, rng, device), te6_t, run_uncompute=True)["logits"], te6_y)
        ex8, _ = _acc(m_cf.forward_catalytic(_sample_q16(te8_t.shape[0], 10, rng, device), te8_t, run_uncompute=True)["logits"], te8_y)
    arms["commutator_feistel_tracefree_0bytes"] = {
        "params": sum(p.numel() for p in m_cf.parameters()),
        "unseen_l5_exact": ex5,
        "unseen_l5_slot": sl5,
        "zeroshot_l6_exact": ex6,
        "zeroshot_l8_exact": ex8,
        "shuffle_gate_kill_l5_exact": ex5_shuf,
        "restore_max_err": max(e1, e2),
        "sha256_restore": round(min(s1, s2), 4),
        "w0_shadow_leak_max": round(w0_leak, 6),
        "joint_l5_exact_and_restore": ex5 if (max(e1, e2) == 0.0 and min(s1, s2) == 1.0) else 0.0,
        "trace_bytes": 0,
        "trace_regime": "O(1) 0-byte trace (twin-tape Lie-commutator Feistel)",
        "train_sec": tr3_s,
    }

    # --- Arm 4: Parameter-Matched RTX 3060 PyTorch Transformer (Irreversible Baseline!) ---
    # Size d_model=40, nhead=4, 2 layers (~27k params, matching Commutator-Feistel & EBv4 closely!)
    torch.manual_seed(4944)
    m_tf = MatchedTransformerS5(n_vocab=4, d_model=40, nhead=4, num_layers=2, max_len=32).to(device)
    opt4 = torch.optim.AdamW(m_tf.parameters(), lr=6e-3, weight_decay=1e-4)
    ep4 = 360
    sch4 = torch.optim.lr_scheduler.CosineAnnealingLR(opt4, T_max=ep4, eta_min=2e-4)
    ts0 = time.perf_counter()
    for _ in range(ep4):
        opt4.zero_grad()
        loss = torch.tensor(0.0, dtype=torch.float32, device=device)
        for bt, by, wt in b_tr:
            lg = m_tf(bt)
            loss = loss + wt * F.cross_entropy(lg.view(-1, 5, 5).reshape(-1, 5), by.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_tf.parameters(), 2.0)
        opt4.step()
        sch4.step()
    tr4_s = round(time.perf_counter() - ts0, 2)
    m_tf.eval()
    with torch.no_grad():
        ex5_tf, sl5_tf = _acc(m_tf(te5_t), te5_y)
        ex6_tf, _ = _acc(m_tf(te6_t), te6_y)
        ex8_tf, _ = _acc(m_tf(te8_t), te8_y)
    arms["matched_transformer_irreversible"] = {
        "params": sum(p.numel() for p in m_tf.parameters()),
        "unseen_l5_exact": ex5_tf,
        "unseen_l5_slot": sl5_tf,
        "zeroshot_l6_exact": ex6_tf,
        "zeroshot_l8_exact": ex8_tf,
        "restore_max_err": None,
        "sha256_restore": 0.0,
        "joint_l5_exact_and_restore": 0.0,
        "trace_regime": "Irreversible O(T^2) attention (destroys dirty tape W_0)",
        "train_sec": tr4_s,
    }

    # --- Head-to-Head Peak VRAM & Step-Time Scaling Race (T = 16, 64, 256, 512) ---
    # Clean VRAM measurement after clearing training models
    del m_obliv, m_peb, m_cf, m_tf, opt1, opt2, opt3, opt4
    if device.type == "cuda":
        torch.cuda.empty_cache()

    vram_race: List[Dict[str, Any]] = []
    if device.type == "cuda":
        from EIGEN_HOLO.eigen_buddy.core import ContinuousShearSL4BlockV4  # noqa: PLC0415

        bsz_r = 32
        for depth_t in (16, 64, 256, 512):
            # (a) Triton-fused O(1) EBv4 (d_total=64, float32 for direct VRAM parity with Transformer d=64)
            blk_f = ContinuousShearSL4BlockV4(
                cond_dim=8, d_half=32, hid_dim=64, quant_scale=0.0, use_translation=False, shared_shear=True, dtype=torch.float32
            ).to(device)
            wf = torch.randn(bsz_r, 64, dtype=torch.float32, device=device)
            uf = torch.zeros(bsz_r, depth_t, 8, dtype=torch.float32, device=device)
            # Warmup
            yw = fused_rollout_sl4(wf.clone().requires_grad_(True), uf, blk_f, apply_translation=False)
            yw.pow(2).mean().backward()
            del yw
            blk_f.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            t_tr0 = time.perf_counter()
            yt = fused_rollout_sl4(wf.clone().requires_grad_(True), uf, blk_f, apply_translation=False)
            yt.pow(2).mean().backward()
            torch.cuda.synchronize(device)
            triton_ms = (time.perf_counter() - t_tr0) * 1000.0
            triton_vram = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            del blk_f, wf, uf, yt
            torch.cuda.empty_cache()

            # (b) Matched 2-layer PyTorch Transformer (d_model=64, nhead=4, float32)
            enc_l = nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True, norm_first=True
            )
            tf_r = nn.TransformerEncoder(enc_l, num_layers=2, enable_nested_tensor=False).to(device)
            x_tf = torch.randn(bsz_r, depth_t, 64, dtype=torch.float32, device=device, requires_grad=True)
            # Warmup
            tf_r(x_tf).pow(2).mean().backward()
            tf_r.zero_grad(set_to_none=True)
            x_tf.grad = None
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            t_tf0 = time.perf_counter()
            y_tf = tf_r(x_tf)
            y_tf.pow(2).mean().backward()
            torch.cuda.synchronize(device)
            tf_ms = (time.perf_counter() - t_tf0) * 1000.0
            tf_vram = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            del tf_r, x_tf, y_tf
            torch.cuda.empty_cache()

            vram_race.append({
                "T": depth_t,
                "triton_ebv4_o1_vram_mib": round(triton_vram, 2),
                "transformer_o_t2_vram_mib": round(tf_vram, 2),
                "vram_advantage_x": round(tf_vram / max(1e-6, triton_vram), 2),
                "triton_ebv4_step_ms": round(triton_ms, 2),
                "transformer_step_ms": round(tf_ms, 2),
            })

    peb_arm = arms["ebv4_lockstep_pebbled_ologt_c8"]
    cf_arm = arms["commutator_feistel_tracefree_0bytes"]
    obl_arm = arms["triton_ebv4_oblivious_c0"]
    passed = bool(
        peb_arm["restore_max_err"] == 0.0
        and peb_arm["sha256_restore"] == 1.0
        and peb_arm["unseen_l5_exact"] >= obl_arm["unseen_l5_exact"] + 0.30
        and peb_arm["unseen_l5_exact"] > peb_arm["shuffle_gate_kill_l5_exact"] + 0.30
        and cf_arm["restore_max_err"] == 0.0
        and cf_arm["sha256_restore"] == 1.0
        and cf_arm["trace_bytes"] == 0
        and cf_arm["w0_shadow_leak_max"] < 0.05
        and cf_arm["unseen_l5_exact"] >= obl_arm["unseen_l5_exact"] + 0.08
        and cf_arm["unseen_l5_exact"] > cf_arm["shuffle_gate_kill_l5_exact"] + 0.15
        and (not vram_race or vram_race[-1]["vram_advantage_x"] >= 5.0)
    )
    return {
        "passed": passed,
        "device": str(device),
        "split": "strictly disjoint 768 train / 256 unseen L=5 + 256 zero-shot L=6 + 256 zero-shot L=8",
        "arms": arms,
        "vram_race_d64_B32": vram_race,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    import json
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        dev = torch.device(meta["device"])
        with gov.gpu_turn():
            e3a = run_exp3a_single_tape_commutator_xor(dev)
            e3b = run_exp3b_adaptive_s5_and_transformer_race(dev)
        print(json.dumps({"meta": meta, "exp3a_commutator_xor": e3a, "exp3b_adaptive_s5_and_tf_race": e3b}, indent=2))
    finally:
        gov.release()
