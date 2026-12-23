#!/usr/bin/env python3
"""model.py - EigenBuddy-1M: ~1M-parameter Complex-Phase Torus & Compass OS Controller.

Architecture highlights:
  - Operates natively on unit-circle complex phases (cos(theta), sin(theta)) from .holo v4 T^128.
  - TorusPhaseInteraction explicitly computes complex conjugate phase-binding Re/Im(z_q * conj(z_s))
    between the query phasor and every candidate .holo page slot, preserving circular phase geometry.
  - 4 Torus-Transformer blocks (d_model=144, n_heads=6 -> ~1.12M parameters, ~4.29 MiB serialized).
  - Three unified heads:
      1. route_logits   [B, K]  : Multi-hop .holo page pointer (Page A -> Page B -> Page C)
      2. policy_logits  [B, 4]  : Compass Knowability decision (ACT, PROBE, ABSTAIN_CONFLICT, ABSTAIN_MISSING)
      3. arith_logits   [B, 64] : Exact Z/64Z modular & catalytic ring arithmetic ((d + a) - d, a + b, a - b)
  - Trains and runs cleanly on CPU (0% GPU!) or tiny VRAM (<1 GB), serializes straight into .holo v4!
"""
from __future__ import annotations

import io
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

TORUS_DIM = 128
SLOT_SCALARS = 8   # [torus_sim, idf_sim, credit, fresh_flag, read_flag, hop_idx, polarity, gap_norm]
N_SLOTS = 8
N_POLICIES = 4     # 0=ACT, 1=PROBE, 2=ABSTAIN_CONFLICT, 3=ABSTAIN_MISSING
ARITH_MOD = 64

POLICY_NAMES = ("ACT", "PROBE", "ABSTAIN_CONFLICT", "ABSTAIN_MISSING")


class TorusPhaseEncoder(nn.Module):
    """Maps angles theta in (-pi, pi] onto unit-circle complex coordinates (cos, sin) + learned phase rotation."""

    def __init__(self, torus_dim: int, d_model: int) -> None:
        super().__init__()
        self.torus_dim = torus_dim
        # Learned phase offsets on T^torus_dim (unit-norm preserving!)
        self.phase_shift = nn.Parameter(torch.zeros(torus_dim))
        self.proj = nn.Linear(torus_dim * 2, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        shifted = theta + self.phase_shift
        z = torch.cat([torch.cos(shifted), torch.sin(shifted)], dim=-1)
        return self.norm(self.proj(z))


class TorusTransformerBlock(nn.Module):
    """Compact Pre-LN Transformer block with phase-gated residual MLP."""

    def __init__(self, d_model: int = 192, n_heads: int = 6, mlp_mult: int = 2) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.n2 = nn.LayerNorm(d_model)
        hidden = d_model * mlp_mult
        self.w_gate = nn.Linear(d_model, hidden)
        self.w_val = nn.Linear(d_model, hidden)
        self.w_out = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        a_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + a_out
        h2 = self.n2(x)
        # Phase-bounded sinusoidal-SiLU gate keeps activations smooth on torus features
        g = F.silu(self.w_gate(h2)) * torch.cos(0.25 * self.w_val(h2))
        x = x + self.w_out(g)
        return x


class EigenBuddyTorus1M(nn.Module):
    """~1.08M-parameter unified Complex-Phase Torus & Compass OS Controller."""

    def __init__(
        self,
        torus_dim: int = TORUS_DIM,
        d_model: int = 144,
        n_heads: int = 6,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.torus_dim = torus_dim
        self.d_model = d_model

        self.q_torus = TorusPhaseEncoder(torus_dim, d_model)
        # Slot input: slot_phase (2*D) + conjugate phase difference (cos/sin(q-s) = 2*D) + scalar signals
        self.slot_proj = nn.Sequential(
            nn.Linear(torus_dim * 4 + SLOT_SCALARS, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # Global Compass summary token: summarizes top-1, top-2, gap, max_conflict, unread_count, fresh_count
        self.cls_proj = nn.Sequential(
            nn.Linear(12, d_model),
            nn.LayerNorm(d_model),
        )

        # Native Z/64Z Complex-Phase Torus Arithmetic Encoder:
        #   Uses exact unit-circle harmonics on (a, b, d_tape) + complex phase products (z_a * z_b, z_a * conj(z_b),
        #   catalytic (z_d * z_a) * conj(z_d)) so modular & catalytic ring arithmetic is native torus geometry!
        self.arith_harmonics = (1, 2, 4, 8, 16)
        nh = len(self.arith_harmonics)
        arith_in = 6 * 2 * nh + 4  # a, b, d, a+b, a-b, cat_peel=(d+a)-d harmonics + 4 op one-hot
        self.arith_enc = nn.Sequential(
            nn.Linear(arith_in, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        self.blocks = nn.ModuleList([TorusTransformerBlock(d_model, n_heads, mlp_mult=2) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

        # Head 1: Multi-hop page router [B, K]
        self.route_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        # Head 2: Compass Knowability policy [B, 4]
        self.policy_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, N_POLICIES),
        )
        # Head 3: Exact Z/64Z catalytic ring arithmetic [B, 64]
        self.arith_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, ARITH_MOD),
        )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _encode_ring_angles(self, vals: torch.Tensor) -> torch.Tensor:
        # vals: [B] integer in 0..63 -> unit-circle multi-harmonic phasors
        base = vals.float().unsqueeze(-1) * (2.0 * math.pi / float(ARITH_MOD))
        parts = []
        for h in self.arith_harmonics:
            ang = base * float(h)
            parts.append(torch.cos(ang))
            parts.append(torch.sin(ang))
        return torch.cat(parts, dim=-1)

    def forward_os(
        self,
        q_theta: torch.Tensor,       # [B, D]
        slot_theta: torch.Tensor,    # [B, K, D]
        slot_scalars: torch.Tensor,  # [B, K, 8]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for .holo Torus routing + Compass epistemic policy."""
        bsz, k_slots, _ = slot_theta.shape
        q_tok = self.q_torus(q_theta).unsqueeze(1)  # [B, 1, d_model]

        # Explicit complex conjugate phase binding: z_q * conj(z_s) = e^{i*(q - s)} on T^D
        q_exp = q_theta.unsqueeze(1).expand(-1, k_slots, -1)
        delta = q_exp - slot_theta
        slot_in = torch.cat(
            [
                torch.cos(slot_theta),
                torch.sin(slot_theta),
                torch.cos(delta),
                torch.sin(delta),
                slot_scalars,
            ],
            dim=-1,
        )
        s_toks = self.slot_proj(slot_in)  # [B, K, d_model]

        # Order-invariant Compass evidence summary features computed from slot_scalars
        sim = slot_scalars[:, :, 0]
        idf = slot_scalars[:, :, 1]
        cred = slot_scalars[:, :, 2]
        fresh = slot_scalars[:, :, 3]
        read_f = slot_scalars[:, :, 4]
        pol = slot_scalars[:, :, 6]
        eff = (0.55 * sim + 0.45 * idf + 0.2 * cred) * fresh
        top2_vals, _ = torch.topk(eff, k=min(2, k_slots), dim=-1)
        top1 = top2_vals[:, 0]
        top2 = top2_vals[:, 1] if k_slots >= 2 else torch.zeros_like(top1)
        gap = top1 - top2
        # Check strong positive vs strong negative polarity evidence (conflict signal)
        pos_max = (eff * (pol > 0.25).float()).max(dim=-1).values
        neg_max = (eff * (pol < -0.25).float()).max(dim=-1).values
        conflict_prod = pos_max * neg_max
        unread_hi = ((eff > 0.25) & (read_f < 0.5)).float().mean(dim=-1)
        read_hi = ((eff > 0.25) & (read_f > 0.5)).float().mean(dim=-1)
        fresh_ratio = fresh.mean(dim=-1)
        mean_eff = eff.mean(dim=-1)
        std_eff = eff.std(dim=-1, unbiased=False)
        cls_feats = torch.stack(
            [top1, top2, gap, pos_max, neg_max, conflict_prod, unread_hi, read_hi, fresh_ratio, mean_eff, std_eff, eff.min(dim=-1).values],
            dim=-1,
        )
        cls_tok = self.cls_proj(cls_feats).unsqueeze(1)  # [B, 1, d_model]

        seq = torch.cat([cls_tok, q_tok, s_toks], dim=1)  # [B, 2+K, d_model]
        for blk in self.blocks:
            seq = blk(seq)
        seq = self.final_norm(seq)

        cls_out = seq[:, 0, :]       # [B, d_model]
        q_out = seq[:, 1, :]         # [B, d_model]
        s_out = seq[:, 2:, :]        # [B, K, d_model]

        # Policy head sees both global CLS & query context
        policy_logits = self.policy_head(torch.cat([cls_out, q_out], dim=-1))

        # Route head scores each candidate slot conditioned on global CLS
        cls_exp = cls_out.unsqueeze(1).expand(-1, k_slots, -1)
        route_logits = self.route_head(torch.cat([s_out, cls_exp], dim=-1)).squeeze(-1)
        return route_logits, policy_logits

    def _torus_mul_pairs(self, z1: torch.Tensor, z2: torch.Tensor, conj_z2: bool = False) -> torch.Tensor:
        # z1, z2: [B, 2*H] interleaved (cos_h, sin_h) -> exact complex unit-circle product z1 * z2 (or conj)!
        c1, s1 = z1[:, 0::2], z1[:, 1::2]
        c2, s2 = z2[:, 0::2], z2[:, 1::2]
        if conj_z2:
            s2 = -s2
        re = c1 * c2 - s1 * s2
        im = c1 * s2 + s1 * c2
        out = torch.empty_like(z1)
        out[:, 0::2] = re
        out[:, 1::2] = im
        return out

    def forward_arith(
        self, a: torch.Tensor, b: torch.Tensor, d_tape: torch.Tensor, op_id: torch.Tensor
    ) -> torch.Tensor:
        """Exact Z/64Z catalytic ring arithmetic head using native unit-circle complex multiplication:
           op 0: (a + b) mod 64
           op 1: (a - b) mod 64
           op 2: catalytic peel ((d_tape + a) - d_tape + b) mod 64 == (a + b) mod 64
           op 3: catalytic diff ((d_tape + a) - (d_tape + b)) mod 64 == (a - b) mod 64"""
        ea = self._encode_ring_angles(a)
        eb = self._encode_ring_angles(b)
        ed = self._encode_ring_angles(d_tape)
        # Complex-phase torus multiplication directly implements group addition & catalytic peeling!
        e_add = self._torus_mul_pairs(ea, eb, conj_z2=False)
        e_sub = self._torus_mul_pairs(ea, eb, conj_z2=True)
        e_da = self._torus_mul_pairs(ed, ea, conj_z2=False)
        e_peel = self._torus_mul_pairs(e_da, ed, conj_z2=True)  # exact catalytic peel (d + a) - d on T^H!
        op_oh = F.one_hot(op_id.long(), num_classes=4).float()
        x = self.arith_enc(torch.cat([ea, eb, ed, e_add, e_sub, e_peel, op_oh], dim=-1)).unsqueeze(1)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x[:, 0, :])
        return self.arith_head(x)

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        torch.save({"state_dict": self.state_dict(), "d_model": self.d_model, "torus_dim": self.torus_dim}, buf)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, blob: bytes) -> "EigenBuddyTorus1M":
        buf = io.BytesIO(blob)
        ckpt = torch.load(buf, map_location="cpu", weights_only=True)
        m = cls(torus_dim=int(ckpt["torus_dim"]), d_model=int(ckpt["d_model"]))
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m
