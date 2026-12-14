"""Opt-in v2 Multi-Head Complex Attention fixing core/attention.py:148 vr geometric init bug.

Leaves pinned historical core/attention.py (SHA-256 a606fbba...) completely untouched while
providing a drop-in upgraded complex attention module with:
  1. Corrected _geometric_init assigning ('vr', self.vr) and ('vi', self.vi) properly
     (removing the ~8x std mismatch caused by ('vr', self.vi) leaving vr at uniform init).
  2. Single-pass head_metrics_from_si(si) helper avoiding engine.py's double attention forward call.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from .attention import _hermitian_scores
else:
    import sys
    from pathlib import Path

    _CORE = Path(__file__).resolve().parent
    if str(_CORE) not in sys.path:
        sys.path.insert(0, str(_CORE))
    from attention import _hermitian_scores


class MultiHeadComplexAttentionV2(nn.Module):
    """Drop-in v2 complex Hermitian attention with fixed vr geometric initialization."""

    def __init__(self, d: int = 64, heads: int = 8, geo_init: bool = True):
        super().__init__()
        assert d % heads == 0, f"d={d} must be divisible by heads={heads}"
        self.d = d
        self.H = heads
        self.dh = d // heads
        self.scale = 1.0 / math.sqrt(self.dh)

        self.qr = nn.Linear(d, d, bias=False)
        self.qi = nn.Linear(d, d, bias=False)
        self.kr = nn.Linear(d, d, bias=False)
        self.ki = nn.Linear(d, d, bias=False)
        self.vr = nn.Linear(d, d, bias=False)
        self.vi = nn.Linear(d, d, bias=False)
        self.or_ = nn.Linear(d, d, bias=False)
        self.oi = nn.Linear(d, d, bias=False)

        if geo_init:
            self._geometric_init_fixed()
        else:
            for w in (self.qr, self.qi, self.kr, self.ki, self.vr, self.vi, self.or_, self.oi):
                nn.init.normal_(w.weight, std=0.02)

    def _geometric_init_fixed(self) -> None:
        angle = 2.0 * math.pi / self.H
        head_angles = torch.arange(self.H, dtype=torch.float32) * angle
        qk_offset = math.pi / 4.0
        noise_std = 0.01
        for name, w in [
            ("qr", self.qr), ("qi", self.qi),
            ("kr", self.kr), ("ki", self.ki),
            ("vr", self.vr), ("vi", self.vi),
        ]:
            base = torch.randn(w.weight.shape) * 0.02
            for h in range(self.H):
                s, e = h * self.dh, (h + 1) * self.dh
                c = math.cos(head_angles[h])
                if name.startswith("q"):
                    qc = math.cos(head_angles[h] + qk_offset)
                    qs = math.sin(head_angles[h] + qk_offset)
                    w.weight.data[s:e] = base[s:e] * (qs if "i" in name else qc)
                elif name.startswith("k"):
                    kc = math.cos(head_angles[h] - qk_offset)
                    ks = math.sin(head_angles[h] - qk_offset)
                    w.weight.data[s:e] = base[s:e] * (ks if "i" in name else kc)
                else:
                    w.weight.data[s:e] = base[s:e] * c
                w.weight.data[s:e] += torch.randn_like(w.weight.data[s:e]) * noise_std
        nn.init.normal_(self.or_.weight, std=0.02)
        nn.init.normal_(self.oi.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, D = x.shape
        r, i = x.real, x.imag
        qr = (self.qr(r) - self.qi(i)).view(B, S, self.H, self.dh).transpose(1, 2)
        qi = (self.qr(i) + self.qi(r)).view(B, S, self.H, self.dh).transpose(1, 2)
        kr = (self.kr(r) - self.ki(i)).view(B, S, self.H, self.dh).transpose(1, 2)
        ki = (self.kr(i) + self.ki(r)).view(B, S, self.H, self.dh).transpose(1, 2)
        vr = (self.vr(r) - self.vi(i)).view(B, S, self.H, self.dh).transpose(1, 2)
        vi = (self.vr(i) + self.vi(r)).view(B, S, self.H, self.dh).transpose(1, 2)

        sr, si = _hermitian_scores(qr, qi, kr, ki, self.scale)
        mask = torch.triu(torch.ones(S, S, device=x.device), diagonal=1).bool()
        sr = sr.masked_fill(mask, float("-inf"))
        si = si.masked_fill(mask, 0.0)
        attn = F.softmax(sr, dim=-1)

        phi = (attn * si).sum(dim=-1, keepdim=True)
        vr_rot = vr * torch.cos(phi) - vi * torch.sin(phi)
        vi_rot = vr * torch.sin(phi) + vi * torch.cos(phi)

        out_r = (attn @ vr_rot).transpose(1, 2).contiguous().view(B, S, D)
        out_i = (attn @ vi_rot).transpose(1, 2).contiguous().view(B, S, D)
        fr = self.or_(out_r) - self.oi(out_i)
        fi = self.or_(out_i) + self.oi(out_r)
        return x + torch.complex(fr, fi), si

    @staticmethod
    def head_metrics_from_si(si: torch.Tensor) -> dict[str, list[float]]:
        """Single-pass per-head phase metrics computed directly from returned si (zero duplicate forward)."""
        with torch.no_grad():
            abs_mean = si.abs().mean(dim=(0, 2, 3)).tolist()
            signed_mean = si.mean(dim=(0, 2, 3)).tolist()
        return {"si_abs_mean": abs_mean, "si_signed_mean": signed_mean}
