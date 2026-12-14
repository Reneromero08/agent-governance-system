"""Opt-in NativeEigenCoreV2 -- drop-in upgraded complex physics engine.

Leaves pinned historical core/engine.py and core/attention.py untouched while combining:
  1. MultiHeadComplexAttentionV2 (fixed vr geometric init, single-pass si return).
  2. SiCoupledCurvatureV2 (genuine imaginary-score si phase coupling + curvature modulation,
     fixing the unseen-modulus drop observed when curvature modulation is omitted).
  3. PhaseAccumulator (unit-circle phase integration).
  4. Single-pass head_metrics(z) (eliminating legacy engine.py's duplicate attention forward).
"""
from __future__ import annotations

import torch
import torch.nn as nn

if __package__:
    from .attention_v2 import MultiHeadComplexAttentionV2
    from .catalytic_core_v2 import SiCoupledCurvatureV2
    from .phase import PhaseAccumulator
else:
    import sys
    from pathlib import Path

    _CORE = Path(__file__).resolve().parent
    if str(_CORE) not in sys.path:
        sys.path.insert(0, str(_CORE))
    from attention_v2 import MultiHeadComplexAttentionV2
    from catalytic_core_v2 import SiCoupledCurvatureV2
    from phase import PhaseAccumulator


class NativeEigenCoreV2(nn.Module):
    """Drop-in v2 pure complex physics engine with fixed vr init and si-coupled curvature."""

    def __init__(self, d: int = 16, heads: int = 4, layers: int = 2, geo_init: bool = True):
        super().__init__()
        self.d = d
        self.heads = heads
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attn": MultiHeadComplexAttentionV2(d, heads, geo_init=geo_init),
                "curve": SiCoupledCurvatureV2(d),
                "phase": PhaseAccumulator(d),
            })
            for _ in range(layers)
        ])

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        total_si = None
        for layer in self.layers:
            z, si = layer["attn"](z)
            z = layer["curve"](z, si)
            z = layer["phase"](z)
            total_si = si if total_si is None else total_si + si

        per_sample_phase = total_si.mean(dim=(1, 2, 3))
        cos_mean = torch.cos(per_sample_phase).mean()
        sin_mean = torch.sin(per_sample_phase).mean()
        phase_coh = (cos_mean ** 2 + sin_mean ** 2).sqrt()
        return z, phase_coh

    def head_metrics(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Single-pass per-head coherence diagnostics (no duplicate attention forward)."""
        B = z.shape[0]
        H = self.layers[0]["attn"].H
        head_coh = torch.zeros(B, H, device=z.device)
        head_si_signed = torch.zeros(B, H, device=z.device)
        with torch.no_grad():
            cur = z
            for layer in self.layers:
                cur, si = layer["attn"](cur)
                cur = layer["curve"](cur, si)
                cur = layer["phase"](cur)
                per_head_si = si.abs().mean(dim=(-2, -1))
                head_coh += 1.0 / (1.0 + per_head_si)
                head_si_signed += si.mean(dim=(-2, -1))
            head_coh /= len(self.layers)
            head_si_signed /= len(self.layers)
            mean_coh = head_coh.mean(dim=0)
            mean_signed = head_si_signed.mean(dim=0)
        return {
            "head_coh": mean_coh,
            "head_si_signed": mean_signed,
            "leaders": mean_coh > 0.5,
            "dead": mean_coh < 0.2,
            "laggard": (mean_coh >= 0.2) & (mean_coh < 0.4),
        }

    def reinit_heads(self, dead_mask: torch.Tensor) -> int:
        count = 0
        for layer in self.layers:
            attn = layer["attn"]
            H, dh = attn.H, attn.dh
            for h in range(H):
                if bool(dead_mask[h]):
                    start, end = h * dh, (h + 1) * dh
                    for w in (attn.qr, attn.qi, attn.kr, attn.ki, attn.vr, attn.vi):
                        nn.init.normal_(w.weight.data[start:end], std=0.02)
                    count += 1
        return count

    def prune_heads(self, dead_mask: torch.Tensor) -> int:
        count = 0
        for layer in self.layers:
            attn = layer["attn"]
            H, dh = attn.H, attn.dh
            for h in range(H):
                if bool(dead_mask[h]):
                    start, end = h * dh, (h + 1) * dh
                    for w in (attn.qr, attn.qi, attn.kr, attn.ki, attn.vr, attn.vi):
                        w.weight.data[start:end] = 0.0
                    count += 1
        return count
