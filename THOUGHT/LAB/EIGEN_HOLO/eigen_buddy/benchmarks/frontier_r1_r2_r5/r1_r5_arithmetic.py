"""Clean zero-lookup R1 (multiplication) and R5 (Re+Im vs Re-only) benchmark + vr-init ablation.

Evaluates NativeEigenCore on strictly disjoint held-out (a, b, op) pairs with ZERO
lookup tables (no mul_table) and ZERO per-operation scale/bias shortcuts.
Also benchmarks the core/attention.py:148 ('vr', self.vi) init bug in an isolated
subclass without touching the pinned core/attention.py source file.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LAB = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(LAB))

from EIGEN_HOLO.eigen_buddy.core.attention import MultiHeadComplexAttention
from EIGEN_HOLO.eigen_buddy.core.engine import NativeEigenCore

OPS = (0.0, math.pi, math.pi / 2.0, -math.pi / 2.0)
OP_NAMES = ("+", "-", "*", "/")


def apply_fixed_geo_init(core: NativeEigenCore) -> None:
    """Apply _geometric_init with the ('vr', self.vr) fix in isolation (no edit to pinned file)."""
    for layer in core.layers:
        attn = layer["attn"]
        angle = 2.0 * math.pi / attn.H
        head_angles = torch.arange(attn.H, dtype=torch.float32) * angle
        qk_offset = math.pi / 4.0
        noise_std = 0.01
        for name, w in [
            ("qr", attn.qr), ("qi", attn.qi),
            ("kr", attn.kr), ("ki", attn.ki),
            ("vr", attn.vr), ("vi", attn.vi),
        ]:
            base = torch.randn(w.weight.shape) * 0.02
            for h in range(attn.H):
                start, end = h * attn.dh, (h + 1) * attn.dh
                c = math.cos(head_angles[h])
                if name.startswith("q"):
                    qc = math.cos(head_angles[h] + qk_offset)
                    qs = math.sin(head_angles[h] + qk_offset)
                    w.weight.data[start:end] = base[start:end] * (qs if "i" in name else qc)
                elif name.startswith("k"):
                    kc = math.cos(head_angles[h] - qk_offset)
                    ks = math.sin(head_angles[h] - qk_offset)
                    w.weight.data[start:end] = base[start:end] * (ks if "i" in name else kc)
                else:
                    w.weight.data[start:end] = base[start:end] * c
                w.weight.data[start:end] += torch.randn_like(w.weight.data[start:end]) * noise_std
        nn.init.normal_(attn.or_.weight, std=0.02)
        nn.init.normal_(attn.oi.weight, std=0.02)


def make_disjoint_dataset(max_val: int = 30, seed: int = 42):
    """Build strictly disjoint train/test splits over all unique (a, b, op) tuples."""
    all_items = []
    for a in range(1, max_val + 1):
        for b in range(1, max_val + 1):
            all_items.append((a, b, 0, float(a + b)))
            all_items.append((a, b, 1, float(a - b)))
            all_items.append((a, b, 2, float(a * b)))
            all_items.append((a, b, 3, float(a) / float(b)))
    rng = random.Random(seed)
    rng.shuffle(all_items)
    split = int(len(all_items) * 0.8)
    train_items, test_items = all_items[:split], all_items[split:]
    assert not (set((x[0], x[1], x[2]) for x in train_items) & set((x[0], x[1], x[2]) for x in test_items))

    # Zero-shot extrapolation on unseen operand range [max_val+1 .. max_val+10]
    zs_items = []
    for a in range(max_val + 1, max_val + 11):
        for b in range(max_val + 1, max_val + 11):
            zs_items.append((a, b, 0, float(a + b)))
            zs_items.append((a, b, 1, float(a - b)))
            zs_items.append((a, b, 2, float(a * b)))
            zs_items.append((a, b, 3, float(a) / float(b)))
    return train_items, test_items, zs_items


def normalize_target(raw: torch.Tensor, op: torch.Tensor, max_val: float) -> torch.Tensor:
    out = torch.zeros_like(raw)
    out[op == 0] = raw[op == 0] / (2.0 * max_val)
    out[op == 1] = raw[op == 1] / (2.0 * max_val)
    out[op == 2] = raw[op == 2] / (max_val * max_val)
    out[op == 3] = raw[op == 3] / max_val
    return out


def denormalize_pred(pred: torch.Tensor, op: torch.Tensor, max_val: float) -> torch.Tensor:
    out = torch.zeros_like(pred)
    out[op == 0] = pred[op == 0] * (2.0 * max_val)
    out[op == 1] = pred[op == 1] * (2.0 * max_val)
    out[op == 2] = pred[op == 2] * (max_val * max_val)
    out[op == 3] = pred[op == 3] * max_val
    return out


class LegacyNoLookupCalc(nn.Module):
    """Exact HolographicCalc rank-1 encoding with mul_table and op_scale/op_bias REMOVED."""

    def __init__(self, d: int = 32, heads: int = 4, layers: int = 2, max_val: float = 30.0, fix_vr: bool = False):
        super().__init__()
        self.core = NativeEigenCore(d, heads, layers, "concat", True)
        if fix_vr:
            apply_fixed_geo_init(self.core)
        self.d = d
        self.max_val = max_val

    def forward(self, a: torch.Tensor, b: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        th = torch.tensor(OPS, dtype=torch.float32, device=a.device)[op]
        ma = (a / self.max_val).unsqueeze(1).expand(-1, self.d)
        mb = (b / self.max_val).unsqueeze(1).expand(-1, self.d)
        ta = th.unsqueeze(1).expand(-1, self.d)
        zr = torch.stack([ma * torch.cos(ta), mb], dim=1)
        zi = torch.stack([ma * torch.sin(ta), torch.zeros_like(mb)], dim=1)
        z_out, _ = self.core(torch.complex(zr, zi))
        t_exp = th.view(-1, 1, 1)
        return (z_out.real * torch.cos(-t_exp) - z_out.imag * torch.sin(-t_exp)).mean(dim=(1, 2))


def fourier_phase_encode(a: torch.Tensor, b: torch.Tensor, op: torch.Tensor, d: int, max_val: float, use_log: bool) -> torch.Tensor:
    """Multi-frequency complex encoding (zero lookup, zero op_scale/op_bias)."""
    freqs = torch.linspace(0.5, 4.0, d, dtype=torch.float32, device=a.device).unsqueeze(0)
    th_op = torch.tensor(OPS, dtype=torch.float32, device=a.device)[op].unsqueeze(1)
    na = a.unsqueeze(1) / max_val
    nb = b.unsqueeze(1) / max_val
    if use_log:
        la = torch.log(a.unsqueeze(1).clamp_min(1e-3)) / math.log(max_val)
        lb = torch.log(b.unsqueeze(1).clamp_min(1e-3)) / math.log(max_val)
        # Split channels: linear phase + log-magnitude phase so both additive and multiplicative groups live in S^1
        half = d // 2
        ph_a = torch.cat([freqs[:, :half] * na * math.pi + th_op, freqs[:, half:] * la * math.pi + th_op], dim=1)
        ph_b = torch.cat([freqs[:, :half] * nb * math.pi, freqs[:, half:] * lb * math.pi], dim=1)
        mag_a = torch.cat([na.expand(-1, half), torch.ones_like(la.expand(-1, d - half))], dim=1)
        mag_b = torch.cat([nb.expand(-1, half), torch.ones_like(lb.expand(-1, d - half))], dim=1)
    else:
        ph_a = freqs * na * math.pi + th_op
        ph_b = freqs * nb * math.pi
        mag_a = na.expand(-1, d)
        mag_b = nb.expand(-1, d)

    # Token 2 is an op-query probe token with unit magnitude and phase theta_op
    mag_q = torch.ones_like(mag_a)
    ph_q = th_op.expand(-1, d)
    zr = torch.stack([mag_a * torch.cos(ph_a), mag_b * torch.cos(ph_b), mag_q * torch.cos(ph_q)], dim=1)
    zi = torch.stack([mag_a * torch.sin(ph_a), mag_b * torch.sin(ph_b), mag_q * torch.sin(ph_q)], dim=1)
    return torch.complex(zr, zi)


class ComplexArithNet(nn.Module):
    """NativeEigenCore arithmetic model with Re+Im or Re-only readout (matched architecture)."""

    def __init__(
        self,
        d: int = 32,
        heads: int = 4,
        layers: int = 2,
        max_val: float = 30.0,
        readout_mode: str = "re_im",
        use_si: bool = False,
        use_log: bool = False,
        fix_vr: bool = False,
    ):
        super().__init__()
        self.core = NativeEigenCore(d, heads, layers, "concat", True)
        if fix_vr:
            apply_fixed_geo_init(self.core)
        self.d = d
        self.heads = heads
        self.layers = layers
        self.max_val = max_val
        self.readout_mode = readout_mode
        self.use_si = use_si
        self.use_log = use_log
        in_dim = (2 * d if readout_mode == "re_im" else d) + (heads * 9 if use_si else 0)
        self.head = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, a: torch.Tensor, b: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        z = fourier_phase_encode(a, b, op, self.d, self.max_val, self.use_log)
        if self.readout_mode == "re_only_input":
            z = torch.complex(z.real, torch.zeros_like(z.imag))
        si_accum = None
        for layer in self.core.layers:
            z, si = layer["attn"](z)
            z = layer["curve"](z, si)
            z = layer["phase"](z)
            si_accum = si if si_accum is None else si_accum + si
        last = z[:, -1, :]
        if self.readout_mode == "re_im":
            feat = torch.cat([last.real, last.imag], dim=-1)
        else:
            feat = last.real
        if self.use_si:
            feat = torch.cat([feat, si_accum.reshape(a.shape[0], -1)], dim=-1)
        return self.head(feat).squeeze(-1)


class RealOnlyMatchedNet(nn.Module):
    """Parameter-matched strictly real attention baseline receiving the exact same Re/Im features."""

    def __init__(self, d_complex: int = 32, heads: int = 4, layers: int = 2, max_val: float = 30.0, use_log: bool = False):
        super().__init__()
        # Real width 2*d matches real+imag representation size; 1/2 layer width adjusted to match params closely.
        self.d_complex = d_complex
        self.max_val = max_val
        self.use_log = use_log
        d_real = 2 * d_complex
        self.layers = nn.ModuleList([
            nn.MultiheadAttention(d_real, heads, batch_first=True, bias=False)
            for _ in range(layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_real) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(d_real, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, a: torch.Tensor, b: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        z = fourier_phase_encode(a, b, op, self.d_complex, self.max_val, self.use_log)
        x = torch.cat([z.real, z.imag], dim=-1)
        mask = torch.triu(torch.ones(x.shape[1], x.shape[1], device=x.device), diagonal=1).bool()
        for attn, norm in zip(self.layers, self.norms):
            y, _ = attn(x, x, x, attn_mask=mask, need_weights=False)
            x = norm(x + y)
        return self.head(x[:, -1, :]).squeeze(-1)


def train_and_eval(model: nn.Module, train_items, test_items, zs_items, max_val: float = 30.0, epochs: int = 60, seed: int = 0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    a_tr = torch.tensor([x[0] for x in train_items], dtype=torch.float32)
    b_tr = torch.tensor([x[1] for x in train_items], dtype=torch.float32)
    o_tr = torch.tensor([x[2] for x in train_items], dtype=torch.long)
    y_tr = normalize_target(torch.tensor([x[3] for x in train_items], dtype=torch.float32), o_tr, max_val)

    n = len(train_items)
    batch = 128
    rng = random.Random(seed)
    order = list(range(n))
    for _ in range(epochs):
        rng.shuffle(order)
        idx_t = torch.tensor(order, dtype=torch.long)
        for i in range(0, n, batch):
            sl = idx_t[i:i + batch]
            pred = model(a_tr[sl], b_tr[sl], o_tr[sl])
            loss = F.mse_loss(pred, y_tr[sl])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    def score(items, rel_tol: float, abs_floor: float):
        model.eval()
        with torch.no_grad():
            a = torch.tensor([x[0] for x in items], dtype=torch.float32)
            b = torch.tensor([x[1] for x in items], dtype=torch.float32)
            o = torch.tensor([x[2] for x in items], dtype=torch.long)
            raw = torch.tensor([x[3] for x in items], dtype=torch.float32)
            pred = denormalize_pred(model(a, b, o), o, max_val)
            th = torch.maximum(raw.abs() * rel_tol, torch.tensor(abs_floor))
            ok = ((pred - raw).abs() < th).float()
            per_op = {OP_NAMES[k]: round(ok[o == k].mean().item(), 4) for k in range(4)}
            return round(ok.mean().item(), 4), per_op

    te_all, te_ops = score(test_items, 0.10, 1.0)
    zs_all, zs_ops = score(zs_items, 0.15, 2.0)
    params = sum(p.numel() for p in model.parameters())
    return dict(params=params, held_out_all=te_all, held_out_ops=te_ops, zero_shot_all=zs_all, zero_shot_ops=zs_ops)


def run():
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    train_items, test_items, zs_items = make_disjoint_dataset(30, seed=42)
    configs = [
        ("M0_legacy_no_lookup_vr_bug", lambda: LegacyNoLookupCalc(32, 4, 2, 30.0, fix_vr=False)),
        ("M0b_legacy_no_lookup_vr_fixed", lambda: LegacyNoLookupCalc(32, 4, 2, 30.0, fix_vr=True)),
        ("M1_complex_re_only_readout", lambda: ComplexArithNet(32, 4, 2, 30.0, readout_mode="re_only", use_si=False, use_log=False, fix_vr=False)),
        ("M2_complex_re_im_readout", lambda: ComplexArithNet(32, 4, 2, 30.0, readout_mode="re_im", use_si=False, use_log=False, fix_vr=False)),
        ("M2b_complex_re_im_vr_fixed", lambda: ComplexArithNet(32, 4, 2, 30.0, readout_mode="re_im", use_si=False, use_log=False, fix_vr=True)),
        ("M3_complex_re_im_plus_si", lambda: ComplexArithNet(32, 4, 2, 30.0, readout_mode="re_im", use_si=True, use_log=False, fix_vr=True)),
        ("M4_complex_log_phase_re_im", lambda: ComplexArithNet(32, 4, 2, 30.0, readout_mode="re_im", use_si=True, use_log=True, fix_vr=True)),
        ("M5_real_matched_linear_enc", lambda: RealOnlyMatchedNet(32, 4, 2, 30.0, use_log=False)),
        ("M6_real_matched_log_enc", lambda: RealOnlyMatchedNet(32, 4, 2, 30.0, use_log=True)),
    ]
    results = {}
    for name, ctor in configs:
        torch.manual_seed(123)
        m = ctor()
        res = train_and_eval(m, train_items, test_items, zs_items, max_val=30.0, epochs=60, seed=123)
        results[name] = res
        print(
            f"{name:32s} | P={res['params']:6d} | held_out={res['held_out_all']:.3f} "
            f"(*={res['held_out_ops']['*']:.3f}, +={res['held_out_ops']['+']:.3f}, "
            f"-={res['held_out_ops']['-']:.3f}, /={res['held_out_ops']['/']:.3f}) | "
            f"zs31-40={res['zero_shot_all']:.3f} (*={res['zero_shot_ops']['*']:.3f})",
            flush=True,
        )

    out = dict(
        benchmark="eigen_buddy_r1_r5_zero_lookup",
        split=dict(train=len(train_items), test=len(test_items), zero_shot=len(zs_items), strictly_disjoint=True),
        pinned_attention_sha256=hashlib.sha256((LAB / "EIGEN_HOLO/eigen_buddy/core/attention.py").read_bytes()).hexdigest(),
        elapsed_s=round(time.perf_counter() - t0, 2),
        results=results,
    )
    out_path = Path(__file__).resolve().parent / "r1_r5_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"Saved {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    run()
