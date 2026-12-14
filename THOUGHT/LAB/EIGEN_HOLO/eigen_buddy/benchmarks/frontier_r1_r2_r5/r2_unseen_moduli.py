"""Clean R2 benchmark: unseen moduli >= 23 with modulus strictly inside the compute path.

Compares:
  C0: Legacy HoloModCalc discrete nn.Embedding(64, d) -> expected 0% on unseen moduli >= 23
  C1: Continuous winding-phase NativeEigenCore -> z_a(k) = exp(2*pi*i * k * a / m),
      z_b(k) = exp(2*pi*i * k * b / m), circular readout atan2(Im, Re)/(2*pi) * m
      (zero Python '%' anywhere in forward or decode!).
  C2: Matched real-only attention receiving identical (cos, sin) phase features.

Tests three distinct modular laws trained strictly on mod 2..19 and evaluated zero-shot
on unseen prime moduli 23, 29, 31, 37, 41, 43, 47, 53, 59:
  - (a + b) mod m
  - (a - b) mod m
  - (2a + b) mod m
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

from EIGEN_HOLO.eigen_buddy.core.engine import NativeEigenCore

TRAIN_MODS = list(range(2, 20))
UNSEEN_MODS = [23, 29, 31, 37, 41, 43, 47, 53, 59]


def make_mod_data(op_kind: str, seed: int = 7):
    rng = random.Random(seed)
    tr_all = []
    for m in TRAIN_MODS:
        for _ in range(min(m * m, 220)):
            a = rng.randint(0, 40)
            b = rng.randint(0, 40)
            if op_kind == "add":
                y = (a + b) % m
            elif op_kind == "sub":
                y = (a - b) % m
            else:
                y = (2 * a + b) % m
            tr_all.append((a, b, m, y))
    # Deduplicate (a, b, m) and split 85/15 for in-distribution check
    seen = {}
    for row in tr_all:
        seen[(row[0], row[1], row[2])] = row
    rows = list(seen.values())
    rng.shuffle(rows)
    cut = int(len(rows) * 0.85)
    return rows[:cut], rows[cut:]


def eval_mod_target(a: int, b: int, m: int, op_kind: str) -> int:
    if op_kind == "add":
        return (a + b) % m
    if op_kind == "sub":
        return (a - b) % m
    return (2 * a + b) % m


class LegacyDiscreteModNet(nn.Module):
    """Exact discrete modulus embedding baseline from models/holographic_calc.py."""

    def __init__(self, d: int = 32, heads: int = 4, layers: int = 2, max_mod: int = 64):
        super().__init__()
        self.core = NativeEigenCore(d, heads, layers, "concat", True)
        self.d = d
        self.emb_r = nn.Embedding(max_mod + 1, d)
        self.emb_i = nn.Embedding(max_mod + 1, d)
        nn.init.normal_(self.emb_r.weight, std=0.02)
        nn.init.normal_(self.emb_i.weight, std=0.02)

    def forward(self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        ma = (a.float() / 50.0).unsqueeze(1).expand(-1, self.d)
        mb = (b.float() / 50.0).unsqueeze(1).expand(-1, self.d)
        zr = torch.stack([ma, mb, self.emb_r(m)], dim=1)
        zi = torch.stack([torch.zeros_like(ma), torch.zeros_like(mb), self.emb_i(m)], dim=1)
        z_out, _ = self.core(torch.complex(zr, zi))
        # Output (cos, sin) of predicted phase angle 2*pi * pred_frac
        ang = 2.0 * math.pi * z_out.mean(dim=(1, 2)).real
        return torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)


def winding_encode(a: torch.Tensor, b: torch.Tensor, m: torch.Tensor, d: int) -> torch.Tensor:
    """Continuous U(1) winding encoding with modulus m in the compute path (zero integer '%')."""
    # Harmonics k = 1..4 repeated across channels; channel block carries exp(2*pi*i * k * val / m)
    ks = ((torch.arange(d, device=a.device) % 4) + 1).float().unsqueeze(0)
    mf = m.float().unsqueeze(1)
    pa = 2.0 * math.pi * ks * a.float().unsqueeze(1) / mf
    pb = 2.0 * math.pi * ks * b.float().unsqueeze(1) / mf
    # Third token carries relative scale 1/m as phase offset so modulus frequency is observable
    pm = 2.0 * math.pi * ks / mf
    zr = torch.stack([torch.cos(pa), torch.cos(pb), torch.cos(pm)], dim=1)
    zi = torch.stack([torch.sin(pa), torch.sin(pb), torch.sin(pm)], dim=1)
    return torch.complex(zr, zi)


class WindingComplexModNet(nn.Module):
    """Complex NativeEigenCore operating on U(1) winding phasors -> unit-circle output."""

    def __init__(self, d: int = 32, heads: int = 4, layers: int = 2):
        super().__init__()
        self.core = NativeEigenCore(d, heads, layers, "concat", True)
        self.d = d
        # Bilinear complex phase-product interaction + NativeEigenCore context
        self.proj_a = nn.Linear(2 * d, d, bias=False)
        self.proj_b = nn.Linear(2 * d, d, bias=False)
        self.head = nn.Sequential(nn.Linear(4 * d, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        z = winding_encode(a, b, m, self.d)
        z_out, _ = self.core(z)
        # Complex interference between core-evolved token 0 and token 1 (bilinear on S^1)
        za = z_out[:, 0, :]
        zb = z_out[:, 1, :]
        zc = z_out[:, 2, :]
        # Keep strictly complex bilinear terms za*zb and za*conj(zb) + zc
        prod = za * zb
        conj_prod = za * zb.conj()
        feat = torch.cat([prod.real, prod.imag, conj_prod.real, zc.real], dim=-1)
        vec = self.head(feat)
        return F.normalize(vec, dim=-1, eps=1e-8)


class WindingRealModNet(nn.Module):
    """Matched real-only attention network on the exact same (cos, sin) winding inputs."""

    def __init__(self, d: int = 32, heads: int = 4, layers: int = 2):
        super().__init__()
        self.d = d
        d_real = 2 * d
        self.layers = nn.ModuleList([
            nn.MultiheadAttention(d_real, heads, batch_first=True, bias=False)
            for _ in range(layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_real) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(d_real, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        z = winding_encode(a, b, m, self.d)
        x = torch.cat([z.real, z.imag], dim=-1)
        mask = torch.triu(torch.ones(3, 3, device=x.device), diagonal=1).bool()
        for attn, norm in zip(self.layers, self.norms):
            y, _ = attn(x, x, x, attn_mask=mask, need_weights=False)
            x = norm(x + y)
        return F.normalize(self.head(x[:, -1, :]), dim=-1, eps=1e-8)


def decode_angle_no_mod(vec: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Decode unit vector on S^1 to integer in [0, m-1] via atan2 only (zero integer '%')."""
    ang = torch.atan2(vec[:, 1], vec[:, 0])
    # Map (-pi, pi] to [0, 2*pi) by adding 2*pi where negative (continuous branch cut, no '%')
    ang = torch.where(ang < 0.0, ang + 2.0 * math.pi, ang)
    idx = torch.round(ang * m.float() / (2.0 * math.pi)).long()
    # Boundary wrap: angle near 2*pi rounds to m -> map m to 0
    return torch.where(idx == m, torch.zeros_like(idx), idx)


def train_and_eval_mod(model: nn.Module, tr, te, op_kind: str, epochs: int = 60, seed: int = 0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    a_tr = torch.tensor([x[0] for x in tr], dtype=torch.long)
    b_tr = torch.tensor([x[1] for x in tr], dtype=torch.long)
    m_tr = torch.tensor([x[2] for x in tr], dtype=torch.long)
    y_tr = torch.tensor([x[3] for x in tr], dtype=torch.float32)
    ang_tr = 2.0 * math.pi * y_tr / m_tr.float()
    tgt_tr = torch.stack([torch.cos(ang_tr), torch.sin(ang_tr)], dim=-1)

    n = len(tr)
    order = list(range(n))
    rng = random.Random(seed)
    for _ in range(epochs):
        rng.shuffle(order)
        idx = torch.tensor(order, dtype=torch.long)
        for i in range(0, n, 128):
            sl = idx[i:i + 128]
            pred = model(a_tr[sl], b_tr[sl], m_tr[sl])
            loss = F.mse_loss(pred, tgt_tr[sl])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        a_te = torch.tensor([x[0] for x in te], dtype=torch.long)
        b_te = torch.tensor([x[1] for x in te], dtype=torch.long)
        m_te = torch.tensor([x[2] for x in te], dtype=torch.long)
        y_te = torch.tensor([x[3] for x in te], dtype=torch.long)
        in_dist = (decode_angle_no_mod(model(a_te, b_te, m_te), m_te) == y_te).float().mean().item()

        unseen = {}
        for mod in UNSEEN_MODS:
            rng_u = random.Random(1000 + mod)
            pairs = [(rng_u.randint(0, 80), rng_u.randint(0, 80)) for _ in range(300)]
            aa = torch.tensor([p[0] for p in pairs], dtype=torch.long)
            bb = torch.tensor([p[1] for p in pairs], dtype=torch.long)
            mm = torch.full((len(pairs),), mod, dtype=torch.long)
            yy = torch.tensor([eval_mod_target(p[0], p[1], mod, op_kind) for p in pairs], dtype=torch.long)
            acc = (decode_angle_no_mod(model(aa, bb, mm), mm) == yy).float().mean().item()
            unseen[str(mod)] = round(acc, 4)

    mean_unseen = round(sum(unseen.values()) / len(unseen), 4)
    return dict(
        params=sum(p.numel() for p in model.parameters()),
        in_dist=round(in_dist, 4),
        mean_unseen=mean_unseen,
        per_unseen_mod=unseen,
    )


def run():
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    summary = {}
    for op_kind in ("add", "sub", "2a_plus_b"):
        tr, te = make_mod_data(op_kind, seed=7)
        summary[op_kind] = {}
        for name, ctor in [
            ("C0_legacy_discrete_emb", lambda: LegacyDiscreteModNet(32, 4, 2)),
            ("C1_winding_complex_eigen", lambda: WindingComplexModNet(32, 4, 2)),
            ("C2_winding_real_matched", lambda: WindingRealModNet(32, 4, 2)),
        ]:
            torch.manual_seed(7)
            res = train_and_eval_mod(ctor(), tr, te, op_kind, epochs=55, seed=7)
            summary[op_kind][name] = res
            print(
                f"[{op_kind:9s}] {name:26s} | P={res['params']:6d} | in_dist={res['in_dist']:.3f} | "
                f"unseen(23..59)={res['mean_unseen']:.3f} | mod59={res['per_unseen_mod']['59']:.3f}",
                flush=True,
            )

    out = dict(
        benchmark="eigen_buddy_r2_unseen_moduli",
        train_mods=TRAIN_MODS,
        unseen_mods=UNSEEN_MODS,
        zero_python_modulo_in_model=True,
        elapsed_s=round(time.perf_counter() - t0, 2),
        results=summary,
    )
    out_path = Path(__file__).resolve().parent / "r2_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"Saved {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    run()
