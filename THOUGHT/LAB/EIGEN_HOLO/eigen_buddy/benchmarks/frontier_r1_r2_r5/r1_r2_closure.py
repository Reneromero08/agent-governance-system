"""EIGEN_BUDDY R1 closure (held-out * >= 90%), CatalyticCore bugfix ablation, and pure-attention R2.

Strict fairness & zero-shortcut contract:
  - R1: Zero mul_table, zero op_scale/op_bias, strictly disjoint (a, b, op) train/test split
    on 1..30 (2,880 train / 720 test) plus 400 zero-shot extrapolation pairs (31..40).
    Uses d=64 (2x width, stricter than R1's 3x cap) and 100 epochs with CosineAnnealingLR.
    Also compares legacy CatalyticCore (parity-2 Q/K swap + ignored si) against an isolated
    CatalyticCoreFixed subclass (true Feistel cross-update + si-coupled CurvatureModulator)
    without modifying any pinned file under EIGEN_HOLO/eigen_buddy/core/.
  - R2-pure: Tests whether NativeEigenCore attention ALONE (reading ONLY z_out[:, -1, :] via
    a plain MLP, with ZERO explicit za*zb or za*conj(zb) bilinear product in the head and
    ZERO Python '%' in forward/decode) generalizes zero-shot from mod 2..19 to unseen prime
    moduli 23, 29, 31, 37, 41, 43, 47, 53, 59, against matched real-only attention.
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

from EIGEN_HOLO.eigen_buddy.core.attention import _hermitian_scores
from EIGEN_HOLO.eigen_buddy.core.catalytic_core import CatalyticCore
from EIGEN_HOLO.eigen_buddy.core.engine import NativeEigenCore
from EIGEN_HOLO.eigen_buddy.core.phase import PhaseAccumulator
from EIGEN_HOLO.eigen_buddy.benchmarks.frontier_r1_r2_r5.r1_r5_arithmetic import (
    OP_NAMES,
    apply_fixed_geo_init,
    denormalize_pred,
    fourier_phase_encode,
    make_disjoint_dataset,
    normalize_target,
)
from EIGEN_HOLO.eigen_buddy.benchmarks.frontier_r1_r2_r5.r2_unseen_moduli import (
    TRAIN_MODS,
    UNSEEN_MODS,
    decode_angle_no_mod,
    eval_mod_target,
    make_mod_data,
    winding_encode,
)


class FixedCatalyticFeistel(nn.Module):
    """Isolated fix for core/catalytic_core.py: true Feistel cross-update + phase-rotated V."""

    def __init__(self, d: int = 64, heads: int = 4, rounds: int = 2):
        super().__init__()
        assert heads % 2 == 0
        self.H = heads
        self.H_half = heads // 2
        self.dh = d // heads
        self.d_half = d // 2
        self.rounds = rounds
        self.scale = 1.0 / math.sqrt(self.dh)
        # Round-indexed projections acting on the evolving L/R states (true Feistel, not static swap)
        self.f_qr = nn.Linear(self.d_half, self.d_half, bias=False)
        self.f_qi = nn.Linear(self.d_half, self.d_half, bias=False)
        self.f_kr = nn.Linear(self.d_half, self.d_half, bias=False)
        self.f_ki = nn.Linear(self.d_half, self.d_half, bias=False)
        self.f_vr = nn.Linear(self.d_half, self.d_half, bias=False)
        self.f_vi = nn.Linear(self.d_half, self.d_half, bias=False)
        self.g_qr = nn.Linear(self.d_half, self.d_half, bias=False)
        self.g_qi = nn.Linear(self.d_half, self.d_half, bias=False)
        self.g_kr = nn.Linear(self.d_half, self.d_half, bias=False)
        self.g_ki = nn.Linear(self.d_half, self.d_half, bias=False)
        self.g_vr = nn.Linear(self.d_half, self.d_half, bias=False)
        self.g_vi = nn.Linear(self.d_half, self.d_half, bias=False)
        self.or_ = nn.Linear(d, d, bias=False)
        self.oi = nn.Linear(d, d, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.05)

    def _half_attn(self, x: torch.Tensor, prefix: str):
        B, S, Dh = x.shape
        r, i = x.real, x.imag
        qr = getattr(self, f"{prefix}_qr")(r) - getattr(self, f"{prefix}_qi")(i)
        qi = getattr(self, f"{prefix}_qr")(i) + getattr(self, f"{prefix}_qi")(r)
        kr = getattr(self, f"{prefix}_kr")(r) - getattr(self, f"{prefix}_ki")(i)
        ki = getattr(self, f"{prefix}_kr")(i) + getattr(self, f"{prefix}_ki")(r)
        vr = getattr(self, f"{prefix}_vr")(r) - getattr(self, f"{prefix}_vi")(i)
        vi = getattr(self, f"{prefix}_vr")(i) + getattr(self, f"{prefix}_vi")(r)
        H2, dh = self.H_half, self.dh
        qr = qr.view(B, S, H2, dh).transpose(1, 2)
        qi = qi.view(B, S, H2, dh).transpose(1, 2)
        kr = kr.view(B, S, H2, dh).transpose(1, 2)
        ki = ki.view(B, S, H2, dh).transpose(1, 2)
        vr = vr.view(B, S, H2, dh).transpose(1, 2)
        vi = vi.view(B, S, H2, dh).transpose(1, 2)
        sr, si = _hermitian_scores(qr, qi, kr, ki, self.scale)
        mask = torch.triu(torch.ones(S, S, device=x.device), diagonal=1).bool()
        sr = sr.masked_fill(mask, float("-inf"))
        si = si.masked_fill(mask, 0.0)
        attn = F.softmax(sr, dim=-1)
        phi = (attn * si).sum(dim=-1, keepdim=True)
        vr_rot = vr * torch.cos(phi) - vi * torch.sin(phi)
        vi_rot = vr * torch.sin(phi) + vi * torch.cos(phi)
        out_r = (attn @ vr_rot).transpose(1, 2).contiguous().view(B, S, Dh)
        out_i = (attn @ vi_rot).transpose(1, 2).contiguous().view(B, S, Dh)
        return torch.complex(out_r, out_i), si

    def forward(self, x: torch.Tensor):
        L, R = x[..., : self.d_half], x[..., self.d_half :]
        total_si = None
        for _ in range(self.rounds):
            dL, si_f = self._half_attn(R, "f")
            L = L + dL
            dR, si_g = self._half_attn(L, "g")
            R = R + dR
            si_step = si_f + si_g
            total_si = si_step if total_si is None else total_si + si_step
        cat = torch.cat([L, R], dim=-1)
        or_ = self.or_(cat.real) - self.oi(cat.imag)
        oi_ = self.or_(cat.imag) + self.oi(cat.real)
        return x + torch.complex(or_, oi_), total_si


class SiCoupledCurvature(nn.Module):
    """CurvatureModulator that actually uses the catalytic si phase substrate."""

    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.15))
        self.si_gain = nn.Parameter(torch.tensor(0.15))

    def forward(self, z: torch.Tensor, si: torch.Tensor) -> torch.Tensor:
        ratio = z[:, 1:] / (z[:, :-1] + 1e-8)
        d2 = torch.angle(ratio)[:, 1:] - torch.angle(ratio)[:, :-1]
        curv = F.pad(d2.abs(), (0, 0, 1, 1))
        # Aggregate catalytic imaginary score si per token (B, H, S, S) -> (B, S, 1)
        si_tok = torch.tanh(si.mean(dim=(1, 3))).unsqueeze(-1)
        z_dir = z / (z.abs() + 1e-8)
        # Rotate phase by si_gain * si_tok while applying curvature modulation
        rot = torch.polar(torch.ones_like(si_tok), self.si_gain * si_tok)
        return (z + self.weight * curv * z_dir) * rot


class CatalyticCoreFixed(nn.Module):
    def __init__(self, d: int = 64, heads: int = 4, layers: int = 2, rounds: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "feistel": FixedCatalyticFeistel(d, heads, rounds),
                "curve": SiCoupledCurvature(d),
                "phase": PhaseAccumulator(d),
            })
            for _ in range(layers)
        ])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            z, si = layer["feistel"](z)
            z = layer["curve"](z, si)
            z = layer["phase"](z)
        return z


class R1ArithModel(nn.Module):
    """Unified zero-lookup R1 harness supporting NativeEigenCore, CatalyticCore (legacy/fixed), and Real-only."""

    def __init__(
        self,
        arch: str,
        d: int = 64,
        heads: int = 4,
        layers: int = 2,
        max_val: float = 30.0,
        readout_mode: str = "re_im",
    ):
        super().__init__()
        self.arch = arch
        self.d = d
        self.max_val = max_val
        self.readout_mode = readout_mode

        if arch == "native_fixed_vr":
            self.core = NativeEigenCore(d, heads, layers, "concat", True)
            apply_fixed_geo_init(self.core)
            in_dim = 2 * d if readout_mode == "re_im" else d
        elif arch == "catalytic_legacy":
            self.core = CatalyticCore(d, heads, layers, rounds=2)
            in_dim = 2 * d
        elif arch == "catalytic_fixed":
            self.core = CatalyticCoreFixed(d, heads, layers, rounds=2)
            in_dim = 2 * d
        elif arch == "real_only":
            d_real = 2 * d
            self.real_layers = nn.ModuleList([
                nn.MultiheadAttention(d_real, heads, batch_first=True, bias=False)
                for _ in range(layers)
            ])
            self.real_norms = nn.ModuleList([nn.LayerNorm(d_real) for _ in range(layers)])
            in_dim = d_real
        else:
            raise ValueError(arch)

        self.head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        z = fourier_phase_encode(a, b, op, self.d, self.max_val, use_log=True)
        if self.arch == "real_only":
            x = torch.cat([z.real, z.imag], dim=-1)
            mask = torch.triu(torch.ones(3, 3, device=x.device), diagonal=1).bool()
            for attn, norm in zip(self.real_layers, self.real_norms):
                y, _ = attn(x, x, x, attn_mask=mask, need_weights=False)
                x = norm(x + y)
            return self.head(x[:, -1, :]).squeeze(-1)

        if self.arch == "native_fixed_vr":
            z_out, _ = self.core(z)
        else:
            z_out = self.core(z)
        last = z_out[:, -1, :]
        if self.readout_mode == "re_im":
            feat = torch.cat([last.real, last.imag], dim=-1)
        else:
            feat = last.real
        return self.head(feat).squeeze(-1)


def train_eval_r1(model: nn.Module, train_items, test_items, zs_items, epochs: int = 100, seed: int = 0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    a_tr = torch.tensor([x[0] for x in train_items], dtype=torch.float32)
    b_tr = torch.tensor([x[1] for x in train_items], dtype=torch.float32)
    op_tr = torch.tensor([x[2] for x in train_items], dtype=torch.long)
    y_tr = normalize_target(torch.tensor([x[3] for x in train_items], dtype=torch.float32), op_tr, 30.0)

    n = len(train_items)
    order = list(range(n))
    rng = random.Random(seed)
    bs = 128

    t0 = time.perf_counter()
    for _ in range(epochs):
        rng.shuffle(order)
        idx_all = torch.tensor(order, dtype=torch.long)
        model.train()
        for start in range(0, n, bs):
            idx = idx_all[start : start + bs]
            pred = model(a_tr[idx], b_tr[idx], op_tr[idx])
            loss = F.smooth_l1_loss(pred, y_tr[idx], beta=0.015)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    elapsed = time.perf_counter() - t0

    def score(items):
        model.eval()
        with torch.no_grad():
            a = torch.tensor([x[0] for x in items], dtype=torch.float32)
            b = torch.tensor([x[1] for x in items], dtype=torch.float32)
            op = torch.tensor([x[2] for x in items], dtype=torch.long)
            raw = torch.tensor([x[3] for x in items], dtype=torch.float32)
            pred = denormalize_pred(model(a, b, op), op, 30.0)
            abs_err = (pred - raw).abs()
            tol = torch.where(op == 3, torch.full_like(raw, 0.2), torch.clamp(raw.abs() * 0.05, min=1.0))
            ok = abs_err <= tol
            out = {"all": round(ok.float().mean().item() * 100.0, 2)}
            for k, name in enumerate(OP_NAMES):
                m = op == k
                out[name] = round(ok[m].float().mean().item() * 100.0, 2)
            return out

    return {
        "params": sum(p.numel() for p in model.parameters()),
        "train_s": round(elapsed, 2),
        "test": score(test_items),
        "zs_31_40": score(zs_items),
    }


class PureAttnComplexModNet(nn.Module):
    """R2 pure-attention test: ZERO explicit za*zb bilinear product in head; reads ONLY z_out[:, -1, :]."""

    def __init__(self, d: int = 48, heads: int = 6, layers: int = 2):
        super().__init__()
        self.core = NativeEigenCore(d, heads, layers, "concat", True)
        apply_fixed_geo_init(self.core)
        self.d = d
        self.head = nn.Sequential(
            nn.Linear(2 * d, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        z = winding_encode(a, b, m, self.d)
        z_out, _ = self.core(z)
        last = z_out[:, -1, :]
        feat = torch.cat([last.real, last.imag], dim=-1)
        return F.normalize(self.head(feat), dim=-1, eps=1e-8)


class MatchedRealModNet(nn.Module):
    """Matched real-only attention network at identical width and head capacity."""

    def __init__(self, d: int = 48, heads: int = 6, layers: int = 2):
        super().__init__()
        self.d = d
        d_real = 2 * d
        self.layers = nn.ModuleList([
            nn.MultiheadAttention(d_real, heads, batch_first=True, bias=False)
            for _ in range(layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_real) for _ in range(layers)])
        self.head = nn.Sequential(
            nn.Linear(d_real, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        z = winding_encode(a, b, m, self.d)
        x = torch.cat([z.real, z.imag], dim=-1)
        mask = torch.triu(torch.ones(3, 3, device=x.device), diagonal=1).bool()
        for attn, norm in zip(self.layers, self.norms):
            y, _ = attn(x, x, x, attn_mask=mask, need_weights=False)
            x = norm(x + y)
        return F.normalize(self.head(x[:, -1, :]), dim=-1, eps=1e-8)


def train_eval_mod(model: nn.Module, tr, te, op_kind: str, epochs: int = 80, seed: int = 0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    a_tr = torch.tensor([x[0] for x in tr], dtype=torch.long)
    b_tr = torch.tensor([x[1] for x in tr], dtype=torch.long)
    m_tr = torch.tensor([x[2] for x in tr], dtype=torch.long)
    y_tr = torch.tensor([x[3] for x in tr], dtype=torch.float32)
    ang_tr = 2.0 * math.pi * y_tr / m_tr.float()
    tgt_tr = torch.stack([torch.cos(ang_tr), torch.sin(ang_tr)], dim=-1)

    n = len(tr)
    order = list(range(n))
    rng = random.Random(seed)
    bs = 128

    t0 = time.perf_counter()
    for _ in range(epochs):
        rng.shuffle(order)
        idx_all = torch.tensor(order, dtype=torch.long)
        model.train()
        for start in range(0, n, bs):
            idx = idx_all[start : start + bs]
            pred = model(a_tr[idx], b_tr[idx], m_tr[idx])
            loss = (1.0 - (pred * tgt_tr[idx]).sum(dim=-1)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    elapsed = time.perf_counter() - t0

    def score_rows(rows):
        model.eval()
        with torch.no_grad():
            a = torch.tensor([x[0] for x in rows], dtype=torch.long)
            b = torch.tensor([x[1] for x in rows], dtype=torch.long)
            m = torch.tensor([x[2] for x in rows], dtype=torch.long)
            y = torch.tensor([x[3] for x in rows], dtype=torch.long)
            pred = decode_angle_no_mod(model(a, b, m), m)
            return round((pred == y).float().mean().item() * 100.0, 2)

    per_unseen = {}
    all_unseen = []
    erng = random.Random(1234 + len(op_kind))
    for um in UNSEEN_MODS:
        rows = []
        for _ in range(150):
            av = erng.randint(0, um * 2)
            bv = erng.randint(0, um * 2)
            rows.append((av, bv, um, eval_mod_target(av, bv, um, op_kind)))
        per_unseen[f"mod{um}"] = score_rows(rows)
        all_unseen.extend(rows)

    return {
        "params": sum(p.numel() for p in model.parameters()),
        "train_s": round(elapsed, 2),
        "id_heldout_2_19": score_rows(te),
        "unseen_23_59_overall": score_rows(all_unseen),
        "per_unseen_mod": per_unseen,
    }


def main() -> int:
    torch.set_num_threads(1)
    t_all = time.perf_counter()

    # Part 1: R1 closure + CatalyticCore bugfix ablation
    train_items, test_items, zs_items = make_disjoint_dataset(30, seed=42)
    r1_specs = [
        ("R1_native_d64_re_im", lambda: R1ArithModel("native_fixed_vr", d=64, heads=4, layers=2, readout_mode="re_im")),
        ("R1_native_d64_re_only", lambda: R1ArithModel("native_fixed_vr", d=64, heads=4, layers=2, readout_mode="re_only")),
        ("R1_catalytic_legacy_d64", lambda: R1ArithModel("catalytic_legacy", d=64, heads=4, layers=2)),
        ("R1_catalytic_fixed_d64", lambda: R1ArithModel("catalytic_fixed", d=64, heads=4, layers=2)),
        ("R1_real_only_d64", lambda: R1ArithModel("real_only", d=64, heads=4, layers=2)),
    ]
    r1_results = {}
    for name, ctor in r1_specs:
        torch.manual_seed(0)
        res = train_eval_r1(ctor(), train_items, test_items, zs_items, epochs=100, seed=0)
        r1_results[name] = res
        print(
            f"[R1] {name:26s} params={res['params']:7d} "
            f"test_all={res['test']['all']:6.2f}% test_*={res['test']['*']:6.2f}% "
            f"zs_*={res['zs_31_40']['*']:6.2f}% ({res['train_s']}s)",
            flush=True,
        )

    # Part 2: Pure-attention R2 (no za*zb bilinear product in head)
    r2_pure = {}
    for op_kind in ("add", "sub", "2a+b"):
        tr, te = make_mod_data(op_kind, seed=7)
        torch.manual_seed(0)
        c_res = train_eval_mod(PureAttnComplexModNet(d=48, heads=6, layers=2), tr, te, op_kind, epochs=80, seed=0)
        torch.manual_seed(0)
        r_res = train_eval_mod(MatchedRealModNet(d=48, heads=6, layers=2), tr, te, op_kind, epochs=80, seed=0)
        r2_pure[op_kind] = {
            "pure_attn_complex": c_res,
            "matched_real_attn": r_res,
            "delta_unseen_pp": round(c_res["unseen_23_59_overall"] - r_res["unseen_23_59_overall"], 2),
        }
        print(
            f"[R2-pure] {op_kind:4s} complex={c_res['unseen_23_59_overall']:6.2f}% "
            f"real={r_res['unseen_23_59_overall']:6.2f}% "
            f"delta={r2_pure[op_kind]['delta_unseen_pp']:+6.2f}pp",
            flush=True,
        )

    out = {
        "benchmark": "eigen_buddy_r1_closure_and_r2_pure_attn",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "total_s": round(time.perf_counter() - t_all, 2),
        "r1_closure": r1_results,
        "r1_target_90_cleared": {
            k: (v["test"]["*"] >= 90.0) for k, v in r1_results.items()
        },
        "r2_pure_attention_no_bilinear": r2_pure,
        "catalytic_core_delta_test_all_pp": round(
            r1_results["R1_catalytic_fixed_d64"]["test"]["all"]
            - r1_results["R1_catalytic_legacy_d64"]["test"]["all"],
            2,
        ),
        "catalytic_core_delta_mul_pp": round(
            r1_results["R1_catalytic_fixed_d64"]["test"]["*"]
            - r1_results["R1_catalytic_legacy_d64"]["test"]["*"],
            2,
        ),
    }
    out_path = Path(__file__).with_name("r1_r2_closure_results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {out['total_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
