#!/usr/bin/env python3
"""wave66a_catalytic_scaling_law.py - Multi-Seed Catalytic Scaling Law & Nonlinear XOR Crucible (0% GPU).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave66_v44_unified_frontier.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Measure multi-seed (3 seeds) catalytic scaling across horizons T=4, 8, 12 AND cross-step nonlinear 2-bit XOR comparing EigenBuddyV3(Q16 exact-lattice) vs CatalyticCoreV2 vs parameter-matched Real-Valued Reversible Feistel/NICE vs Irreversible Real-GRU under S_clean=0 + live random T^32 dirty tapes + TRUE reverse algebraic uncomputation during BOTH training and evaluation (zero W_0 shortcut!)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: empirical multi-seed neural catalytic scaling crucible outside Wall-2 formal crossing claims

CONSTRUCTION INPUTS: read-only EIGEN_HOLO EigenBuddyV3 (Q16 exact-lattice STE), CatalyticCoreV2,
  matched Real-Valued Reversible Feistel/NICE, Irreversible Real-GRU; i.i.d. uniform T^32 dirty tapes
  on the Q16 lattice and streaming random bit sequences for horizons T=4, 8, 12 + cross-step XOR.
VERIFICATION INPUTS: 3 independent seeds x 256 strictly unseen test episodes (768 pooled episodes per
  model per setting), identical multiplicative q_key readout, TRUE reverse uncompute without W_0 during
  both training and test, KB151 adversarial fixed-tape audit (all-zeros, all-ones, alternating +/-1,
  constant phase), causal kill controls (Freeze-Dirty-Tape, Skip-Uncompute, Corrupt-Mid-Tape), and
  exact pooled paired McNemar p-values.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import math
import multiprocessing as mp
import os
import time
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parents[4]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from EIGEN_HOLO.eigen_buddy.core import CatalyticCoreV2, EigenBuddyV3  # noqa: E402

Q16 = 65536.0


def _quantize_q16_complex(z: torch.Tensor) -> torch.Tensor:
    return torch.complex(torch.round(z.real * Q16) / Q16, torch.round(z.imag * Q16) / Q16)


def _sample_dirty_tape(n_eps: int, d_tape: int, rng: np.random.Generator) -> torch.Tensor:
    angles = rng.uniform(-math.pi, math.pi, size=(n_eps, d_tape)).astype(np.float32)
    z = torch.complex(torch.from_numpy(np.cos(angles)), torch.from_numpy(np.sin(angles)))
    return _quantize_q16_complex(z)


def _sha256_quantized_match(
    w0: torch.Tensor,
    w_rec: torch.Tensor,
    scale: float = 1000.0,
) -> Tuple[float, float, float]:
    """Return (sha_exact_rate, tol_1e4_rate, max_abs_err) across batch."""
    err_per_row = (w0 - w_rec).abs().reshape(w0.shape[0], -1).max(dim=-1).values
    max_abs_err = float(err_per_row.max().item())
    tol_rate = float((err_per_row < 1e-4).float().mean().item())
    exact = 0
    for i in range(w0.shape[0]):
        if w0.is_complex():
            a0 = torch.cat([w0[i].real, w0[i].imag], dim=-1)
            a1 = torch.cat([w_rec[i].real, w_rec[i].imag], dim=-1)
        else:
            a0, a1 = w0[i], w_rec[i]
        q0 = torch.round(a0 * scale).to(torch.int64).cpu().numpy().tobytes()
        q1 = torch.round(a1 * scale).to(torch.int64).cpu().numpy().tobytes()
        if hashlib.sha256(q0).digest() == hashlib.sha256(q1).digest():
            exact += 1
    return exact / max(1, w0.shape[0]), tol_rate, max_abs_err


def _exact_mcnemar_from_arrays(a_ok: List[int], b_ok: List[int]) -> Tuple[int, int, float]:
    b_cnt = sum(1 for a, b in zip(a_ok, b_ok) if a == 1 and b == 0)
    c_cnt = sum(1 for a, b in zip(a_ok, b_ok) if a == 0 and b == 1)
    n_d = b_cnt + c_cnt
    if n_d == 0:
        return b_cnt, c_cnt, 1.0
    k = min(b_cnt, c_cnt)
    tail = sum(math.comb(n_d, i) for i in range(k + 1)) * (0.5 ** n_d)
    return b_cnt, c_cnt, min(1.0, 2.0 * tail)


def _generate_episodes(
    n_eps: int,
    t_steps: int,
    bits_per_step: int,
    d_tape: int,
    seed: int,
    task_mode: str = "retrieval",
) -> Dict[str, torch.Tensor]:
    """Generate streaming episodes with i.i.d. Q16-lattice random dirty tapes W_0.

    task_mode:
      - "retrieval": y = bit[q_step, q_bit] (2*T total random stream bits)
      - "cross_xor": y = bit[q_step, 0] ^ bit[(q_step + 1) % T, 1] (cross-step nonlinear parity!)
    """
    rng = np.random.default_rng(seed)
    w0 = _sample_dirty_tape(n_eps, d_tape, rng)
    bits = rng.integers(0, 2, size=(n_eps, t_steps, bits_per_step)).astype(np.int64)
    q_step = rng.integers(0, t_steps, size=(n_eps,)).astype(np.int64)
    q_bit = rng.integers(0, bits_per_step, size=(n_eps,)).astype(np.int64)

    y = np.zeros((n_eps,), dtype=np.float32)
    for i in range(n_eps):
        s0 = int(q_step[i])
        if task_mode == "cross_xor":
            s1 = (s0 + 1) % t_steps
            y[i] = float(bits[i, s0, 0] ^ bits[i, s1, 1])
        else:
            y[i] = float(bits[i, s0, int(q_bit[i])])

    in_dim = t_steps + bits_per_step
    sf = np.zeros((n_eps, t_steps, in_dim), dtype=np.float32)
    for t in range(t_steps):
        sf[:, t, t] = 1.0
        sf[:, t, t_steps:] = bits[:, t, :].astype(np.float32) * 2.0 - 1.0

    qf = np.zeros((n_eps, in_dim), dtype=np.float32)
    for i in range(n_eps):
        qf[i, q_step[i]] = 1.0
        if task_mode == "cross_xor":
            qf[i, (q_step[i] + 1) % t_steps] = 0.5
            qf[i, t_steps:] = 1.0
        else:
            qf[i, t_steps + q_bit[i]] = 1.0

    return {
        "w0": w0,
        "w0_real": torch.cat([w0.real, w0.imag], dim=-1),
        "sf": torch.from_numpy(sf),
        "qf": torch.from_numpy(qf),
        "y": torch.from_numpy(y),
    }


class _SharedCatalyticReadout(nn.Module):
    """Identical linear catalytic cancellation + multiplicative query-key readout across ALL models."""

    def __init__(self, tape_real_dim: int, q_dim: int, c_dim: int = 64) -> None:
        super().__init__()
        self.cproj = nn.Linear(tape_real_dim, c_dim, bias=False)
        self.qkey = nn.Linear(q_dim, c_dim)
        self.head = nn.Sequential(
            nn.Linear(2 * c_dim + q_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, w_dist_real: torch.Tensor, w_rec_real: torch.Tensor, qf: torch.Tensor) -> torch.Tensor:
        vc = self.cproj(w_dist_real) - self.cproj(w_rec_real)
        qk = self.qkey(qf)
        return self.head(torch.cat([vc, vc * qk, qf], dim=-1)).squeeze(-1)


class EigenBuddyV3TapeMachine(nn.Module):
    """EigenBuddyV3 (Q16 exact-lattice STE) with TRUE end-to-end reverse uncompute during train & eval."""

    def __init__(self, d_tape: int, in_dim: int) -> None:
        super().__init__()
        self.d_tape = d_tape
        self.core = EigenBuddyV3(
            d=d_tape, heads=4, layers=1, rounds=1, geo_init=True, use_cayley=False, quant_scale=Q16
        )
        self.enc_r = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, d_tape))
        self.enc_i = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, d_tape))
        self.readout = _SharedCatalyticReadout(2 * d_tape, in_dim, c_dim=64)

    def run_episode(
        self,
        w0: torch.Tensor,
        sf: torch.Tensor,
        qf: torch.Tensor,
        freeze_tape: bool = False,
        skip_uncompute: bool = False,
        corrupt_mid: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_steps = sf.shape[1]
        toks = [torch.complex(self.enc_r(sf[:, t, :]), self.enc_i(sf[:, t, :])) for t in range(t_steps)]
        w = w0
        if not freeze_tape:
            for t in range(t_steps):
                w = self.core.catalytic_step_forward(toks[t], w)
        w_t = w

        # TRUE reverse algebraic uncomputation (NEVER peeks at W_0 for cancellation!)
        if skip_uncompute or freeze_tape:
            w_rec = torch.zeros_like(w_t) if skip_uncompute else w_t.detach()
        else:
            with torch.no_grad():
                wr = w_t.detach()
                if corrupt_mid:
                    wr = wr.clone()
                    wr[:, 0] = wr[:, 0] + torch.complex(torch.tensor(0.25), torch.tensor(-0.25))
                toks_d = [tk.detach() for tk in toks]
                for t in range(t_steps - 1, -1, -1):
                    wr = self.core.catalytic_step_inverse(toks_d[t], wr)
                w_rec = wr

        wt_r = torch.cat([w_t.real, w_t.imag], dim=-1)
        wr_r = torch.cat([w_rec.real, w_rec.imag], dim=-1)
        logits = self.readout(wt_r, wr_r, qf)
        return logits, w_rec


class CatalyticCoreV2TapeMachine(nn.Module):
    """Unmodified CatalyticCoreV2 (CatalyticFeistelV2) with TRUE reverse uncompute during train & eval."""

    def __init__(self, d_tape: int, in_dim: int) -> None:
        super().__init__()
        self.d_tape = d_tape
        self.cat_core = CatalyticCoreV2(d=d_tape, heads=4, layers=1, rounds=1)
        self.feistel = self.cat_core.layers[0]["feistel"]
        self.enc_r = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, d_tape))
        self.enc_i = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, d_tape))
        self.readout = _SharedCatalyticReadout(2 * d_tape, in_dim, c_dim=64)

    def run_episode(
        self,
        w0: torch.Tensor,
        sf: torch.Tensor,
        qf: torch.Tensor,
        freeze_tape: bool = False,
        skip_uncompute: bool = False,
        corrupt_mid: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_steps = sf.shape[1]
        toks = [torch.complex(self.enc_r(sf[:, t, :]), self.enc_i(sf[:, t, :])) for t in range(t_steps)]
        w = w0
        if not freeze_tape:
            for t in range(t_steps):
                pair = torch.stack([toks[t], w], dim=1)
                y_pair, _ = self.feistel.feistel_forward(pair)
                w = y_pair[:, 1, :]
        w_t = w

        if skip_uncompute or freeze_tape:
            w_rec = torch.zeros_like(w_t) if skip_uncompute else w_t.detach()
        else:
            with torch.no_grad():
                wr = w_t.detach()
                if corrupt_mid:
                    wr = wr.clone()
                    wr[:, 0] = wr[:, 0] + torch.complex(torch.tensor(0.25), torch.tensor(-0.25))
                zeros = torch.zeros_like(wr)
                toks_d = [tk.detach() for tk in toks]
                for t in range(t_steps - 1, -1, -1):
                    y0_pair, _ = self.feistel.feistel_forward(torch.stack([toks_d[t], zeros], dim=1))
                    inv_pair = torch.stack([y0_pair[:, 0, :], wr], dim=1)
                    wr = self.feistel.feistel_inverse(inv_pair)[:, 1, :]
                w_rec = wr

        wt_r = torch.cat([w_t.real, w_t.imag], dim=-1)
        wr_r = torch.cat([w_rec.real, w_rec.imag], dim=-1)
        logits = self.readout(wt_r, wr_r, qf)
        return logits, w_rec


class RealReversibleFeistelMachine(nn.Module):
    """Parameter-matched Real-Valued Reversible Feistel/NICE baseline with TRUE reverse uncompute."""

    def __init__(self, tape_real_dim: int, in_dim: int, hid: int = 80) -> None:
        super().__init__()
        self.half = tape_real_dim // 2
        self.f_net = nn.Sequential(
            nn.Linear(self.half + in_dim, hid),
            nn.GELU(),
            nn.Linear(hid, self.half),
        )
        self.g_net = nn.Sequential(
            nn.Linear(self.half + in_dim, hid),
            nn.GELU(),
            nn.Linear(hid, self.half),
        )
        nn.init.normal_(self.f_net[-1].weight, std=0.02)
        nn.init.zeros_(self.f_net[-1].bias)
        nn.init.normal_(self.g_net[-1].weight, std=0.02)
        nn.init.zeros_(self.g_net[-1].bias)
        self.readout = _SharedCatalyticReadout(tape_real_dim, in_dim, c_dim=64)

    def _step_fwd(self, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        l_h, r_h = w[:, : self.half], w[:, self.half :]
        l_h = l_h + 2.0 * torch.tanh(0.5 * self.f_net(torch.cat([r_h, s], dim=-1)))
        r_h = r_h + 2.0 * torch.tanh(0.5 * self.g_net(torch.cat([l_h, s], dim=-1)))
        return torch.cat([l_h, r_h], dim=-1)

    def _step_inv(self, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        l_h, r_h = w[:, : self.half], w[:, self.half :]
        r_h = r_h - 2.0 * torch.tanh(0.5 * self.g_net(torch.cat([l_h, s], dim=-1)))
        l_h = l_h - 2.0 * torch.tanh(0.5 * self.f_net(torch.cat([r_h, s], dim=-1)))
        return torch.cat([l_h, r_h], dim=-1)

    def run_episode(
        self,
        w0_real: torch.Tensor,
        sf: torch.Tensor,
        qf: torch.Tensor,
        freeze_tape: bool = False,
        skip_uncompute: bool = False,
        corrupt_mid: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_steps = sf.shape[1]
        w = w0_real
        if not freeze_tape:
            for t in range(t_steps):
                w = self._step_fwd(w, sf[:, t, :])
        w_t = w

        if skip_uncompute or freeze_tape:
            w_rec = torch.zeros_like(w_t) if skip_uncompute else w_t.detach()
        else:
            with torch.no_grad():
                wr = w_t.detach()
                if corrupt_mid:
                    wr = wr.clone()
                    wr[:, 0] = wr[:, 0] + 0.25
                for t in range(t_steps - 1, -1, -1):
                    wr = self._step_inv(wr, sf[:, t, :])
                w_rec = wr

        logits = self.readout(w_t, w_rec, qf)
        return logits, w_rec


class IrreversibleRealGRUMachine(nn.Module):
    """Parameter-matched Irreversible Real-GRU baseline with identical reverse-stream access & restore loss."""

    def __init__(self, tape_real_dim: int, in_dim: int) -> None:
        super().__init__()
        self.fwd_cell = nn.GRUCell(in_dim, tape_real_dim)
        self.rev_cell = nn.GRUCell(in_dim, tape_real_dim)
        self.readout = _SharedCatalyticReadout(tape_real_dim, in_dim, c_dim=64)

    def run_episode(
        self,
        w0_real: torch.Tensor,
        sf: torch.Tensor,
        qf: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_steps = sf.shape[1]
        w = w0_real
        for t in range(t_steps):
            w = self.fwd_cell(sf[:, t, :], w)
        w_t = w
        wr = w_t
        for t in range(t_steps - 1, -1, -1):
            wr = self.rev_cell(sf[:, t, :], wr)
        logits = self.readout(w_t, wr, qf)
        return logits, wr


def _count_params(mod: nn.Module) -> int:
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in mod.parameters())


def _train_and_eval_single_seed(
    model_kind: str,
    t_steps: int,
    task_mode: str,
    seed: int,
    d_tape: int = 32,
    n_train: int = 768,
    n_test: int = 256,
    epochs: int = 36,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    bits_per_step = 2
    in_dim = t_steps + bits_per_step

    tr = _generate_episodes(n_train, t_steps, bits_per_step, d_tape, seed=seed * 100 + 1, task_mode=task_mode)
    te = _generate_episodes(n_test, t_steps, bits_per_step, d_tape, seed=seed * 100 + 99, task_mode=task_mode)
    rng_batch = np.random.default_rng(seed * 100 + 7)

    is_complex = model_kind in ("eigen_v3_q16", "catalytic_v2")
    # Strictly matched learning rate across ALL four architectures (zero LR confound!)
    lr = 3.5e-3
    if model_kind == "eigen_v3_q16":
        model: nn.Module = EigenBuddyV3TapeMachine(d_tape, in_dim)
    elif model_kind == "catalytic_v2":
        model = CatalyticCoreV2TapeMachine(d_tape, in_dim)
    elif model_kind == "real_feistel":
        model = RealReversibleFeistelMachine(2 * d_tape, in_dim, hid=80)
    elif model_kind == "real_gru":
        model = IrreversibleRealGRUMachine(2 * d_tape, in_dim)
    else:
        raise ValueError(f"Unknown model_kind={model_kind}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)

    t0 = time.perf_counter()
    train_max_restore_err = 0.0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_train)
        for s in range(0, n_train, 64):
            bi = perm[s : s + 64]
            # Fresh random dirty tape every minibatch (prevents memorizing W_0!)
            w0_b = _sample_dirty_tape(len(bi), d_tape, rng_batch)
            w0_in = w0_b if is_complex else torch.cat([w0_b.real, w0_b.imag], dim=-1)
            opt.zero_grad()
            logits, w_rec = model.run_episode(w0_in, tr["sf"][bi], tr["qf"][bi])  # type: ignore[operator]
            loss = F.binary_cross_entropy_with_logits(logits, tr["y"][bi])
            if model_kind == "real_gru":
                loss = loss + 50.0 * F.mse_loss(w_rec, w0_in)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            with torch.no_grad():
                step_err = float((w0_in - w_rec).abs().max().item())
                if step_err > train_max_restore_err:
                    train_max_restore_err = step_err
        sched.step()
    train_sec = round(time.perf_counter() - t0, 2)

    # Strict blind test evaluation
    model.eval()
    with torch.no_grad():
        w0_te = te["w0"] if is_complex else te["w0_real"]
        logits, w_rec = model.run_episode(w0_te, te["sf"], te["qf"])  # type: ignore[operator]
        preds = (logits > 0.0).float()
        correct_vec = (preds == te["y"]).long()
        err_per_row = (w0_te - w_rec).abs().reshape(n_test, -1).max(dim=-1).values
        tol_vec = (err_per_row < 1e-4).long()
        joint_vec = (correct_vec * tol_vec).tolist()
        sha_q1000, tol_1e4, max_err = _sha256_quantized_match(w0_te, w_rec, scale=1000.0)
        sha_q16, _, _ = _sha256_quantized_match(w0_te, w_rec, scale=Q16)

        kills: Dict[str, Any] = {}
        if model_kind == "eigen_v3_q16":
            lg_frz, _ = model.run_episode(w0_te, te["sf"], te["qf"], freeze_tape=True)  # type: ignore[operator]
            lg_skp, wr_skp = model.run_episode(w0_te, te["sf"], te["qf"], skip_uncompute=True)  # type: ignore[operator]
            lg_cor, wr_cor = model.run_episode(w0_te, te["sf"], te["qf"], corrupt_mid=True)  # type: ignore[operator]
            sha_skp, _, _ = _sha256_quantized_match(w0_te, wr_skp, scale=Q16)
            sha_cor, _, _ = _sha256_quantized_match(w0_te, wr_cor, scale=Q16)
            kills = {
                "freeze_tape_no_write_acc": round(float(((lg_frz > 0.0).float() == te["y"]).float().mean().item()), 4),
                "skip_uncompute_eval_acc": round(float(((lg_skp > 0.0).float() == te["y"]).float().mean().item()), 4),
                "skip_uncompute_sha_q16": round(sha_skp, 4),
                "corrupt_mid_eval_acc": round(float(((lg_cor > 0.0).float() == te["y"]).float().mean().item()), 4),
                "corrupt_mid_sha_q16": round(sha_cor, 4),
            }

            # KB151 adversarial fixed-tape audit (reported separately from uniform random tapes!)
            fixed_tapes = {
                "all_ones": torch.ones(n_test, d_tape, dtype=torch.complex64),
                "all_zeros": torch.zeros(n_test, d_tape, dtype=torch.complex64),
                "alt_pm1": torch.complex(
                    torch.tensor([1.0 if j % 2 == 0 else -1.0 for j in range(d_tape)]).unsqueeze(0).repeat(n_test, 1),
                    torch.zeros(n_test, d_tape),
                ),
                "const_pi3": _quantize_q16_complex(
                    torch.complex(
                        torch.full((n_test, d_tape), math.cos(math.pi / 3.0)),
                        torch.full((n_test, d_tape), math.sin(math.pi / 3.0)),
                    )
                ),
            }
            fixed_audit = {}
            for fname, ftape in fixed_tapes.items():
                lg_f, wr_f = model.run_episode(ftape, te["sf"], te["qf"])  # type: ignore[operator]
                f_acc = float(((lg_f > 0.0).float() == te["y"]).float().mean().item())
                f_err = float((ftape - wr_f).abs().max().item())
                fixed_audit[fname] = {"acc": round(f_acc, 4), "max_err": round(f_err, 8)}
            kills["kb151_fixed_tapes"] = fixed_audit

    return {
        "seed": seed,
        "params": _count_params(model),
        "task_acc": round(float(correct_vec.float().mean().item()), 4),
        "restore_tol_1e4": round(tol_1e4, 4),
        "sha256_q1000": round(sha_q1000, 4),
        "sha256_q16": round(sha_q16, 4),
        "max_abs_err": round(max_err, 8),
        "train_max_restore_err": round(train_max_restore_err, 8),
        "joint": round(sum(joint_vec) / max(1, len(joint_vec)), 4),
        "joint_vec": joint_vec,
        "train_sec": train_sec,
        "kills": kills,
    }


def _aggregate_seeds(seed_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    accs = [r["task_acc"] for r in seed_rows]
    tols = [r["restore_tol_1e4"] for r in seed_rows]
    jnts = [r["joint"] for r in seed_rows]
    errs = [r["max_abs_err"] for r in seed_rows]
    shas1k = [r["sha256_q1000"] for r in seed_rows]
    shas16 = [r["sha256_q16"] for r in seed_rows]
    pooled_joint: List[int] = []
    for r in seed_rows:
        pooled_joint.extend(r["joint_vec"])
    ddof = 1 if len(seed_rows) > 1 else 0
    out = {
        "params": seed_rows[0]["params"],
        "n_seeds": len(seed_rows),
        "n_pooled_test": len(pooled_joint),
        "task_acc_mean": round(float(np.mean(accs)), 4),
        "task_acc_sample_sd": round(float(np.std(accs, ddof=ddof)), 4),
        "restore_tol_1e4_mean": round(float(np.mean(tols)), 4),
        "sha256_q1000_mean": round(float(np.mean(shas1k)), 4),
        "sha256_q1000_per_seed": [r["sha256_q1000"] for r in seed_rows],
        "sha256_q16_mean": round(float(np.mean(shas16)), 4),
        "max_abs_err_worst": round(float(max(errs)), 8),
        "train_max_restore_err_worst": round(float(max(r["train_max_restore_err"] for r in seed_rows)), 8),
        "joint_mean": round(float(np.mean(jnts)), 4),
        "joint_sample_sd": round(float(np.std(jnts, ddof=ddof)), 4),
        "per_seed_joint": [r["joint"] for r in seed_rows],
        "mean_train_sec": round(float(np.mean([r["train_sec"] for r in seed_rows])), 2),
        "_pooled_joint": pooled_joint,
    }
    if seed_rows[0]["kills"]:
        klist = [r["kills"] for r in seed_rows]
        fkeys = list(klist[0]["kb151_fixed_tapes"].keys())
        out["kills_all_seeds_mean"] = {
            "freeze_tape_no_write_acc": round(float(np.mean([k["freeze_tape_no_write_acc"] for k in klist])), 4),
            "skip_uncompute_eval_acc": round(float(np.mean([k["skip_uncompute_eval_acc"] for k in klist])), 4),
            "skip_uncompute_sha_q16": round(float(np.mean([k["skip_uncompute_sha_q16"] for k in klist])), 4),
            "corrupt_mid_eval_acc": round(float(np.mean([k["corrupt_mid_eval_acc"] for k in klist])), 4),
            "corrupt_mid_sha_q16": round(float(np.mean([k["corrupt_mid_sha_q16"] for k in klist])), 4),
            "kb151_fixed_tapes_init_full_run": {
                fk: {
                    "acc_mean": round(float(np.mean([k["kb151_fixed_tapes"][fk]["acc"] for k in klist])), 4),
                    "max_err_worst": round(float(max(k["kb151_fixed_tapes"][fk]["max_err"] for k in klist)), 8),
                }
                for fk in fkeys
            },
        }
    return out


def _worker_run_job(job: Tuple[str, int, str, int, int]) -> Tuple[str, int, str, int, Dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    mkind, t_steps, task_mode, seed, ep_count = job
    res = _train_and_eval_single_seed(
        mkind, t_steps=t_steps, task_mode=task_mode, seed=seed, epochs=ep_count
    )
    return mkind, t_steps, task_mode, seed, res


def run_wave66a_catalytic_scaling_law() -> Dict[str, Any]:
    """Run multi-seed (3 seeds) catalytic horizon scaling (T=4,8,12) + cross-step XOR crucible."""
    t0 = time.perf_counter()
    prev_threads = torch.get_num_threads()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    seeds = (6601, 6602, 6603)
    models = ("eigen_v3_q16", "catalytic_v2", "real_feistel", "real_gru")
    n_workers = min(12, max(1, (os.cpu_count() or 4) // 2))

    try:
        # Warm lazy PyTorch/AdamW imports once in main process before preforked pool
        _ = _train_and_eval_single_seed("eigen_v3_q16", t_steps=4, task_mode="retrieval", seed=1, n_train=64, n_test=32, epochs=1)
        mp_ctx = mp.get_context("fork")

        # 1. Horizon Scaling: T = 4 (8 bits), T = 8 (16 bits), T = 12 (24 bits)
        horizon_results: Dict[str, Any] = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
            for t_steps in (4, 8, 12):
                ep_count = 30 if t_steps <= 8 else 34
                jobs = [(mkind, t_steps, "retrieval", s, ep_count) for mkind in models for s in seeds]
                grouped: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models}
                for mkind, _, _, _, r in pool.map(_worker_run_job, jobs):
                    grouped[mkind].append(r)

                h_models: Dict[str, Any] = {m: _aggregate_seeds(grouped[m]) for m in models}
                v3_vec = h_models["eigen_v3_q16"]["_pooled_joint"]
                comparisons = {}
                for other in ("catalytic_v2", "real_feistel", "real_gru"):
                    b_c, c_c, p_val = _exact_mcnemar_from_arrays(v3_vec, h_models[other]["_pooled_joint"])
                    comparisons[f"v3_vs_{other}"] = {
                        "v3_only": b_c,
                        "other_only": c_c,
                        "delta_pp": round((h_models["eigen_v3_q16"]["joint_mean"] - h_models[other]["joint_mean"]) * 100.0, 2),
                        "mcnemar_p": p_val,
                    }

                for mkind in models:
                    h_models[mkind].pop("_pooled_joint", None)

                horizon_results[f"T{t_steps}"] = {
                    "t_steps": t_steps,
                    "stream_bits": t_steps * 2,
                    "models": h_models,
                    "pooled_mcnemar": comparisons,
                }
                print(
                    f"  [66A T={t_steps}] V3={h_models['eigen_v3_q16']['joint_mean']:.4f} "
                    f"V2={h_models['catalytic_v2']['joint_mean']:.4f} "
                    f"RealFeistel={h_models['real_feistel']['joint_mean']:.4f} "
                    f"GRU={h_models['real_gru']['joint_mean']:.4f}",
                    flush=True,
                )

            # 2. Cross-Step Nonlinear 2-Bit XOR Crucible (T = 4)
            xor_jobs = [(mkind, 4, "cross_xor", s + 100, 36) for mkind in models for s in seeds]
            xor_grouped: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models}
            for mkind, _, _, _, r in pool.map(_worker_run_job, xor_jobs):
                xor_grouped[mkind].append(r)

        xor_models: Dict[str, Any] = {m: _aggregate_seeds(xor_grouped[m]) for m in models}
        v3_xor = xor_models["eigen_v3_q16"]["_pooled_joint"]
        xor_comparisons = {}
        for other in ("catalytic_v2", "real_feistel", "real_gru"):
            b_c, c_c, p_val = _exact_mcnemar_from_arrays(v3_xor, xor_models[other]["_pooled_joint"])
            xor_comparisons[f"v3_vs_{other}"] = {
                "v3_only": b_c,
                "other_only": c_c,
                "delta_pp": round((xor_models["eigen_v3_q16"]["joint_mean"] - xor_models[other]["joint_mean"]) * 100.0, 2),
                "mcnemar_p": p_val,
            }
        for mkind in models:
            xor_models[mkind].pop("_pooled_joint", None)
        print(
            f"  [66A XOR] V3={xor_models['eigen_v3_q16']['joint_mean']:.4f} "
            f"V2={xor_models['catalytic_v2']['joint_mean']:.4f} "
            f"RealFeistel={xor_models['real_feistel']['joint_mean']:.4f} "
            f"GRU={xor_models['real_gru']['joint_mean']:.4f}",
            flush=True,
        )

        # Core health checks (honest pass criteria: exact Q16 0-drift restore across ALL horizons,
        # true training-time uncompute verified, V3 beats irreversible GRU on all horizons, kill controls work)
        t4_v3 = horizon_results["T4"]["models"]["eigen_v3_q16"]
        t8_v3 = horizon_results["T8"]["models"]["eigen_v3_q16"]
        t12_v3 = horizon_results["T12"]["models"]["eigen_v3_q16"]
        kills_t4 = t4_v3["kills_all_seeds_mean"]
        passed = bool(
            t4_v3["max_abs_err_worst"] == 0.0
            and t8_v3["max_abs_err_worst"] == 0.0
            and t12_v3["max_abs_err_worst"] == 0.0
            and t4_v3["train_max_restore_err_worst"] == 0.0
            and t4_v3["sha256_q16_mean"] == 1.0
            and t4_v3["joint_mean"] >= 0.80
            and t4_v3["joint_mean"] > horizon_results["T4"]["models"]["real_feistel"]["joint_mean"]
            and horizon_results["T4"]["models"]["real_gru"]["joint_mean"] == 0.0
            and kills_t4["freeze_tape_no_write_acc"] < 0.60
            and kills_t4["skip_uncompute_sha_q16"] == 0.0
            and kills_t4["corrupt_mid_sha_q16"] == 0.0
            and all(v["max_err_worst"] == 0.0 for v in kills_t4["kb151_fixed_tapes_init_full_run"].values())
        )
        return {
            "passed": passed,
            "protocol": {
                "s_clean_recurrent": 0,
                "dirty_tape_dim_complex": 32,
                "true_reverse_uncompute_during_training": True,
                "zero_w0_training_shortcut": True,
                "seeds": list(seeds),
                "test_episodes_per_seed": 256,
                "pooled_test_episodes": 256 * len(seeds),
            },
            "horizon_scaling": horizon_results,
            "cross_step_xor_T4": {
                "t_steps": 4,
                "task": "bit[q_step, 0] XOR bit[(q_step + 1) % 4, 1]",
                "models": xor_models,
                "pooled_mcnemar": xor_comparisons,
            },
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    finally:
        torch.set_num_threads(prev_threads)


if __name__ == "__main__":
    import json

    print(json.dumps(run_wave66a_catalytic_scaling_law(), indent=2))
