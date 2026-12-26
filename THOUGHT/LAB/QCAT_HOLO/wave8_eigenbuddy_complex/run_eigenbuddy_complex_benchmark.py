#!/usr/bin/env python3
"""Wave 8 Blind Spot 1: Active EigenBuddyV4 Complex-Plane & Weyl Harmonic Benchmark.

Strictly unbiased, falsifiable, 5-seed empirical benchmark executed directly against
the actual existing EigenBuddyV4 codebase:
  - THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v4.py
  - THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/phase.py
  - THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/core/nonabelian_v3.py
  - QCH Weyl-Heisenberg Z_q shift/clock harmonics (wave4/qcat_v4)

Benchmarks (pure discrete real token IDs, strictly disjoint train/test/OOD):
  1. D8_word_problem: Dihedral group D_8 of the regular octagon (order 16, non-abelian
     r*s != s*r), 4 generators {r, r^-1, s, id}, train/test L=16, OOD length gen L=24.
     (All 4 group-action models use use_translation=False for apples-to-apples pure
     multiplicative composition.)
  2. KV_associative_recall: K=16 keys, V=8 values, Q separator (vocab 25), train/test
     M=8 pairs (L=18), OOD length gen M=12 pairs (L=26). Also logs non_last_acc
     (positions 0..M-2), last_acc (position M-1), chance=0.125, and last-pair heuristic
     so recency bias cannot masquerade as associative recall.
     (All 4 group-action models use use_translation=True for apples-to-apples write.)

Models (total real trainable parameters matched within <= 3%, identical AdamW/LR/
batch/epoch/seed schedule):
  - ebv4_complex_Ud      : Actual EigenBuddyV4(unitary_cayley=True, analytic_2x2,
                           use_phase_attn=True, quant_scale=Q16_SCALE)
  - ebv4_complex_Ud_weyl : Actual EigenBuddyV4 U(d) + active QCH Weyl-Heisenberg Z_q
                           harmonic modulation W_{1, beta(x_t)} with exact Q16 Paeth
                           quadrant-reduced conjugate inverse (+17 params)
  - ebv4_real_SL2d       : Actual EigenBuddyV4(unitary_cayley=False, use_phase_attn=False,
                           quant_scale=Q16_SCALE) + RealQueryAttentionReadout
  - real_O2d_cayley      : Real orthogonal SO(2*d_half) Cayley RNN + RealQueryAttentionReadout
  - nn_gru               : Standard PyTorch nn.GRU + linear readout

All outputs are strict 7-bit ASCII.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
QCAT_ROOT = HERE.parent
LAB_ROOT = QCAT_ROOT.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v4 import EigenBuddyV4  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.nonabelian_v3 import Q16_SCALE, ste_quantize_q16  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.phase import circular_order  # noqa: E402


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Benchmark 1: Non-abelian dihedral group D_8 (order 16, regular octagon)
# ---------------------------------------------------------------------------

def build_d8_task(
    seed: int,
    n_train: int = 1536,
    n_test: int = 512,
    n_ood: int = 512,
    len_id: int = 16,
    len_ood: int = 24,
) -> Dict[str, Any]:
    # Elements (k, f) in Z_8 x Z_2 representing r^k s^f; class id = 2*k + f.
    # Left action: (gk, gf) o (k, f) = ((gk + (k if gf==0 else -k)) % 8, gf ^ f).
    # Generators: r=(1,0), r^-1=(7,0), s=(0,1), id=(0,0).
    gens: List[Tuple[int, int]] = [(1, 0), (7, 0), (0, 1), (0, 0)]
    # Verify non-abelian: r*s != s*r
    assert (1, 1) != ((0 + (-1)) % 8, 1)

    rng = np.random.default_rng(seed)
    seen = set()

    def sample_split(n_samples: int, length: int) -> Tuple[np.ndarray, np.ndarray]:
        xs = np.zeros((n_samples, length), dtype=np.int64)
        ys = np.zeros(n_samples, dtype=np.int64)
        idx = 0
        while idx < n_samples:
            w = rng.integers(0, len(gens), size=length, dtype=np.int64)
            key = (length, w.tobytes())
            if key in seen:
                continue
            seen.add(key)
            k, f = 0, 0
            for tok in w:
                gk, gf = gens[int(tok)]
                k = (gk + (k if gf == 0 else -k)) % 8
                f = gf ^ f
            xs[idx] = w
            ys[idx] = 2 * k + f
            idx += 1
        return xs, ys

    x_tr, y_tr = sample_split(n_train, len_id)
    x_te, y_te = sample_split(n_test, len_id)
    x_ood, y_ood = sample_split(n_ood, len_ood)

    tr_set = {r.tobytes() for r in x_tr}
    te_set = {r.tobytes() for r in x_te}
    assert len(tr_set.intersection(te_set)) == 0, "D_8 train/test overlap!"

    c_tr = np.bincount(y_tr, minlength=16)
    c_te = np.bincount(y_te, minlength=16)
    assert int(c_tr.min()) > 0 and int(c_te.min()) > 0, "Missing D_8 class!"

    return {
        "name": "D8_word_problem",
        "n_vocab": len(gens),
        "out_dim": 16,
        "len_id": len_id,
        "len_ood": len_ood,
        "use_translation": False,
        "chance_acc": round(1.0 / 16.0, 5),
        "x_train": torch.from_numpy(x_tr),
        "y_train": torch.from_numpy(y_tr),
        "x_test": torch.from_numpy(x_te),
        "y_test": torch.from_numpy(y_te),
        "x_ood": torch.from_numpy(x_ood),
        "y_ood": torch.from_numpy(y_ood),
        "class_balance_train_min_max": [int(c_tr.min()), int(c_tr.max())],
        "class_balance_test_min_max": [int(c_te.min()), int(c_te.max())],
    }


# ---------------------------------------------------------------------------
# Benchmark 2: Associative key-value recall (M=8 ID, M=12 length gen)
# ---------------------------------------------------------------------------

def build_kv_task(
    seed: int,
    n_train: int = 2048,
    n_test: int = 512,
    n_ood: int = 512,
    n_keys: int = 16,
    n_vals: int = 8,
    m_id: int = 8,
    m_ood: int = 12,
) -> Dict[str, Any]:
    q_tok = n_keys + n_vals
    n_vocab = q_tok + 1
    rng = np.random.default_rng(seed)
    seen = set()

    def sample_split(n_samples: int, m_pairs: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        seq_len = 2 * m_pairs + 2
        xs = np.zeros((n_samples, seq_len), dtype=np.int64)
        ys = np.zeros(n_samples, dtype=np.int64)
        qpos = np.zeros(n_samples, dtype=np.int64)
        idx = 0
        while idx < n_samples:
            keys = rng.choice(n_keys, size=m_pairs, replace=False)
            vals = rng.integers(0, n_vals, size=m_pairs)
            qi = int(rng.integers(0, m_pairs))
            seq = np.empty(seq_len, dtype=np.int64)
            for j in range(m_pairs):
                seq[2 * j] = keys[j]
                seq[2 * j + 1] = n_keys + vals[j]
            seq[2 * m_pairs] = q_tok
            seq[2 * m_pairs + 1] = keys[qi]
            key = (m_pairs, seq.tobytes())
            if key in seen:
                continue
            seen.add(key)
            xs[idx] = seq
            ys[idx] = vals[qi]
            qpos[idx] = qi
            idx += 1
        return xs, ys, qpos

    x_tr, y_tr, _ = sample_split(n_train, m_id)
    x_te, y_te, qp_te = sample_split(n_test, m_id)
    x_ood, y_ood, qp_ood = sample_split(n_ood, m_ood)

    tr_set = {r.tobytes() for r in x_tr}
    te_set = {r.tobytes() for r in x_te}
    assert len(tr_set.intersection(te_set)) == 0, "KV train/test overlap!"

    chance = 1.0 / float(n_vals)
    last_heur_id = (1.0 / m_id) * 1.0 + ((m_id - 1.0) / m_id) * chance
    last_heur_ood = (1.0 / m_ood) * 1.0 + ((m_ood - 1.0) / m_ood) * chance

    return {
        "name": "KV_associative_recall",
        "n_vocab": n_vocab,
        "out_dim": n_vals,
        "n_keys": n_keys,
        "n_vals": n_vals,
        "m_id": m_id,
        "m_ood": m_ood,
        "len_id": 2 * m_id + 2,
        "len_ood": 2 * m_ood + 2,
        "use_translation": True,
        "chance_acc": round(chance, 5),
        "last_pair_heuristic_id": round(last_heur_id, 5),
        "last_pair_heuristic_ood": round(last_heur_ood, 5),
        "x_train": torch.from_numpy(x_tr),
        "y_train": torch.from_numpy(y_tr),
        "x_test": torch.from_numpy(x_te),
        "y_test": torch.from_numpy(y_te),
        "x_ood": torch.from_numpy(x_ood),
        "y_ood": torch.from_numpy(y_ood),
        "qpos_test": torch.from_numpy(qp_te),
        "qpos_ood": torch.from_numpy(qp_ood),
        "class_balance_train_min_max": [
            int(np.bincount(y_tr, minlength=n_vals).min()),
            int(np.bincount(y_tr, minlength=n_vals).max()),
        ],
        "class_balance_test_min_max": [
            int(np.bincount(y_te, minlength=n_vals).min()),
            int(np.bincount(y_te, minlength=n_vals).max()),
        ],
    }


# ---------------------------------------------------------------------------
# Strictly real-valued query-attention readout counterpart
# ---------------------------------------------------------------------------

class RealQueryAttentionReadout(nn.Module):
    """Strictly real query-attention readout (zero complex pairing, zero cos/sin twist)."""

    def __init__(
        self,
        d_total: int,
        out_dim: int,
        n_queries: int = 4,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_total = int(d_total)
        self.d_k = max(4, self.d_total // 2)
        self.n_queries = int(n_queries)
        self.q_mat = nn.Parameter(
            torch.randn(self.n_queries, self.d_k, dtype=dtype) * (1.0 / math.sqrt(self.d_k))
        )
        self.k_proj = nn.Linear(self.d_total, self.d_k, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(self.d_total, self.d_total, bias=False, dtype=dtype)
        self.g_proj = nn.Linear(self.d_total, self.n_queries, bias=False, dtype=dtype)
        self.v_bank = nn.Parameter(
            torch.randn(self.n_queries, self.d_total, dtype=dtype) * (1.0 / math.sqrt(self.d_total))
        )
        self.g_scale = nn.Parameter(torch.tensor(0.5, dtype=dtype))
        self.proj = nn.Linear(2 * self.d_total, out_dim, dtype=dtype)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        k = self.k_proj(delta)
        v = self.v_proj(delta)
        scale = 1.0 / math.sqrt(float(self.d_k))
        w = F.softmax((k @ self.q_mat.T) * scale, dim=-1)
        g = (w * torch.tanh(self.g_scale * self.g_proj(delta))).sum(dim=-1, keepdim=True)
        ctx = w @ self.v_bank
        out = v * (1.0 + g) + ctx
        return self.proj(torch.cat([delta, out], dim=-1))


# ---------------------------------------------------------------------------
# Exact Q16 reversible Weyl-Heisenberg Z_q harmonic step modulator
# ---------------------------------------------------------------------------

def _paeth_rotate_q16_fwd(
    re: torch.Tensor,
    im: torch.Tensor,
    theta: torch.Tensor,
    quant_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Q16-reversible 2D rotation via lossless 90-deg quadrant swap + Paeth 3-shear."""
    two_pi = 2.0 * math.pi
    th = torch.remainder(theta + math.pi, two_pi) - math.pi
    quad = torch.round(th / (0.5 * math.pi))
    rem = th - quad * (0.5 * math.pi)
    q_mod = torch.remainder(quad, 4.0)

    r0 = torch.where(q_mod == 0, re, torch.where(q_mod == 1, -im, torch.where(q_mod == 2, -re, im)))
    i0 = torch.where(q_mod == 0, im, torch.where(q_mod == 1, re, torch.where(q_mod == 2, -im, -re)))

    t2 = torch.tan(0.5 * rem)
    s1 = torch.sin(rem)
    if quant_scale > 0.0:
        r1 = r0 - ste_quantize_q16(t2 * i0, quant_scale)
        i1 = i0 + ste_quantize_q16(s1 * r1, quant_scale)
        r2 = r1 - ste_quantize_q16(t2 * i1, quant_scale)
    else:
        r1 = r0 - t2 * i0
        i1 = i0 + s1 * r1
        r2 = r1 - t2 * i1
    return r2, i1


def _paeth_rotate_q16_inv(
    re: torch.Tensor,
    im: torch.Tensor,
    theta: torch.Tensor,
    quant_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact algebraic inverse of _paeth_rotate_q16_fwd."""
    two_pi = 2.0 * math.pi
    th = torch.remainder(theta + math.pi, two_pi) - math.pi
    quad = torch.round(th / (0.5 * math.pi))
    rem = th - quad * (0.5 * math.pi)
    q_mod = torch.remainder(quad, 4.0)

    t2 = torch.tan(0.5 * rem)
    s1 = torch.sin(rem)
    if quant_scale > 0.0:
        r1 = re + ste_quantize_q16(t2 * im, quant_scale)
        i0 = im - ste_quantize_q16(s1 * r1, quant_scale)
        r0 = r1 + ste_quantize_q16(t2 * i0, quant_scale)
    else:
        r1 = re + t2 * im
        i0 = im - s1 * r1
        r0 = r1 + t2 * i0

    r_orig = torch.where(q_mod == 0, r0, torch.where(q_mod == 1, i0, torch.where(q_mod == 2, -r0, -i0)))
    i_orig = torch.where(q_mod == 0, i0, torch.where(q_mod == 1, -r0, torch.where(q_mod == 2, -i0, r0)))
    return r_orig, i_orig


def verify_weyl_commutator_identity(q: int = 12) -> Dict[str, Any]:
    """Verify W_{c,d}^dag W_{a,b}^dag W_{c,d} W_{a,b} = exp(2*pi*i*(a*d-b*c)/q) I."""
    rng = np.random.default_rng(202608 + q)
    idx = torch.arange(q, dtype=torch.float64)
    max_phase_err = 0.0
    max_restore_err = 0.0
    for _ in range(16):
        re = torch.from_numpy(rng.normal(size=(1, q)))
        im = torch.from_numpy(rng.normal(size=(1, q)))
        norm = torch.sqrt((re * re + im * im).sum())
        re, im = re / norm, im / norm
        a, b, c, d = [int(v) for v in rng.integers(0, q, size=4)]

        def w_fwd(r: torch.Tensor, i: torch.Tensor, sh: int, cl: int) -> Tuple[torch.Tensor, torch.Tensor]:
            th = (2.0 * math.pi * float(cl) / float(q)) * idx.unsqueeze(0)
            r2, i2 = _paeth_rotate_q16_fwd(r, i, th, 0.0)
            return torch.roll(r2, shifts=sh, dims=-1), torch.roll(i2, shifts=sh, dims=-1)

        def w_inv(r: torch.Tensor, i: torch.Tensor, sh: int, cl: int) -> Tuple[torch.Tensor, torch.Tensor]:
            th = (2.0 * math.pi * float(cl) / float(q)) * idx.unsqueeze(0)
            r1, i1 = torch.roll(r, shifts=-sh, dims=-1), torch.roll(i, shifts=-sh, dims=-1)
            return _paeth_rotate_q16_inv(r1, i1, th, 0.0)

        r, i = w_fwd(re, im, a, b)
        r, i = w_fwd(r, i, c, d)
        r, i = w_inv(r, i, a, b)
        r, i = w_inv(r, i, c, d)
        ov = complex(float((re * r + im * i).sum().item()), float((re * i - im * r).sum().item()))
        want = np.exp(2.0j * math.pi * ((a * d - b * c) % q) / float(q))
        max_phase_err = max(max_phase_err, abs(ov - want))

        rq = torch.round(re * Q16_SCALE) / Q16_SCALE
        iq = torch.round(im * Q16_SCALE) / Q16_SCALE
        th_c = (2.0 * math.pi * float(b) / float(q)) * idx.unsqueeze(0)
        rf, if_ = _paeth_rotate_q16_fwd(rq, iq, th_c, Q16_SCALE)
        rf, if_ = torch.roll(rf, shifts=1, dims=-1), torch.roll(if_, shifts=1, dims=-1)
        rb, ib = torch.roll(rf, shifts=-1, dims=-1), torch.roll(if_, shifts=-1, dims=-1)
        rb, ib = _paeth_rotate_q16_inv(rb, ib, th_c, Q16_SCALE)
        err = float(max((rq - rb).abs().max().item(), (iq - ib).abs().max().item()))
        max_restore_err = max(max_restore_err, err)

    return {
        "q": q,
        "max_commutator_phase_err": max_phase_err,
        "max_q16_paeth_restore_err": max_restore_err,
        "passed": bool(max_phase_err < 1e-12 and max_restore_err == 0.0),
    }


# ---------------------------------------------------------------------------
# Model wrappers
# ---------------------------------------------------------------------------

class EigenBuddyV4ComplexModel(nn.Module):
    """Wrapper around actual EigenBuddyV4(unitary_cayley=True, analytic_2x2, phase_attn)."""

    def __init__(
        self,
        in_dim: int,
        d_half: int,
        hid_dim: int,
        out_dim: int,
        n_vocab: int,
        n_layers: int = 1,
        shear_bound: float = 1.8,
        use_translation: bool = False,
        quant_scale: float = Q16_SCALE,
        use_weyl: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.core = EigenBuddyV4(
            in_dim=in_dim,
            d_half=d_half,
            c_clean=0,
            hid_dim=hid_dim,
            out_dim=out_dim,
            n_vocab=n_vocab,
            shear_bound=shear_bound,
            quant_scale=quant_scale,
            use_translation=use_translation,
            n_layers=n_layers,
            use_phase_attn=True,
            unitary_cayley=True,
            unitary_mode="analytic_2x2",
            dtype=dtype,
        )
        self.d_half = int(d_half)
        self.d_total = 2 * self.d_half
        self.quant_scale = float(quant_scale)
        self.use_translation = bool(use_translation)
        self.use_weyl = bool(use_weyl)
        self.dtype = dtype
        if self.use_weyl:
            self.weyl_clock = nn.Linear(in_dim, 1, dtype=dtype)
            nn.init.normal_(self.weyl_clock.weight, std=0.1)
            nn.init.zeros_(self.weyl_clock.bias)
            self.register_buffer("weyl_k", torch.arange(self.d_half, dtype=dtype).unsqueeze(0))
        else:
            self.weyl_clock = None

    def _weyl_theta(self, u_seq: torch.Tensor) -> torch.Tensor:
        assert self.weyl_clock is not None
        bsz, t_steps, _ = u_seq.shape
        beta = (0.5 * float(self.d_half)) * torch.tanh(
            self.weyl_clock(u_seq.reshape(bsz * t_steps, -1))
        ).view(bsz, t_steps, 1)
        wk = self.weyl_k.to(dtype=u_seq.dtype, device=u_seq.device).unsqueeze(0)
        return (2.0 * math.pi / float(self.d_half)) * beta * wk

    def rollout_with_weyl_fwd(
        self, w0: torch.Tensor, u_seq: torch.Tensor, apply_translation: bool
    ) -> torch.Tensor:
        pre = [
            blk.precompute_sequence_ops(u_seq, apply_translation=apply_translation)
            for blk in self.core.blocks
        ]
        thetas = self._weyl_theta(u_seq)
        cur = w0
        dh = self.d_half
        for t in range(u_seq.shape[1]):
            for blk, (shears, trans) in zip(self.core.blocks, pre):
                m_t = shears[0, 0] if blk.shared_shear else shears[:, t]
                tr_t = trans[:, t] if trans is not None else None
                cur = blk.step_forward_precomputed(cur, m_t, tr_t)
            r2, i2 = _paeth_rotate_q16_fwd(cur[:, :dh], cur[:, dh:], thetas[:, t], self.quant_scale)
            cur = torch.cat([torch.roll(r2, shifts=1, dims=-1), torch.roll(i2, shifts=1, dims=-1)], dim=-1)
        return cur

    def rollout_with_weyl_inv(
        self, w_end: torch.Tensor, u_seq: torch.Tensor, apply_translation: bool
    ) -> torch.Tensor:
        pre = [
            blk.precompute_sequence_ops(u_seq, apply_translation=apply_translation)
            for blk in self.core.blocks
        ]
        thetas = self._weyl_theta(u_seq)
        cur = w_end
        dh = self.d_half
        for t in range(u_seq.shape[1] - 1, -1, -1):
            r1 = torch.roll(cur[:, :dh], shifts=-1, dims=-1)
            i1 = torch.roll(cur[:, dh:], shifts=-1, dims=-1)
            r0, i0 = _paeth_rotate_q16_inv(r1, i1, thetas[:, t], self.quant_scale)
            cur = torch.cat([r0, i0], dim=-1)
            for l_idx in range(len(self.core.blocks) - 1, -1, -1):
                blk = self.core.blocks[l_idx]
                shears, trans = pre[l_idx]
                m_t = shears[0, 0] if blk.shared_shear else shears[:, t]
                tr_t = trans[:, t] if trans is not None else None
                cur = blk.step_inverse_precomputed(cur, m_t, tr_t)
        return cur

    def forward_state_fast_w0_zero(self, x_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Exact w0=0 algebraic equivalent of catalytic_2pass (Pass 2 is identically 0)."""
        u_seq, _ = self.core.build_conditioning_seq(x_seq)
        e_q = self.core.block._quant(self.core.e_init).expand(x_seq.shape[0], -1)
        if not self.use_weyl:
            delta = self.core.rollout_forward(e_q, u_seq, reversible_grad=False, apply_translation=self.use_translation)
        else:
            delta = self.rollout_with_weyl_fwd(e_q, u_seq, apply_translation=self.use_translation)
        return {"delta": delta, "logits": self.core.head(delta)}

    def forward_state(
        self, x_seq: torch.Tensor, w0: Optional[torch.Tensor] = None, run_uncompute: bool = False
    ) -> Dict[str, torch.Tensor]:
        if w0 is None and not run_uncompute:
            return self.forward_state_fast_w0_zero(x_seq)
        bsz = x_seq.shape[0]
        if w0 is None:
            w0 = torch.zeros(bsz, self.d_total, dtype=self.dtype, device=x_seq.device)
        if not self.use_weyl:
            return self.core.catalytic_2pass(w0, x_seq, reversible_grad=False, run_uncompute=run_uncompute)
        u_seq, _ = self.core.build_conditioning_seq(x_seq)
        e_q = self.core.block._quant(self.core.e_init).to(dtype=w0.dtype)
        w1_end = self.rollout_with_weyl_fwd(w0 + e_q, u_seq, apply_translation=self.use_translation)
        w_rec1 = w0
        if run_uncompute:
            with torch.no_grad():
                w_rec1 = self.rollout_with_weyl_inv(w1_end.detach(), u_seq.detach(), apply_translation=self.use_translation) - e_q.detach()
        w2_end = self.rollout_with_weyl_fwd(w_rec1, u_seq, apply_translation=False)
        w_rec2 = w_rec1
        if run_uncompute:
            with torch.no_grad():
                w_rec2 = self.rollout_with_weyl_inv(w2_end.detach(), u_seq.detach(), apply_translation=False)
        delta = (w1_end - w2_end).to(dtype=self.dtype)
        return {"delta": delta, "logits": self.core.head(delta), "w_rec1": w_rec1, "w_rec2": w_rec2}

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.forward_state_fast_w0_zero(x_seq)["logits"]

    def readout(self, delta: torch.Tensor) -> torch.Tensor:
        return self.core.head(delta)

    def verify_rev(self, w0: torch.Tensor, x_seq: torch.Tensor) -> Dict[str, Any]:
        with torch.no_grad():
            res = self.forward_state(x_seq, w0=w0, run_uncompute=True)
            s1, e1 = EigenBuddyV4.exact_sha256_match(w0, res["w_rec1"], self.quant_scale)
            s2, e2 = EigenBuddyV4.exact_sha256_match(w0, res["w_rec2"], self.quant_scale)
            # Also verify exact shadow cancellation vs w0=0 delta!
            d0 = self.forward_state_fast_w0_zero(x_seq)["delta"]
            cancel_err = float((res["delta"] - d0).abs().max().item())
        return {
            "max_abs_err": float(max(e1, e2)),
            "sha256_exact_rate": float(min(s1, s2)),
            "dirty_tape_shadow_cancel_err": cancel_err,
            "passed": bool(max(e1, e2) == 0.0 and min(s1, s2) == 1.0),
        }

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class EigenBuddyV4RealSLModel(nn.Module):
    """Actual EigenBuddyV4(unitary_cayley=False) SL(2d) mode + RealQueryAttentionReadout."""

    def __init__(
        self,
        in_dim: int,
        d_half: int,
        hid_dim: int,
        out_dim: int,
        n_vocab: int,
        n_layers: int = 1,
        shear_bound: float = 0.75,
        use_translation: bool = False,
        quant_scale: float = Q16_SCALE,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.core = EigenBuddyV4(
            in_dim=in_dim,
            d_half=d_half,
            c_clean=0,
            hid_dim=hid_dim,
            out_dim=out_dim,
            n_vocab=n_vocab,
            shear_bound=shear_bound,
            quant_scale=quant_scale,
            use_translation=use_translation,
            n_layers=n_layers,
            use_phase_attn=False,
            unitary_cayley=False,
            dtype=dtype,
        )
        self.core.head = RealQueryAttentionReadout(2 * d_half, out_dim, n_queries=4, dtype=dtype)
        self.d_half = int(d_half)
        self.d_total = 2 * self.d_half
        self.quant_scale = float(quant_scale)
        self.use_translation = bool(use_translation)
        self.dtype = dtype

    def forward_state_fast_w0_zero(self, x_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        u_seq, _ = self.core.build_conditioning_seq(x_seq)
        e_q = self.core.block._quant(self.core.e_init).expand(x_seq.shape[0], -1)
        delta = self.core.rollout_forward(e_q, u_seq, reversible_grad=False, apply_translation=self.use_translation)
        return {"delta": delta, "logits": self.core.head(delta)}

    def forward_state(
        self, x_seq: torch.Tensor, w0: Optional[torch.Tensor] = None, run_uncompute: bool = False
    ) -> Dict[str, torch.Tensor]:
        if w0 is None and not run_uncompute:
            return self.forward_state_fast_w0_zero(x_seq)
        bsz = x_seq.shape[0]
        if w0 is None:
            w0 = torch.zeros(bsz, self.d_total, dtype=self.dtype, device=x_seq.device)
        return self.core.catalytic_2pass(w0, x_seq, reversible_grad=False, run_uncompute=run_uncompute)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.forward_state_fast_w0_zero(x_seq)["logits"]

    def readout(self, delta: torch.Tensor) -> torch.Tensor:
        return self.core.head(delta)

    def verify_rev(self, w0: torch.Tensor, x_seq: torch.Tensor) -> Dict[str, Any]:
        with torch.no_grad():
            res = self.forward_state(x_seq, w0=w0, run_uncompute=True)
            s1, e1 = EigenBuddyV4.exact_sha256_match(w0, res["w_rec1"], self.quant_scale)
            s2, e2 = EigenBuddyV4.exact_sha256_match(w0, res["w_rec2"], self.quant_scale)
            d0 = self.forward_state_fast_w0_zero(x_seq)["delta"]
            cancel_err = float((res["delta"] - d0).abs().max().item())
        return {
            "max_abs_err": float(max(e1, e2)),
            "sha256_exact_rate": float(min(s1, s2)),
            "dirty_tape_shadow_cancel_err": cancel_err,
            "passed": bool(max(e1, e2) == 0.0 and min(s1, s2) == 1.0),
        }

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class RealO2dCayleyModel(nn.Module):
    """Parameter-matched real orthogonal SO(2*d_half) Cayley RNN + RealQueryAttentionReadout."""

    def __init__(
        self,
        in_dim: int,
        d_half: int,
        hid_dim: int,
        out_dim: int,
        n_vocab: int,
        use_translation: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_half = int(d_half)
        self.d_total = 2 * self.d_half
        self.use_translation = bool(use_translation)
        self.dtype = dtype
        self.tok_emb = nn.Embedding(n_vocab, in_dim, dtype=dtype)
        self.n_skew = (self.d_total * (self.d_total - 1)) // 2
        idx_u, idx_v = torch.triu_indices(self.d_total, self.d_total, offset=1)
        self.register_buffer("idx_u", idx_u)
        self.register_buffer("idx_v", idx_v)
        self.skew_net = nn.Sequential(
            nn.Linear(in_dim, hid_dim, dtype=dtype),
            nn.GELU(),
            nn.Linear(hid_dim, self.n_skew, dtype=dtype),
        )
        nn.init.normal_(self.skew_net[-1].weight, std=0.15 / math.sqrt(max(1, hid_dim)))
        nn.init.zeros_(self.skew_net[-1].bias)
        if self.use_translation:
            self.trans_net: Optional[nn.Module] = nn.Sequential(
                nn.Linear(in_dim, hid_dim, dtype=dtype),
                nn.GELU(),
                nn.Linear(hid_dim, self.d_total, dtype=dtype),
            )
            nn.init.normal_(self.trans_net[-1].weight, std=0.05)
            nn.init.zeros_(self.trans_net[-1].bias)
        else:
            self.trans_net = None
        self.h0 = nn.Parameter(torch.randn(1, self.d_total, dtype=dtype) * 0.5)
        self.head = RealQueryAttentionReadout(self.d_total, out_dim, n_queries=4, dtype=dtype)

    def forward_state(self, x_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz, t_steps = x_seq.shape
        x_emb = self.tok_emb(x_seq)
        flat = x_emb.reshape(bsz * t_steps, -1)
        raw_s = torch.tanh(self.skew_net(flat)) * 1.5
        a = torch.zeros(bsz * t_steps, self.d_total, self.d_total, dtype=self.dtype, device=x_seq.device)
        a[:, self.idx_u, self.idx_v] = raw_s
        a[:, self.idx_v, self.idx_u] = -raw_s
        eye = torch.eye(self.d_total, dtype=self.dtype, device=x_seq.device).unsqueeze(0)
        r_all = torch.linalg.solve(eye + a, eye - a).view(bsz, t_steps, self.d_total, self.d_total)
        tr = self.trans_net(flat).view(bsz, t_steps, self.d_total) if self.trans_net is not None else None
        h = self.h0.expand(bsz, self.d_total)
        for t in range(t_steps):
            hv = h + tr[:, t] if tr is not None else h
            h = torch.bmm(r_all[:, t], hv.unsqueeze(-1)).squeeze(-1)
        return {"delta": h, "logits": self.head(h)}

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.forward_state(x_seq)["logits"]

    def readout(self, delta: torch.Tensor) -> torch.Tensor:
        return self.head(delta)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class StandardGRUModel(nn.Module):
    """Textbook PyTorch nn.GRU + linear readout clean baseline."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        n_vocab: int,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_half = int(hidden_dim) // 2
        self.d_total = int(hidden_dim)
        self.tok_emb = nn.Embedding(n_vocab, in_dim, dtype=dtype)
        self.gru = nn.GRU(in_dim, hidden_dim, num_layers=1, batch_first=True, dtype=dtype)
        self.head = nn.Linear(hidden_dim, out_dim, dtype=dtype)

    def forward_state(self, x_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        out, _ = self.gru(self.tok_emb(x_seq))
        h = out[:, -1, :]
        return {"delta": h, "logits": self.head(h)}

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.forward_state(x_seq)["logits"]

    def readout(self, delta: torch.Tensor) -> torch.Tensor:
        return self.head(delta)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Strictly parameter-matched model factory (spread <= 3%, gate <= 5%)
# ---------------------------------------------------------------------------

def build_matched_models(task_name: str, n_vocab: int, out_dim: int) -> Dict[str, nn.Module]:
    if task_name == "D8_word_problem":
        # Target ~3,500 params, use_translation=False across all 4 group-action models
        return {
            "ebv4_complex_Ud": EigenBuddyV4ComplexModel(
                in_dim=16, d_half=12, hid_dim=56, out_dim=out_dim, n_vocab=n_vocab,
                n_layers=1, shear_bound=1.8, use_translation=False, quant_scale=Q16_SCALE, use_weyl=False,
            ),
            "ebv4_complex_Ud_weyl": EigenBuddyV4ComplexModel(
                in_dim=16, d_half=12, hid_dim=56, out_dim=out_dim, n_vocab=n_vocab,
                n_layers=1, shear_bound=1.8, use_translation=False, quant_scale=Q16_SCALE, use_weyl=True,
            ),
            "ebv4_real_SL2d": EigenBuddyV4RealSLModel(
                in_dim=16, d_half=6, hid_dim=16, out_dim=out_dim, n_vocab=n_vocab,
                n_layers=1, shear_bound=0.8, use_translation=False, quant_scale=Q16_SCALE,
            ),
            "real_O2d_cayley": RealO2dCayleyModel(
                in_dim=16, d_half=7, hid_dim=22, out_dim=out_dim, n_vocab=n_vocab,
                use_translation=False,
            ),
            "nn_gru": StandardGRUModel(
                in_dim=16, hidden_dim=24, out_dim=out_dim, n_vocab=n_vocab,
            ),
        }
    # KV_associative_recall: target ~5,480 params, use_translation=True across all 4 group-action models
    return {
        "ebv4_complex_Ud": EigenBuddyV4ComplexModel(
            in_dim=16, d_half=12, hid_dim=52, out_dim=out_dim, n_vocab=n_vocab,
            n_layers=1, shear_bound=1.8, use_translation=True, quant_scale=Q16_SCALE, use_weyl=False,
        ),
        "ebv4_complex_Ud_weyl": EigenBuddyV4ComplexModel(
            in_dim=16, d_half=12, hid_dim=52, out_dim=out_dim, n_vocab=n_vocab,
            n_layers=1, shear_bound=1.8, use_translation=True, quant_scale=Q16_SCALE, use_weyl=True,
        ),
        "ebv4_real_SL2d": EigenBuddyV4RealSLModel(
            in_dim=16, d_half=6, hid_dim=23, out_dim=out_dim, n_vocab=n_vocab,
            n_layers=1, shear_bound=0.8, use_translation=True, quant_scale=Q16_SCALE,
        ),
        "real_O2d_cayley": RealO2dCayleyModel(
            in_dim=16, d_half=7, hid_dim=31, out_dim=out_dim, n_vocab=n_vocab,
            use_translation=True,
        ),
        "nn_gru": StandardGRUModel(
            in_dim=16, hidden_dim=32, out_dim=out_dim, n_vocab=n_vocab,
        ),
    }


def check_param_matching(models: Dict[str, nn.Module], max_rel_spread: float = 0.05) -> Dict[str, Any]:
    counts = {name: sum(p.numel() for p in m.parameters()) for name, m in models.items()}
    vals = list(counts.values())
    lo, hi = min(vals), max(vals)
    spread = float(hi - lo) / float(lo)
    return {
        "counts": counts,
        "min": lo,
        "max": hi,
        "relative_spread_max_vs_min": round(spread, 6),
        "within_5pct": bool(spread <= max_rel_spread),
    }


# ---------------------------------------------------------------------------
# Eval, ablations, and full-rank Hermitian Gram audits
# ---------------------------------------------------------------------------

def eval_predictions(model: nn.Module, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    model.eval()
    preds: List[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, x.shape[0], batch_size):
            preds.append(model(x[i : i + batch_size]).argmax(dim=-1))
    return torch.cat(preds, dim=0)


def eval_accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return float((eval_predictions(model, x) == y).float().mean().item())


def eval_kv_position_breakdown(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, qpos: torch.Tensor, m_pairs: int
) -> Dict[str, float]:
    preds = eval_predictions(model, x)
    correct = (preds == y).float()
    is_last = qpos == (m_pairs - 1)
    is_non_last = ~is_last
    half = m_pairs // 2
    is_early = qpos < half
    is_late = (qpos >= half) & is_non_last
    return {
        "overall": round(float(correct.mean().item()), 5),
        "non_last_pos": round(float(correct[is_non_last].mean().item()), 5),
        "last_pos": round(float(correct[is_last].mean().item()), 5),
        "early_half_pos": round(float(correct[is_early].mean().item()), 5),
        "late_non_last_pos": round(float(correct[is_late].mean().item()), 5),
    }


def run_state_ablations(
    model: nn.Module,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    seed: int,
) -> Dict[str, float]:
    model.eval()
    is_complex = isinstance(model, EigenBuddyV4ComplexModel)
    dh = model.d_half  # type: ignore[attr-defined]
    with torch.no_grad():
        delta = model.forward_state(x_eval)["delta"].clone()  # type: ignore[attr-defined]

    def acc_of(d_mod: torch.Tensor) -> float:
        with torch.no_grad():
            return float((model.readout(d_mod).argmax(dim=-1) == y_eval).float().mean().item())  # type: ignore[attr-defined]

    base_acc = acc_of(delta)
    out: Dict[str, float] = {"unablated": base_acc}

    g = torch.Generator(device=delta.device)
    g.manual_seed(91000 + seed * 17)
    noise_accs = []
    d_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    for _ in range(10):
        n = torch.randn(delta.shape, generator=g, dtype=delta.dtype, device=delta.device)
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        noise_accs.append(acc_of(delta + 0.05 * d_norm * n))
    out["noise_5pct_norm"] = float(np.mean(noise_accs))

    a, b = delta[:, :dh], delta[:, dh:]
    amp = torch.sqrt(a * a + b * b)
    scram_accs = []
    for _ in range(10):
        phi = torch.rand(amp.shape, generator=g, dtype=delta.dtype, device=delta.device) * (2.0 * math.pi)
        scram_accs.append(acc_of(torch.cat([amp * torch.cos(phi), amp * torch.sin(phi)], dim=-1)))
    key_scram = "phase_scramble_rand" if is_complex else "half_polar_scramble_ctrl"
    out[key_scram] = float(np.mean(scram_accs))

    if is_complex:
        out["real_only_Re"] = acc_of(torch.cat([a, torch.zeros_like(b)], dim=-1))
        out["imag_only_Im"] = acc_of(torch.cat([torch.zeros_like(a), b], dim=-1))
        out["conjugate"] = acc_of(torch.cat([a, -b], dim=-1))
        out["swap_re_im"] = acc_of(torch.cat([b, a], dim=-1))
        head = model.core.head
        old_gain = float(head.si_gain.item())
        with torch.no_grad():
            head.si_gain.zero_()
            out["si_zeroed"] = acc_of(delta)
            head.si_gain.fill_(old_gain)
    else:
        out["drop_second_half"] = acc_of(torch.cat([a, torch.zeros_like(b)], dim=-1))
        out["drop_first_half"] = acc_of(torch.cat([torch.zeros_like(a), b], dim=-1))
        out["half_flip_sign"] = acc_of(torch.cat([a, -b], dim=-1))
        out["swap_halves"] = acc_of(torch.cat([b, a], dim=-1))

    drops = {f"drop_{k}": round(base_acc - v, 5) for k, v in out.items() if k != "unablated"}
    rounded = {k: round(v, 5) for k, v in out.items()}
    rounded.update(drops)
    return rounded


def _participation_ratio(ev: np.ndarray) -> float:
    pos = ev[ev > 1e-12]
    if pos.size == 0:
        return 0.0
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos * pos))
    return float((s1 * s1) / max(s2, 1e-30))


def _von_neumann_entropy_nats(ev: np.ndarray) -> float:
    pos = ev[ev > 1e-12]
    if pos.size == 0:
        return 0.0
    p = pos / np.sum(pos)
    return float(-np.sum(p * np.log(p)))


def _gram_metrics_from_complex(Z: np.ndarray) -> Dict[str, float]:
    Zc = Z - Z.mean(axis=0, keepdims=True)
    H = Zc @ Zc.conj().T
    H = 0.5 * (H + H.conj().T)
    H_im = H.imag
    norm_H = float(np.linalg.norm(H, ord="fro"))
    norm_Im = float(np.linalg.norm(H_im, ord="fro"))
    im_frac = norm_Im / max(norm_H, 1e-30)

    ev_H = np.linalg.eigvalsh(H)
    df_H = _participation_ratio(ev_H)
    ns_H = _von_neumann_entropy_nats(ev_H)

    # Skew-symmetric real Im(H): i * Im(H) is Hermitian with eigenvalues +-s_k
    ev_iIm = np.linalg.eigvalsh(1.0j * H_im)
    df_Im_abs = _participation_ratio(np.abs(ev_iIm))
    df_Im_sq = _participation_ratio(ev_iIm * ev_iIm)

    # Non-halving realification ratio PR([Re(Zc), Im(Zc)]) / PR(Re(Zc))
    Xr = Zc.real
    Xaug = np.concatenate([Zc.real, Zc.imag], axis=1)
    ev_real = np.linalg.eigvalsh(0.5 * ((Xr @ Xr.T) + (Xr @ Xr.T).T))
    ev_aug = np.linalg.eigvalsh(0.5 * ((Xaug @ Xaug.T) + (Xaug @ Xaug.T).T))
    df_real = _participation_ratio(ev_real)
    df_aug = _participation_ratio(ev_aug)

    zt = torch.from_numpy(Z.astype(np.complex64))
    co_val = float(circular_order(zt, dim=-1).mean().item())

    return {
        "im_gram_frac": im_frac,
        "DF_EMB_01_H": df_H,
        "DF_EMB_01_ImH_abs": df_Im_abs,
        "DF_EMB_01_ImH_sq": df_Im_sq,
        "NABLA_S_EMB_01_H_nats": ns_H,
        "circular_order_Z": co_val,
        "DF_real": df_real,
        "DF_realified_ReIm": df_aug,
        "realification_ratio_ReIm_over_Re": df_aug / max(df_real, 1e-30),
        "complex_gram_ratio_H_over_Re": df_H / max(df_real, 1e-30),
    }


def audit_hermitian_coherence(
    model: nn.Module,
    x_eval: torch.Tensor,
    seed: int,
    n_controls: int = 50,
    n_samples: int = 256,
) -> Dict[str, Any]:
    model.eval()
    xs = x_eval[:n_samples]
    dh = model.d_half  # type: ignore[attr-defined]
    with torch.no_grad():
        delta = model.forward_state(xs)["delta"].detach().cpu().numpy().astype(np.float64)  # type: ignore[attr-defined]

    Z = delta[:, :dh] + 1.0j * delta[:, dh:]
    real_m = _gram_metrics_from_complex(Z)

    dc = delta - delta.mean(axis=0, keepdims=True)
    H_ro = dc @ dc.T
    ev_ro = np.linalg.eigvalsh(0.5 * (H_ro + H_ro.T))
    real_native_gram = {
        "im_gram_frac": 0.0,
        "DF_EMB_01_H_real_full": round(_participation_ratio(ev_ro), 5),
        "NABLA_S_EMB_01_H_real_full": round(_von_neumann_entropy_nats(ev_ro), 5),
    }

    rng = np.random.default_rng(70000 + seed * 101)
    amp = np.abs(Z)
    ctrl_keys = list(real_m.keys())
    ctrl_vals: Dict[str, List[float]] = {k: [] for k in ctrl_keys}
    for _ in range(n_controls):
        phi = rng.uniform(0.0, 2.0 * math.pi, size=Z.shape)
        cm = _gram_metrics_from_complex(amp * np.exp(1.0j * phi))
        for k in ctrl_keys:
            ctrl_vals[k].append(cm[k])

    summary: Dict[str, Any] = {
        "n_samples_full_rank": int(Z.shape[0]),
        "d_half": int(Z.shape[1]),
        "n_random_phase_controls": n_controls,
        "real_native_gram": real_native_gram,
        "metrics": {},
    }
    for k in ctrl_keys:
        obs = real_m[k]
        arr = np.array(ctrl_vals[k], dtype=np.float64)
        c_mean = float(arr.mean())
        c_std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        p_lower = float((np.sum(arr <= obs) + 1.0) / (n_controls + 1.0))
        p_higher = float((np.sum(arr >= obs) + 1.0) / (n_controls + 1.0))
        summary["metrics"][k] = {
            "observed": round(obs, 5),
            "ctrl_mean": round(c_mean, 5),
            "ctrl_std": round(c_std, 5),
            "ratio_obs_over_ctrl": round(obs / max(c_mean, 1e-30), 5),
            "p_emp_obs_le_ctrl": round(p_lower, 5),
            "p_emp_obs_ge_ctrl": round(p_higher, 5),
        }
    return summary


# ---------------------------------------------------------------------------
# Single-seed worker (runs cleanly under multiprocessing spawn)
# ---------------------------------------------------------------------------

def _run_seed_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    task_name: str = payload["task_name"]
    seed: int = payload["seed"]
    epochs: int = payload["epochs"]
    batch_size: int = payload["batch_size"]
    lr: float = payload["lr"]
    weight_decay: float = payload["weight_decay"]
    grad_clip: float = payload["grad_clip"]
    n_controls: int = payload["n_controls"]
    data: Dict[str, Any] = payload["data"]

    seed_all(seed)
    models = build_matched_models(task_name, data["n_vocab"], data["out_dim"])
    x_tr = data["x_train"]
    y_tr = data["y_train"]
    n_tr = x_tr.shape[0]

    per_model: Dict[str, Any] = {}
    for mn, model in models.items():
        seed_all(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        t0 = time.perf_counter()
        loss_curve: List[float] = []
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_tr)
            ep_loss = 0.0
            n_b = 0
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad(set_to_none=True)
                logits = model(x_tr[idx])
                loss = F.cross_entropy(logits, y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                ep_loss += float(loss.item())
                n_b += 1
            sched.step()
            if ep in (0, epochs // 2, epochs - 1):
                loss_curve.append(round(ep_loss / max(1, n_b), 5))
        elapsed = time.perf_counter() - t0
        tr_acc = eval_accuracy(model, x_tr, y_tr)
        te_acc = eval_accuracy(model, data["x_test"], data["y_test"])
        ood_acc = eval_accuracy(model, data["x_ood"], data["y_ood"])

        kv_id = None
        kv_ood = None
        if task_name == "KV_associative_recall":
            kv_id = eval_kv_position_breakdown(model, data["x_test"], data["y_test"], data["qpos_test"], data["m_id"])
            kv_ood = eval_kv_position_breakdown(model, data["x_ood"], data["y_ood"], data["qpos_ood"], data["m_ood"])

        rev_info = None
        if hasattr(model, "verify_rev"):
            rg = torch.Generator()
            rg.manual_seed(55500 + seed)
            w0_dirty = torch.round(
                torch.randn(16, model.d_total, generator=rg, dtype=torch.float32) * 1.5 * Q16_SCALE
            ) / Q16_SCALE
            rev_info = model.verify_rev(w0_dirty, data["x_test"][:16])  # type: ignore[attr-defined]

        abl = run_state_ablations(model, data["x_test"], data["y_test"], seed=seed)
        aud = audit_hermitian_coherence(
            model, data["x_test"], seed=seed, n_controls=n_controls, n_samples=min(256, data["x_test"].shape[0])
        )
        per_model[mn] = {
            "train_acc": tr_acc,
            "test_acc": te_acc,
            "ood_acc": ood_acc,
            "kv_id_breakdown": kv_id,
            "kv_ood_breakdown": kv_ood,
            "loss_start_mid_end": loss_curve,
            "elapsed_sec": round(elapsed, 3),
            "q16_rev": rev_info,
            "ablations": abl,
            "hermitian_audit": aud,
        }
        print(
            f"  [{task_name} seed={seed}] {mn:22s} | tr={tr_acc:.3f} te={te_acc:.3f} ood={ood_acc:.3f} "
            f"| scram_drop={abl.get('drop_phase_scramble_rand', abl.get('drop_half_polar_scramble_ctrl', 0.0)):+.3f} "
            f"| im={aud['metrics']['im_gram_frac']['observed']:.3f} | {elapsed:.1f}s",
            flush=True,
        )
    return {"seed": seed, "models": per_model}


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _mean_std(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 5),
        "per_seed": [round(float(v), 5) for v in arr],
    }


def _aggregate_dicts(items: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, Any]]:
    keys = list(items[0].keys())
    return {k: _mean_std([it[k] for it in items]) for k in keys}


def _aggregate_audits(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    m_keys = list(items[0]["metrics"].keys())
    out_m: Dict[str, Any] = {}
    for k in m_keys:
        out_m[k] = {
            "observed": _mean_std([it["metrics"][k]["observed"] for it in items]),
            "ctrl_mean": _mean_std([it["metrics"][k]["ctrl_mean"] for it in items]),
            "ratio_obs_over_ctrl": _mean_std([it["metrics"][k]["ratio_obs_over_ctrl"] for it in items]),
            "p_emp_obs_le_ctrl_per_seed": [it["metrics"][k]["p_emp_obs_le_ctrl"] for it in items],
            "p_emp_obs_ge_ctrl_per_seed": [it["metrics"][k]["p_emp_obs_ge_ctrl"] for it in items],
            "seeds_p_le_0_02": int(sum(1 for it in items if it["metrics"][k]["p_emp_obs_le_ctrl"] < 0.02)),
            "seeds_p_ge_0_02": int(sum(1 for it in items if it["metrics"][k]["p_emp_obs_ge_ctrl"] < 0.02)),
        }
    return {
        "n_samples_full_rank": items[0]["n_samples_full_rank"],
        "d_half": items[0]["d_half"],
        "n_random_phase_controls": items[0]["n_random_phase_controls"],
        "real_native_gram_DF": _mean_std([it["real_native_gram"]["DF_EMB_01_H_real_full"] for it in items]),
        "real_native_gram_NABLA_S": _mean_std([it["real_native_gram"]["NABLA_S_EMB_01_H_real_full"] for it in items]),
        "metrics": out_m,
    }


def _pairwise(a_vals: Sequence[float], b_vals: Sequence[float]) -> Dict[str, Any]:
    return {
        "diff_mean": round(float(np.mean(a_vals) - np.mean(b_vals)), 5),
        "wins": int(sum(1 for a, b in zip(a_vals, b_vals) if a > b)),
        "ties": int(sum(1 for a, b in zip(a_vals, b_vals) if a == b)),
        "losses": int(sum(1 for a, b in zip(a_vals, b_vals) if a < b)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs-d8", type=int, default=100)
    parser.add_argument("--epochs-kv", type=int, default=80)
    parser.add_argument("--n-train-d8", type=int, default=1536)
    parser.add_argument("--n-train-kv", type=int, default=2048)
    parser.add_argument("--n-test", type=int, default=512)
    parser.add_argument("--n-ood", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--n-controls", type=int, default=50)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=str, default=str(HERE / "results" / "eigenbuddy_complex_benchmark.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    t_global = time.perf_counter()

    # Exact Weyl-Heisenberg commutator checks (Z_12 used in benchmark, plus Z_16)
    weyl_z12 = verify_weyl_commutator_identity(q=12)
    weyl_z16 = verify_weyl_commutator_identity(q=16)
    print(f"[Weyl Z_12] phase_err={weyl_z12['max_commutator_phase_err']:.2e} q16_err={weyl_z12['max_q16_paeth_restore_err']:.2e} pass={weyl_z12['passed']}", flush=True)
    print(f"[Weyl Z_16] phase_err={weyl_z16['max_commutator_phase_err']:.2e} q16_err={weyl_z16['max_q16_paeth_restore_err']:.2e} pass={weyl_z16['passed']}", flush=True)
    assert weyl_z12["passed"] and weyl_z16["passed"]

    tasks = {
        "D8_word_problem": build_d8_task(
            seed=202601, n_train=args.n_train_d8, n_test=args.n_test, n_ood=args.n_ood, len_id=16, len_ood=24
        ),
        "KV_associative_recall": build_kv_task(
            seed=202602, n_train=args.n_train_kv, n_test=args.n_test, n_ood=args.n_ood, n_keys=16, n_vals=8, m_id=8, m_ood=12
        ),
    }

    # Verify exact single-pass == catalytic_2pass equivalence at w0=0 for all 3 catalytic models
    equiv_checks: Dict[str, float] = {}
    x_chk = torch.randint(0, 4, (8, 16))
    for mn, mod in build_matched_models("D8_word_problem", 4, 16).items():
        if hasattr(mod, "verify_rev"):
            with torch.no_grad():
                w0_z = torch.zeros(8, mod.d_total, dtype=torch.float32)  # type: ignore[attr-defined]
                d1 = mod.forward_state_fast_w0_zero(x_chk)["delta"]  # type: ignore[attr-defined]
                d2 = mod.forward_state(x_chk, w0=w0_z, run_uncompute=False)["delta"]  # type: ignore[attr-defined]
                diff = float((d1 - d2).abs().max().item())
                equiv_checks[mn] = diff
                assert diff == 0.0, f"w0=0 equivalence failed for {mn}: {diff}"
    print(f"[w0=0 1-pass vs 2-pass equiv] {equiv_checks}", flush=True)

    seed_list = [101 + 100 * i for i in range(args.seeds)]
    report: Dict[str, Any] = {
        "suite": "wave8_eigenbuddy_complex_and_weyl_benchmark",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "config": {
            "seeds": args.seeds,
            "seed_list": seed_list,
            "epochs_d8": args.epochs_d8,
            "epochs_kv": args.epochs_kv,
            "n_train_d8": args.n_train_d8,
            "n_train_kv": args.n_train_kv,
            "n_test": args.n_test,
            "n_ood": args.n_ood,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "quant_scale": Q16_SCALE,
            "n_random_phase_controls": args.n_controls,
            "workers": args.workers,
            "pilot_s4_note": (
                "Pre-run 1-seed diagnostic also tested S_4 (order 24, L=16, 1536 train, 50 epochs): "
                "all tested models stayed near chance (1/24=0.042): U(12) tr=0.163 te=0.027, "
                "2L U(8) tr=0.149 te=0.064, SL(16) tr=0.323 te=0.055, GRU(36) tr=0.330 te=0.033. "
                "Also tested D_8 U(8) use_translation=True (tr=0.180 te=0.059) vs False (tr=1.000 te=1.000)."
            ),
        },
        "weyl_commutator_checks": {"Z_12": weyl_z12, "Z_16": weyl_z16},
        "w0_zero_1pass_vs_2pass_max_diff": equiv_checks,
        "benchmarks": {},
    }

    ctx = mp.get_context("spawn")
    for task_name, data in tasks.items():
        epochs = args.epochs_d8 if task_name == "D8_word_problem" else args.epochs_kv
        sample_models = build_matched_models(task_name, data["n_vocab"], data["out_dim"])
        pm = check_param_matching(sample_models, max_rel_spread=0.05)
        print(
            f"\n=== {task_name} (vocab={data['n_vocab']}, out={data['out_dim']}, use_tr={data['use_translation']}, "
            f"L_id={data['len_id']}, L_ood={data['len_ood']}, epochs={epochs}) ===",
            flush=True,
        )
        print(f"  Params: {pm['counts']} | spread={pm['relative_spread_max_vs_min']*100:.2f}% | within_5pct={pm['within_5pct']}", flush=True)
        assert pm["within_5pct"], f"Param spread > 5%: {pm}"

        payloads = [
            {
                "task_name": task_name,
                "seed": s,
                "epochs": epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "grad_clip": args.grad_clip,
                "n_controls": args.n_controls,
                "data": data,
            }
            for s in seed_list
        ]

        n_w = min(max(1, args.workers), len(payloads))
        if n_w > 1:
            with ctx.Pool(processes=n_w) as pool:
                seed_results = pool.map(_run_seed_worker, payloads)
        else:
            seed_results = [_run_seed_worker(p) for p in payloads]
        seed_results.sort(key=lambda r: r["seed"])

        model_names = list(sample_models.keys())
        meta = {k: v for k, v in data.items() if not isinstance(v, torch.Tensor)}
        task_summary: Dict[str, Any] = {
            "meta": meta,
            "param_matching": pm,
            "models": {},
            "pairwise_vs_complex_Ud": {},
            "pairwise_vs_complex_Ud_weyl": {},
        }

        for mn in model_names:
            runs = [sr["models"][mn] for sr in seed_results]
            m_entry: Dict[str, Any] = {
                "params": pm["counts"][mn],
                "train_acc": _mean_std([r["train_acc"] for r in runs]),
                "test_acc": _mean_std([r["test_acc"] for r in runs]),
                "ood_acc": _mean_std([r["ood_acc"] for r in runs]),
                "elapsed_sec": _mean_std([r["elapsed_sec"] for r in runs]),
                "loss_start_mid_end_per_seed": [r["loss_start_mid_end"] for r in runs],
                "ablations": _aggregate_dicts([r["ablations"] for r in runs]),
                "hermitian_audit": _aggregate_audits([r["hermitian_audit"] for r in runs]),
            }
            if task_name == "KV_associative_recall":
                m_entry["kv_id_breakdown"] = _aggregate_dicts([r["kv_id_breakdown"] for r in runs])
                m_entry["kv_ood_breakdown"] = _aggregate_dicts([r["kv_ood_breakdown"] for r in runs])
            if runs[0]["q16_rev"] is not None:
                m_entry["q16_reversibility_all_seeds"] = {
                    "max_abs_err_worst": float(max(r["q16_rev"]["max_abs_err"] for r in runs)),
                    "sha256_exact_rate_min": float(min(r["q16_rev"]["sha256_exact_rate"] for r in runs)),
                    "dirty_tape_shadow_cancel_err_worst": float(max(r["q16_rev"]["dirty_tape_shadow_cancel_err"] for r in runs)),
                    "seeds_passed": int(sum(1 for r in runs if r["q16_rev"]["passed"])),
                }
            task_summary["models"][mn] = m_entry

        ud_te = [sr["models"]["ebv4_complex_Ud"]["test_acc"] for sr in seed_results]
        ud_ood = [sr["models"]["ebv4_complex_Ud"]["ood_acc"] for sr in seed_results]
        w_te = [sr["models"]["ebv4_complex_Ud_weyl"]["test_acc"] for sr in seed_results]
        w_ood = [sr["models"]["ebv4_complex_Ud_weyl"]["ood_acc"] for sr in seed_results]
        for mn in model_names:
            o_te = [sr["models"][mn]["test_acc"] for sr in seed_results]
            o_ood = [sr["models"][mn]["ood_acc"] for sr in seed_results]
            if mn != "ebv4_complex_Ud":
                task_summary["pairwise_vs_complex_Ud"][mn] = {
                    "test": _pairwise(ud_te, o_te),
                    "ood": _pairwise(ud_ood, o_ood),
                }
            if mn != "ebv4_complex_Ud_weyl":
                task_summary["pairwise_vs_complex_Ud_weyl"][mn] = {
                    "test": _pairwise(w_te, o_te),
                    "ood": _pairwise(w_ood, o_ood),
                }
        report["benchmarks"][task_name] = task_summary

    report["total_elapsed_sec"] = round(time.perf_counter() - t_global, 3)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(f"\nDONE in {report['total_elapsed_sec']:.2f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
