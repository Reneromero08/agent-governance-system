#!/usr/bin/env python
"""Q51 (P-014) fresh standalone verifier script.

Native complex unitary phase-attention model (C^d, d=32) vs strictly
parameter-matched real orthogonal twin (R^{2d}, 2d=64) on two purely
discrete real-token tasks:
  Task A: Non-abelian dihedral group D_8 (order 16) state tracking, L=16.
  Task B: Discrete associative key-value recall (32 keys, 16 values, M=8,
          plus M=12 length-generalization diagnostic).

Also evaluates C2 (amplitude-preserving phase scramble, real-only projection,
conjugation diagnostic, 5%-norm additive Gaussian noise control, matched
real-twin sign-flip / half-zero / 5%-norm noise controls) and C3 (full-rank
256 x 32 float64 H = Z Z^H, ||Im(H)||_F / ||H||_F, DF-EMB-01(H),
DF-EMB-01(Im(H)), SIGMA-EMB-01(H), NABLA_S-EMB-01(H) vs 50 amplitude-matched
per-entry random-phase controls, circular_order(Z), realification PR ratio,
and centered-Gram diagnostic).

Optionally runs a clearly labeled secondary diagnostic with an unmatched
full-width real attention twin (attn_dim_r = 64, ~1.8x complex params).

Strict 7-bit ASCII. Zero imports from external lab modules or prior versions.
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEEDS = [42, 137, 2026, 31415, 27182]
D_COMPLEX = 32
D_REAL = 64
N_HEADS = 4
N_LAYERS = 2
REAL_ATTN_INNER_MATCHED = 28  # 4 heads x 7; matches total real params within <1%

TASK_A_VOCAB = 16
TASK_A_OUT = 16
TASK_A_LEN = 16
TASK_A_GENS = [0, 1, 7, 2, 8, 9]  # {e, r, r^-1, r^2, s, s r}

TASK_B_N_KEYS = 32
TASK_B_N_VALS = 16
TASK_B_VOCAB = TASK_B_N_KEYS + TASK_B_N_VALS  # 48
TASK_B_OUT = TASK_B_N_VALS  # 16
TASK_B_M_TRAIN = 8
TASK_B_M_GEN = 12

N_TRAIN = 4000
N_TEST = 1000
N_LEN_GEN = 1000
DATA_SEED_A = 9001
DATA_SEED_B = 9002

BATCH_SIZE = 64
LR = 3e-3
MIN_LR = 1e-4
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
DEFAULT_EPOCHS = 80
N_ABLATION_DRAWS = 5
N_C3_SAMPLES = 256
N_C3_NULL_DRAWS = 50
NOISE_REL_NORM = 0.05


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Group D_8 (order 16) utilities
# Elements 0..7: rotations r^k (b=0, k=0..7)
# Elements 8..15: reflections s r^k (b=1, k=0..7)
# Relation: r^8 = e, s^2 = e, s r s = r^-1  ==>  r^{k1} s = s r^{-k1}
# ---------------------------------------------------------------------------
def d8_mul(g1, g2):
    b1, k1 = g1 >> 3, g1 & 7
    b2, k2 = g2 >> 3, g2 & 7
    if b2 == 0:
        b = b1
        k = (k1 + k2) & 7
    else:
        b = b1 ^ 1
        k = (-k1 + k2) & 7
    return (b << 3) | k


def verify_d8_group():
    # Identity, inverse, non-commutativity, associativity over all 16^3 triples
    for a in range(16):
        assert d8_mul(0, a) == a and d8_mul(a, 0) == a
        invs = [b for b in range(16) if d8_mul(a, b) == 0 and d8_mul(b, a) == 0]
        assert len(invs) == 1
    assert d8_mul(1, 8) != d8_mul(8, 1)  # r * s != s * r
    assert d8_mul(8, 1) == 9 and d8_mul(1, 8) == 15
    for a in range(16):
        for b in range(16):
            ab = d8_mul(a, b)
            for c in range(16):
                assert d8_mul(ab, c) == d8_mul(a, d8_mul(b, c))
    return True


def make_task_a_data(n_train=N_TRAIN, n_test=N_TEST, seq_len=TASK_A_LEN, seed=DATA_SEED_A):
    rng = np.random.default_rng(seed)
    total = n_train + n_test
    seen = set()
    seqs = []
    targets = []
    while len(seqs) < total:
        g0 = int(rng.integers(0, 16))
        gens = rng.choice(TASK_A_GENS, size=seq_len - 1, replace=True).tolist()
        seq = tuple([g0] + [int(x) for x in gens])
        if seq in seen:
            continue
        seen.add(seq)
        t = [0] * seq_len
        cur = seq[0]
        t[0] = cur
        for i in range(1, seq_len):
            cur = d8_mul(cur, seq[i])
            t[i] = cur
        seqs.append(seq)
        targets.append(tuple(t))
    perm = rng.permutation(total)
    seqs_arr = np.array(seqs, dtype=np.int64)[perm]
    targs_arr = np.array(targets, dtype=np.int64)[perm]
    x_tr, y_tr = seqs_arr[:n_train], targs_arr[:n_train]
    x_te, y_te = seqs_arr[n_train:], targs_arr[n_train:]
    set_tr = {tuple(row.tolist()) for row in x_tr}
    set_te = {tuple(row.tolist()) for row in x_te}
    overlap = len(set_tr & set_te)
    assert overlap == 0, f"Task A overlap detected: {overlap}"
    # Class distribution check on final step
    counts = np.bincount(y_te[:, -1], minlength=16).tolist()
    return x_tr, y_tr, x_te, y_te, {"overlap": overlap, "test_final_class_counts": counts}


def make_task_b_split(n_samples, m_pairs, rng, seen=None):
    if seen is None:
        seen = set()
    seqs = []
    targets = []
    while len(seqs) < n_samples:
        keys = rng.choice(TASK_B_N_KEYS, size=m_pairs, replace=False)
        vals = rng.integers(0, TASK_B_N_VALS, size=m_pairs)
        q_idx = int(rng.integers(0, m_pairs))
        seq = []
        for j in range(m_pairs):
            seq.append(int(keys[j]))
            seq.append(int(TASK_B_N_KEYS + vals[j]))
        seq.append(int(keys[q_idx]))
        seq_t = tuple(seq)
        if seq_t in seen:
            continue
        seen.add(seq_t)
        seqs.append(seq_t)
        targets.append(int(vals[q_idx]))
    return np.array(seqs, dtype=np.int64), np.array(targets, dtype=np.int64), seen


def make_task_b_data(n_train=N_TRAIN, n_test=N_TEST, n_gen=N_LEN_GEN,
                     m_train=TASK_B_M_TRAIN, m_gen=TASK_B_M_GEN, seed=DATA_SEED_B):
    rng = np.random.default_rng(seed)
    x_all, y_all, seen = make_task_b_split(n_train + n_test, m_train, rng, seen=set())
    perm = rng.permutation(n_train + n_test)
    x_all = x_all[perm]
    y_all = y_all[perm]
    x_tr, y_tr = x_all[:n_train], y_all[:n_train]
    x_te, y_te = x_all[n_train:], y_all[n_train:]
    set_tr = {tuple(row.tolist()) for row in x_tr}
    set_te = {tuple(row.tolist()) for row in x_te}
    overlap = len(set_tr & set_te)
    assert overlap == 0, f"Task B overlap detected: {overlap}"
    x_gen, y_gen, _ = make_task_b_split(n_gen, m_gen, rng, seen=set())
    counts = np.bincount(y_te, minlength=TASK_B_N_VALS).tolist()
    return x_tr, y_tr, x_te, y_te, x_gen, y_gen, {
        "overlap": overlap,
        "test_class_counts": counts,
    }


# ---------------------------------------------------------------------------
# Shared sinusoidal positional encoding (isomorphic in C^d and R^{2d})
# ---------------------------------------------------------------------------
def sinusoidal_pe_pair(seq_len, d, device, dtype=torch.float32):
    pos = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)  # (L, 1)
    idx = torch.arange(d, device=device, dtype=dtype).unsqueeze(0)  # (1, d)
    freqs = torch.exp(-math.log(10000.0) * (idx / float(d)))
    angles = pos * freqs
    scale = 1.0 / math.sqrt(float(d))
    return torch.sin(angles) * scale, torch.cos(angles) * scale


# ---------------------------------------------------------------------------
# Native Complex Architecture (C^d, d=32)
# ---------------------------------------------------------------------------
class CayleyUnitary(nn.Module):
    """Exact U = (I - i A)(I + i A)^{-1} with Hermitian A using d^2 real params."""

    def __init__(self, d):
        super().__init__()
        self.d = d
        iu, ju = torch.triu_indices(d, d, offset=1)
        self.register_buffer("iu", iu)
        self.register_buffer("ju", ju)
        self.diag_a = nn.Parameter(torch.randn(d) * 0.05)
        self.triu_re = nn.Parameter(torch.randn(iu.numel()) * 0.05)
        self.triu_im = nn.Parameter(torch.randn(iu.numel()) * 0.05)

    def matrix(self, dtype=torch.complex64):
        real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        dev = self.diag_a.device
        da = self.diag_a.to(real_dtype)
        tr = self.triu_re.to(real_dtype)
        ti = self.triu_im.to(real_dtype)
        idx = torch.arange(self.d, device=dev)
        a_re = torch.zeros(self.d, self.d, device=dev, dtype=real_dtype)
        a_im = torch.zeros(self.d, self.d, device=dev, dtype=real_dtype)
        a_re[idx, idx] = da
        a_re[self.iu, self.ju] = tr
        a_re[self.ju, self.iu] = tr
        a_im[self.iu, self.ju] = ti
        a_im[self.ju, self.iu] = -ti
        m_full = torch.complex(a_re, a_im)
        a = 0.5 * (m_full + m_full.conj().T)
        eye = torch.eye(self.d, device=dev, dtype=dtype)
        # (I + iA) and (I - iA) commute, so solve(I+iA, I-iA) == (I-iA)(I+iA)^-1
        return torch.linalg.solve(eye + 1j * a, eye - 1j * a)

    def forward(self, z_re, z_im):
        u = self.matrix(dtype=torch.complex64)
        u_re = u.real
        u_im = u.imag
        # Row-vector multiplication z @ U^T
        out_re = z_re @ u_re.T - z_im @ u_im.T
        out_im = z_re @ u_im.T + z_im @ u_re.T
        return out_re, out_im

    def unitarity_error(self, use_float64=False):
        with torch.no_grad():
            dt = torch.complex128 if use_float64 else torch.complex64
            u = self.matrix(dtype=dt)
            eye = torch.eye(self.d, device=u.device, dtype=dt)
            err = torch.linalg.norm(u.conj().T @ u - eye, ord="fro").item()
        return float(err)


class PhaseAccumulator(nn.Module):
    """Per-channel complex phase rotation z -> z * exp(i * theta)."""

    def __init__(self, d):
        super().__init__()
        self.theta = nn.Parameter(torch.randn(d) * 0.5)

    def forward(self, z_re, z_im):
        c = torch.cos(self.theta)
        s = torch.sin(self.theta)
        return z_re * c - z_im * s, z_re * s + z_im * c


class ComplexLinear(nn.Module):
    def __init__(self, in_d, out_d):
        super().__init__()
        std = math.sqrt(1.0 / float(in_d + out_d))
        self.w_re = nn.Parameter(torch.randn(out_d, in_d) * std)
        self.w_im = nn.Parameter(torch.randn(out_d, in_d) * std)
        self.b_re = nn.Parameter(torch.zeros(out_d))
        self.b_im = nn.Parameter(torch.zeros(out_d))

    def forward(self, x_re, x_im):
        o_re = F.linear(x_re, self.w_re) - F.linear(x_im, self.w_im) + self.b_re
        o_im = F.linear(x_re, self.w_im) + F.linear(x_im, self.w_re) + self.b_im
        return o_re, o_im


class ComplexRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, z_re, z_im):
        mag2 = z_re * z_re + z_im * z_im
        rms = torch.sqrt(mag2.mean(dim=-1, keepdim=True) + self.eps)
        scale = self.gamma / rms
        return z_re * scale, z_im * scale


class ModReLU(nn.Module):
    def __init__(self, d, init_bias=0.5, eps=1e-6):
        super().__init__()
        self.b = nn.Parameter(torch.full((d,), float(init_bias)))
        self.eps = eps

    def forward(self, z_re, z_im):
        mag = torch.sqrt(z_re * z_re + z_im * z_im + self.eps)
        factor = F.relu(mag + self.b) / mag
        return z_re * factor, z_im * factor


class ComplexHermitianAttention(nn.Module):
    """Causal complex Hermitian attention with phase-weighted value aggregation.

    s_{ij} = <q_i, k_j> / sqrt(d_h) = (q_re k_re^T + q_im k_im^T)
                                     + i (q_im k_re^T - q_re k_im^T) / sqrt(d_h)
    alpha_{ij} = softmax_j(Re(s_{ij})) over j <= i
    psi_{ij} = atan2(Im(s_{ij}), Re(s_{ij}) + eps)
    w_{ij} = alpha_{ij} * exp(i * psi_{ij})
    out_i = sum_{j <= i} w_{ij} * v_j
    """

    def __init__(self, d, n_heads, eps=1e-6):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.eps = eps
        self.q_proj = ComplexLinear(d, d)
        self.k_proj = ComplexLinear(d, d)
        self.v_proj = ComplexLinear(d, d)
        self.o_proj = ComplexLinear(d, d)

    def forward(self, z_re, z_im):
        bsz, seq_len, d = z_re.shape
        nh, dh = self.n_heads, self.head_dim
        q_re, q_im = self.q_proj(z_re, z_im)
        k_re, k_im = self.k_proj(z_re, z_im)
        v_re, v_im = self.v_proj(z_re, z_im)

        q_re = q_re.view(bsz, seq_len, nh, dh).transpose(1, 2)
        q_im = q_im.view(bsz, seq_len, nh, dh).transpose(1, 2)
        k_re = k_re.view(bsz, seq_len, nh, dh).transpose(1, 2)
        k_im = k_im.view(bsz, seq_len, nh, dh).transpose(1, 2)
        v_re = v_re.view(bsz, seq_len, nh, dh).transpose(1, 2)
        v_im = v_im.view(bsz, seq_len, nh, dh).transpose(1, 2)

        s_re = (torch.matmul(q_re, k_re.transpose(-2, -1))
                + torch.matmul(q_im, k_im.transpose(-2, -1))) * self.scale
        s_im = (torch.matmul(q_im, k_re.transpose(-2, -1))
                - torch.matmul(q_re, k_im.transpose(-2, -1))) * self.scale

        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=z_re.device, dtype=torch.bool),
            diagonal=1,
        ) if getattr(self, "_cached_len", -1) != seq_len or self._cached_mask.device != z_re.device else self._cached_mask
        self._cached_len = seq_len
        self._cached_mask = causal_mask
        # Compute phase before masking logits so gradients stay clean
        psi = torch.atan2(s_im, s_re + self.eps)
        s_re_masked = s_re.masked_fill(causal_mask, -1e9)
        alpha = F.softmax(s_re_masked, dim=-1)
        w_re = alpha * torch.cos(psi)
        w_im = alpha * torch.sin(psi)

        o_re = torch.matmul(w_re, v_re) - torch.matmul(w_im, v_im)
        o_im = torch.matmul(w_re, v_im) + torch.matmul(w_im, v_re)
        o_re = o_re.transpose(1, 2).contiguous().view(bsz, seq_len, d)
        o_im = o_im.transpose(1, 2).contiguous().view(bsz, seq_len, d)
        return self.o_proj(o_re, o_im)


class ComplexLayer(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.unitary = CayleyUnitary(d)
        self.phase_acc = PhaseAccumulator(d)
        self.attn = ComplexHermitianAttention(d, n_heads)
        self.norm = ComplexRMSNorm(d)
        self.act = ModReLU(d, init_bias=0.5)

    def forward(self, z_re, z_im):
        u_re, u_im = self.unitary(z_re, z_im)
        p_re, p_im = self.phase_acc(u_re, u_im)
        a_re, a_im = self.attn(p_re, p_im)
        r_re, r_im = p_re + a_re, p_im + a_im
        n_re, n_im = self.norm(r_re, r_im)
        return self.act(n_re, n_im)


class NativeComplexModel(nn.Module):
    def __init__(self, vocab_size, out_classes, d=D_COMPLEX, n_heads=N_HEADS, n_layers=N_LAYERS):
        super().__init__()
        self.d = d
        self.n_layers = n_layers
        emb_std = 1.0 / math.sqrt(float(2 * d))
        self.emb_re = nn.Embedding(vocab_size, d)
        self.emb_im = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.emb_re.weight, mean=0.0, std=emb_std)
        nn.init.normal_(self.emb_im.weight, mean=0.0, std=emb_std)
        self.layers = nn.ModuleList([ComplexLayer(d, n_heads) for _ in range(n_layers)])
        self.readout = nn.Linear(2 * d, out_classes)

    def forward(self, tokens, intervene_fn=None, return_states=False):
        _, seq_len = tokens.shape
        pe_re, pe_im = sinusoidal_pe_pair(seq_len, self.d, tokens.device, dtype=torch.float32)
        z_re = self.emb_re(tokens) + pe_re.unsqueeze(0)
        z_im = self.emb_im(tokens) + pe_im.unsqueeze(0)
        states = []
        for l_idx, layer in enumerate(self.layers):
            z_re, z_im = layer(z_re, z_im)
            if intervene_fn is not None:
                z_re, z_im = intervene_fn(l_idx, z_re, z_im)
            if return_states:
                states.append((z_re, z_im))
        feat = torch.cat([z_re, z_im], dim=-1)
        logits = self.readout(feat)
        if return_states:
            return logits, states
        return logits

    def max_unitarity_error(self, use_float64=False):
        return max(layer.unitary.unitarity_error(use_float64=use_float64) for layer in self.layers)


# ---------------------------------------------------------------------------
# Parameter-Matched Real Twin (R^{2d}, 2d=64)
# ---------------------------------------------------------------------------
class CayleyOrthogonal(nn.Module):
    """Exact Q = (I - S)(I + S)^{-1} with skew-symmetric S using d(d-1)/2 params."""

    def __init__(self, d2):
        super().__init__()
        self.d2 = d2
        iu, ju = torch.triu_indices(d2, d2, offset=1)
        self.register_buffer("iu", iu)
        self.register_buffer("ju", ju)
        self.triu_s = nn.Parameter(torch.randn(iu.numel()) * 0.05)

    def matrix(self, dtype=torch.float32):
        dev = self.triu_s.device
        ts = self.triu_s.to(dtype)
        w = torch.zeros(self.d2, self.d2, device=dev, dtype=dtype)
        w[self.iu, self.ju] = ts
        w[self.ju, self.iu] = -ts
        s = 0.5 * (w - w.T)
        eye = torch.eye(self.d2, device=dev, dtype=dtype)
        return torch.linalg.solve(eye + s, eye - s)

    def forward(self, x):
        q = self.matrix(dtype=torch.float32)
        return x @ q.T

    def orthogonality_error(self, use_float64=False):
        with torch.no_grad():
            dt = torch.float64 if use_float64 else torch.float32
            q = self.matrix(dtype=dt)
            eye = torch.eye(self.d2, device=q.device, dtype=dt)
            err = torch.linalg.norm(q.T @ q - eye, ord="fro").item()
        return float(err)


class RealElementwiseGate(nn.Module):
    def __init__(self, d2):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d2))
        self.bias = nn.Parameter(torch.zeros(d2))

    def forward(self, x):
        return x * self.scale + self.bias


class RealRMSNorm(nn.Module):
    def __init__(self, d2, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d2))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
        return x * (self.gamma / rms)


class RealDotProductAttention(nn.Module):
    def __init__(self, d2, inner_dim, n_heads):
        super().__init__()
        assert inner_dim % n_heads == 0
        self.d2 = d2
        self.inner_dim = inner_dim
        self.n_heads = n_heads
        self.head_dim = inner_dim // n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.q_proj = nn.Linear(d2, inner_dim)
        self.k_proj = nn.Linear(d2, inner_dim)
        self.v_proj = nn.Linear(d2, inner_dim)
        self.o_proj = nn.Linear(inner_dim, d2)
        for lin in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        bsz, seq_len, _ = x.shape
        nh, dh = self.n_heads, self.head_dim
        q = self.q_proj(x).view(bsz, seq_len, nh, dh).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, nh, dh).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, nh, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        ) if getattr(self, "_cached_len", -1) != seq_len or self._cached_mask.device != x.device else self._cached_mask
        self._cached_len = seq_len
        self._cached_mask = causal_mask
        scores = scores.masked_fill(causal_mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.inner_dim)
        return self.o_proj(out)


class RealLayer(nn.Module):
    def __init__(self, d2, inner_dim, n_heads):
        super().__init__()
        self.ortho = CayleyOrthogonal(d2)
        self.gate = RealElementwiseGate(d2)
        self.attn = RealDotProductAttention(d2, inner_dim, n_heads)
        self.norm = RealRMSNorm(d2)

    def forward(self, x):
        qx = self.ortho(x)
        gx = self.gate(qx)
        ax = self.attn(gx)
        rx = gx + ax
        return F.silu(self.norm(rx))


class RealTwinModel(nn.Module):
    def __init__(self, vocab_size, out_classes, d2=D_REAL,
                 inner_dim=REAL_ATTN_INNER_MATCHED, n_heads=N_HEADS, n_layers=N_LAYERS):
        super().__init__()
        self.d2 = d2
        self.d_half = d2 // 2
        self.n_layers = n_layers
        emb_std = 1.0 / math.sqrt(float(d2))
        self.emb = nn.Embedding(vocab_size, d2)
        nn.init.normal_(self.emb.weight, mean=0.0, std=emb_std)
        self.layers = nn.ModuleList([RealLayer(d2, inner_dim, n_heads) for _ in range(n_layers)])
        self.readout = nn.Linear(d2, out_classes)

    def forward(self, tokens, intervene_fn=None):
        _, seq_len = tokens.shape
        pe_s, pe_c = sinusoidal_pe_pair(seq_len, self.d_half, tokens.device, dtype=torch.float32)
        pe = torch.cat([pe_s, pe_c], dim=-1)
        x = self.emb(tokens) + pe.unsqueeze(0)
        for l_idx, layer in enumerate(self.layers):
            x = layer(x)
            if intervene_fn is not None:
                x = intervene_fn(l_idx, x)
        return self.readout(x)

    def max_orthogonality_error(self, use_float64=False):
        return max(layer.ortho.orthogonality_error(use_float64=use_float64) for layer in self.layers)


def count_trainable_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ---------------------------------------------------------------------------
# Training and Evaluation
# ---------------------------------------------------------------------------
def eval_final_acc(model, x_np, y_final_np, batch_size=256, intervene_fn=None):
    model.eval()
    correct = 0
    total = len(x_np)
    with torch.no_grad():
        for i in range(0, total, batch_size):
            xb = torch.from_numpy(x_np[i:i + batch_size])
            yb = y_final_np[i:i + batch_size]
            logits = model(xb, intervene_fn=intervene_fn)
            preds = logits[:, -1, :].argmax(dim=-1).numpy()
            correct += int((preds == yb).sum())
    return float(correct) / float(total)


def eval_task_a_all_step_acc(model, x_np, y_np, batch_size=256):
    model.eval()
    correct = 0
    total = x_np.shape[0] * x_np.shape[1]
    with torch.no_grad():
        for i in range(0, x_np.shape[0], batch_size):
            xb = torch.from_numpy(x_np[i:i + batch_size])
            yb = y_np[i:i + batch_size]
            logits = model(xb)
            preds = logits.argmax(dim=-1).numpy()
            correct += int((preds == yb).sum())
    return float(correct) / float(total)


def eval_loss_final_or_seq(model, x_np, y_np, task, batch_size=256):
    model.eval()
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for i in range(0, len(x_np), batch_size):
            xb = torch.from_numpy(x_np[i:i + batch_size])
            yb = torch.from_numpy(y_np[i:i + batch_size])
            logits = model(xb)
            if task == "A":
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
            else:
                loss = F.cross_entropy(logits[:, -1, :], yb)
            total_loss += float(loss.item()) * len(xb)
            total_n += len(xb)
    return total_loss / float(total_n)


def train_one(model, x_tr, y_tr, x_te, y_te, task, seed, epochs=DEFAULT_EPOCHS):
    set_seed(seed)
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=MIN_LR)
    n_tr = len(x_tr)
    rng = np.random.default_rng(seed + 10000)
    y_te_final = y_te[:, -1] if task == "A" else y_te
    y_tr_final = y_tr[:, -1] if task == "A" else y_tr
    curve = []
    record_epochs = set([1, epochs] + list(range(10, epochs, 10)))

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        ep_loss = 0.0
        for i in range(0, n_tr, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            xb = torch.from_numpy(x_tr[idx])
            yb = torch.from_numpy(y_tr[idx])
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            if task == "A":
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
            else:
                loss = F.cross_entropy(logits[:, -1, :], yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            ep_loss += float(loss.item()) * len(idx)
        sched.step()
        if ep in record_epochs:
            tr_acc = eval_final_acc(model, x_tr, y_tr_final)
            te_acc = eval_final_acc(model, x_te, y_te_final)
            te_loss = eval_loss_final_or_seq(model, x_te, y_te, task)
            curve.append({
                "epoch": ep,
                "train_loss": round(ep_loss / float(n_tr), 6),
                "test_loss": round(te_loss, 6),
                "train_final_acc": round(tr_acc, 6),
                "test_final_acc": round(te_acc, 6),
            })

    wall_s = time.perf_counter() - t0
    final_tr_acc = eval_final_acc(model, x_tr, y_tr_final)
    final_te_acc = eval_final_acc(model, x_te, y_te_final)
    extra = {}
    if task == "A":
        extra["train_all_step_acc"] = eval_task_a_all_step_acc(model, x_tr, y_tr)
        extra["test_all_step_acc"] = eval_task_a_all_step_acc(model, x_te, y_te)
    return {
        "train_final_acc": final_tr_acc,
        "test_final_acc": final_te_acc,
        "wall_seconds": round(wall_s, 3),
        "curve": curve,
        **extra,
    }


# ---------------------------------------------------------------------------
# C2 Interventions
# ---------------------------------------------------------------------------
def run_c2_complex(model, x_te, y_te_final, seed, base_acc):
    # (b) Amplitude-preserving random phase (both layers, plus per-layer diagnostics)
    def make_phase_scramble(draw_seed, target_layers):
        gen = torch.Generator().manual_seed(draw_seed)

        def fn(l_idx, z_re, z_im):
            if l_idx not in target_layers:
                return z_re, z_im
            mag = torch.sqrt(z_re * z_re + z_im * z_im)
            phi = (torch.rand(z_re.shape, generator=gen) * (2.0 * math.pi)) - math.pi
            return mag * torch.cos(phi), mag * torch.sin(phi)
        return fn

    # (e) 5%-norm additive Gaussian noise (per-token relative norm in C^d)
    def make_noise_fn(draw_seed, target_layers, rel_norm=NOISE_REL_NORM):
        gen = torch.Generator().manual_seed(draw_seed)

        def fn(l_idx, z_re, z_im):
            if l_idx not in target_layers:
                return z_re, z_im
            n_re = torch.randn(z_re.shape, generator=gen)
            n_im = torch.randn(z_im.shape, generator=gen)
            z_norm = torch.sqrt((z_re * z_re + z_im * z_im).sum(dim=-1, keepdim=True) + 1e-12)
            n_norm = torch.sqrt((n_re * n_re + n_im * n_im).sum(dim=-1, keepdim=True) + 1e-12)
            scale = (rel_norm * z_norm) / n_norm
            return z_re + n_re * scale, z_im + n_im * scale
        return fn

    def real_only_fn(target_layers):
        def fn(l_idx, z_re, z_im):
            if l_idx not in target_layers:
                return z_re, z_im
            return z_re, torch.zeros_like(z_im)
        return fn

    def conj_fn(target_layers):
        def fn(l_idx, z_re, z_im):
            if l_idx not in target_layers:
                return z_re, z_im
            return z_re, -z_im
        return fn

    both = {0, 1}
    ps_draws = [eval_final_acc(model, x_te, y_te_final,
                               intervene_fn=make_phase_scramble(seed * 100 + d, both))
                for d in range(N_ABLATION_DRAWS)]
    ns_draws = [eval_final_acc(model, x_te, y_te_final,
                               intervene_fn=make_noise_fn(seed * 100 + 50 + d, both))
                for d in range(N_ABLATION_DRAWS)]
    ps_l1 = [eval_final_acc(model, x_te, y_te_final,
                            intervene_fn=make_phase_scramble(seed * 100 + 20 + d, {0}))
             for d in range(N_ABLATION_DRAWS)]
    ps_l2 = [eval_final_acc(model, x_te, y_te_final,
                            intervene_fn=make_phase_scramble(seed * 100 + 40 + d, {1}))
             for d in range(N_ABLATION_DRAWS)]

    acc_ps = float(np.mean(ps_draws))
    acc_re = eval_final_acc(model, x_te, y_te_final, intervene_fn=real_only_fn(both))
    acc_re_l1 = eval_final_acc(model, x_te, y_te_final, intervene_fn=real_only_fn({0}))
    acc_re_l2 = eval_final_acc(model, x_te, y_te_final, intervene_fn=real_only_fn({1}))
    acc_conj = eval_final_acc(model, x_te, y_te_final, intervene_fn=conj_fn(both))
    acc_noise = float(np.mean(ns_draws))

    # Sanity check exact amplitude preservation on a batch
    gen_chk = torch.Generator().manual_seed(seed + 777)
    z_r_t = torch.randn(16, 4, D_COMPLEX, generator=gen_chk)
    z_i_t = torch.randn(16, 4, D_COMPLEX, generator=gen_chk)
    fn_chk = make_phase_scramble(seed + 888, both)
    zr2, zi2 = fn_chk(0, z_r_t, z_i_t)
    amp_err = float((torch.sqrt(z_r_t**2 + z_i_t**2) - torch.sqrt(zr2**2 + zi2**2)).abs().max().item())

    return {
        "unablated_acc": base_acc,
        "phase_scramble_both_acc": acc_ps,
        "phase_scramble_both_draws": ps_draws,
        "phase_scramble_both_drop": base_acc - acc_ps,
        "real_only_both_acc": acc_re,
        "real_only_both_drop": base_acc - acc_re,
        "conj_both_acc": acc_conj,
        "conj_both_drop": base_acc - acc_conj,
        "noise_5pct_both_acc": acc_noise,
        "noise_5pct_both_draws": ns_draws,
        "noise_5pct_both_drop": base_acc - acc_noise,
        "ps_minus_noise_drop": (base_acc - acc_ps) - (base_acc - acc_noise),
        "re_minus_noise_drop": (base_acc - acc_re) - (base_acc - acc_noise),
        "phase_scramble_amp_max_err": amp_err,
        "diagnostics": {
            "phase_scramble_l1_acc": float(np.mean(ps_l1)),
            "phase_scramble_l2_acc": float(np.mean(ps_l2)),
            "real_only_l1_acc": acc_re_l1,
            "real_only_l2_acc": acc_re_l2,
        },
    }


def run_c2_real_twin(model, x_te, y_te_final, seed, base_acc):
    both = {0, 1}

    def make_rademacher_fn(draw_seed, target_layers):
        gen = torch.Generator().manual_seed(draw_seed)

        def fn(l_idx, x):
            if l_idx not in target_layers:
                return x
            signs = torch.randint(0, 2, x.shape, generator=gen, dtype=x.dtype) * 2.0 - 1.0
            return x * signs
        return fn

    def negate_fn(l_idx, x):
        return -x if l_idx in both else x

    def half_zero_fn(l_idx, x):
        if l_idx not in both:
            return x
        out = x.clone()
        out[..., out.shape[-1] // 2:] = 0.0
        return out

    def make_noise_fn(draw_seed, target_layers, rel_norm=NOISE_REL_NORM):
        gen = torch.Generator().manual_seed(draw_seed)

        def fn(l_idx, x):
            if l_idx not in target_layers:
                return x
            n = torch.randn(x.shape, generator=gen)
            x_norm = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-12)
            n_norm = torch.sqrt((n * n).sum(dim=-1, keepdim=True) + 1e-12)
            return x + n * ((rel_norm * x_norm) / n_norm)
        return fn

    sf_draws = [eval_final_acc(model, x_te, y_te_final,
                               intervene_fn=make_rademacher_fn(seed * 100 + 200 + d, both))
                for d in range(N_ABLATION_DRAWS)]
    ns_draws = [eval_final_acc(model, x_te, y_te_final,
                               intervene_fn=make_noise_fn(seed * 100 + 250 + d, both))
                for d in range(N_ABLATION_DRAWS)]
    acc_sf = float(np.mean(sf_draws))
    acc_neg = eval_final_acc(model, x_te, y_te_final, intervene_fn=negate_fn)
    acc_hz = eval_final_acc(model, x_te, y_te_final, intervene_fn=half_zero_fn)
    acc_ns = float(np.mean(ns_draws))

    return {
        "unablated_acc": base_acc,
        "random_sign_flip_both_acc": acc_sf,
        "random_sign_flip_both_drop": base_acc - acc_sf,
        "global_negate_both_acc": acc_neg,
        "global_negate_both_drop": base_acc - acc_neg,
        "half_zero_both_acc": acc_hz,
        "half_zero_both_drop": base_acc - acc_hz,
        "noise_5pct_both_acc": acc_ns,
        "noise_5pct_both_drop": base_acc - acc_ns,
    }


# ---------------------------------------------------------------------------
# C3 Full-Rank Float64 Spectral Audit
# ---------------------------------------------------------------------------
def spectral_metrics_from_eigs(eigs):
    ev = np.asarray(eigs, dtype=np.float64)
    ev = np.maximum(ev, 0.0)
    total = float(ev.sum())
    if total <= 0.0:
        return {"df": 0.0, "sigma": 0.0, "nabla_s": 0.0, "rank_nonzero": 0}
    ev_n = ev / total
    sum_sq = float(np.sum(ev_n * ev_n))
    df = 1.0 / max(sum_sq, 1e-12)
    sigma = 1.0 / max(df, 1e-10)
    pos = ev_n[ev_n > 1e-15]
    nabla_s = float(-np.sum(pos * np.log(pos)))
    nz = int(np.sum(ev > 1e-12 * float(ev.max())))
    return {"df": float(df), "sigma": float(sigma), "nabla_s": float(nabla_s), "rank_nonzero": nz}


def gram_metrics_complex(z):
    # z: (N, d) complex128
    h = z @ z.conj().T
    h = 0.5 * (h + h.conj().T)
    h_norm = float(np.linalg.norm(h, ord="fro"))
    im_h = h.imag
    im_norm = float(np.linalg.norm(im_h, ord="fro"))
    f_im_gram = im_norm / h_norm if h_norm > 0.0 else 0.0

    ev_h = np.linalg.eigvalsh(h)
    m_h = spectral_metrics_from_eigs(ev_h)

    # DF-EMB-01(Im(H)) over squared singular values (nonzero eigenvalues of Im(H)^T Im(H))
    if im_norm > 0.0:
        sv_im = np.linalg.svd(im_h, compute_uv=False)
        m_im = spectral_metrics_from_eigs(sv_im * sv_im)
    else:
        m_im = {"df": 0.0, "sigma": 0.0, "nabla_s": 0.0, "rank_nonzero": 0}

    return {
        "f_im_gram": float(f_im_gram),
        "df_h": m_h["df"],
        "sigma_h": m_h["sigma"],
        "nabla_s_h": m_h["nabla_s"],
        "rank_h": m_h["rank_nonzero"],
        "df_im_h": m_im["df"],
        "sigma_im_h": m_im["sigma"],
        "rank_im_h": m_im["rank_nonzero"],
    }


def pr_of_real_matrix(r):
    # Eigenvalues of R^T R equal nonzero eigenvalues of R R^T (faster & identical)
    r = np.asarray(r, dtype=np.float64)
    sv = np.linalg.svd(r, compute_uv=False)
    return spectral_metrics_from_eigs(sv * sv)["df"]


def extract_c3_states(model, x_te, n_samples=N_C3_SAMPLES):
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(x_te[:n_samples])
        _, states = model(xb, return_states=True)
        z_re, z_im = states[-1]  # post-layer-2
        z_re_f = z_re[:, -1, :].double().numpy()
        z_im_f = z_im[:, -1, :].double().numpy()
    return z_re_f + 1j * z_im_f


def run_c3_audit(model, x_te, seed, task):
    z = extract_c3_states(model, x_te, n_samples=N_C3_SAMPLES)
    assert z.shape == (N_C3_SAMPLES, D_COMPLEX) and z.dtype == np.complex128
    obs = gram_metrics_complex(z)

    # Real-projected control (Im(Z) = 0 -> Im(H) = 0)
    z_real_proj = z.real.astype(np.complex128)
    real_ctrl = gram_metrics_complex(z_real_proj)

    # 50 amplitude-matched per-entry random-phase controls
    rng = np.random.default_rng(seed * 1000 + (1 if task == "A" else 2))
    amps = np.abs(z)
    null_records = []
    max_amp_err = 0.0
    for _ in range(N_C3_NULL_DRAWS):
        phi = rng.uniform(-np.pi, np.pi, size=z.shape)
        z_rand = amps * np.exp(1j * phi)
        amp_err = float(np.max(np.abs(np.abs(z_rand) - amps)))
        if amp_err > max_amp_err:
            max_amp_err = amp_err
        null_records.append(gram_metrics_complex(z_rand))

    null_df_h = np.array([r["df_h"] for r in null_records], dtype=np.float64)
    null_df_im = np.array([r["df_im_h"] for r in null_records], dtype=np.float64)
    null_sig_h = np.array([r["sigma_h"] for r in null_records], dtype=np.float64)
    null_nab_h = np.array([r["nabla_s_h"] for r in null_records], dtype=np.float64)
    null_f_im = np.array([r["f_im_gram"] for r in null_records], dtype=np.float64)

    mean_null_df_h = float(null_df_h.mean())
    mean_null_df_im = float(null_df_im.mean())
    mean_null_sig_h = float(null_sig_h.mean())
    mean_null_nab_h = float(null_nab_h.mean())

    red_df_h = (mean_null_df_h - obs["df_h"]) / mean_null_df_h if mean_null_df_h > 0 else 0.0
    red_df_im = (mean_null_df_im - obs["df_im_h"]) / mean_null_df_im if mean_null_df_im > 0 else 0.0

    k_df_h = int(np.sum(null_df_h <= obs["df_h"]))
    k_df_im = int(np.sum(null_df_im <= obs["df_im_h"]))
    k_nab_h = int(np.sum(null_nab_h <= obs["nabla_s_h"]))
    p_df_h = float((1 + k_df_h) / (1 + N_C3_NULL_DRAWS))
    p_df_im = float((1 + k_df_im) / (1 + N_C3_NULL_DRAWS))
    p_nab_h = float((1 + k_nab_h) / (1 + N_C3_NULL_DRAWS))

    # Diagnostics: circular_order(Z), non-halving realification ratio, centered Gram
    unit_z = z / np.maximum(amps, 1e-12)
    circ_global = float(np.abs(unit_z.mean()))
    circ_per_channel = float(np.mean(np.abs(unit_z.mean(axis=0))))
    circ_per_token = float(np.mean(np.abs(unit_z.mean(axis=1))))

    r_full = np.hstack([z.real, z.imag])
    r_re = z.real
    pr_r_full = pr_of_real_matrix(r_full)
    pr_r_re = pr_of_real_matrix(r_re)
    realification_ratio = pr_r_full / pr_r_re if pr_r_re > 0 else 0.0

    # Centered Gram diagnostic (removes constant mean vector)
    zc = z - z.mean(axis=0, keepdims=True)
    obs_centered = gram_metrics_complex(zc)
    null_c_df_h = []
    null_c_df_im = []
    for _ in range(20):
        phi = rng.uniform(-np.pi, np.pi, size=z.shape)
        zr = amps * np.exp(1j * phi)
        zrc = zr - zr.mean(axis=0, keepdims=True)
        mc = gram_metrics_complex(zrc)
        null_c_df_h.append(mc["df_h"])
        null_c_df_im.append(mc["df_im_h"])

    # Also compute exact SVD rank of Z (confirm zero truncation, full rank 32)
    sv_z = np.linalg.svd(z, compute_uv=False)
    z_rank = int(np.sum(sv_z > 1e-12 * float(sv_z.max())))

    # Im(H) mean-only check vs centered
    return {
        "z_shape": list(z.shape),
        "z_rank": z_rank,
        "z_smin_over_smax": float(sv_z[-1] / sv_z[0]) if sv_z[0] > 0 else 0.0,
        "max_null_amp_err": max_amp_err,
        "obs": obs,
        "real_projected_control": real_ctrl,
        "null_50_summary": {
            "f_im_gram_mean": float(null_f_im.mean()),
            "f_im_gram_std": float(null_f_im.std(ddof=1)),
            "df_h_mean": mean_null_df_h,
            "df_h_std": float(null_df_h.std(ddof=1)),
            "df_h_min": float(null_df_h.min()),
            "df_im_h_mean": mean_null_df_im,
            "df_im_h_std": float(null_df_im.std(ddof=1)),
            "df_im_h_min": float(null_df_im.min()),
            "sigma_h_mean": mean_null_sig_h,
            "sigma_h_std": float(null_sig_h.std(ddof=1)),
            "sigma_h_max": float(null_sig_h.max()),
            "nabla_s_h_mean": mean_null_nab_h,
            "nabla_s_h_std": float(null_nab_h.std(ddof=1)),
        },
        "comparisons": {
            "df_h_rel_reduction": float(red_df_h),
            "df_h_null_le_obs": k_df_h,
            "df_h_p_emp": p_df_h,
            "df_im_h_rel_reduction": float(red_df_im),
            "df_im_h_null_le_obs": k_df_im,
            "df_im_h_p_emp": p_df_im,
            "nabla_s_h_lower_than_null_mean": bool(obs["nabla_s_h"] < mean_null_nab_h),
            "nabla_s_h_diff": float(obs["nabla_s_h"] - mean_null_nab_h),
            "nabla_s_h_null_le_obs": k_nab_h,
            "nabla_s_h_p_emp": p_nab_h,
            "sigma_h_ratio_obs_over_null": float(obs["sigma_h"] / mean_null_sig_h) if mean_null_sig_h > 0 else 0.0,
        },
        "diagnostics": {
            "circular_order_global": circ_global,
            "circular_order_per_channel": circ_per_channel,
            "circular_order_per_token": circ_per_token,
            "pr_real_full_64": float(pr_r_full),
            "pr_real_re_32": float(pr_r_re),
            "realification_pr_ratio": float(realification_ratio),
            "centered_obs": obs_centered,
            "centered_null20_df_h_mean": float(np.mean(null_c_df_h)),
            "centered_null20_df_im_h_mean": float(np.mean(null_c_df_im)),
            "centered_df_h_rel_reduction": float(
                (np.mean(null_c_df_h) - obs_centered["df_h"]) / np.mean(null_c_df_h)
            ) if np.mean(null_c_df_h) > 0 else 0.0,
            "centered_df_im_h_rel_reduction": float(
                (np.mean(null_c_df_im) - obs_centered["df_im_h"]) / np.mean(null_c_df_im)
            ) if np.mean(null_c_df_im) > 0 else 0.0,
        },
    }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_criteria(summary):
    # C1
    a_c = np.array([r["complex"]["test_final_acc"] for r in summary["task_A"]["seeds"]])
    a_r = np.array([r["real_matched"]["test_final_acc"] for r in summary["task_A"]["seeds"]])
    b_c = np.array([r["complex"]["test_final_acc"] for r in summary["task_B"]["seeds"]])
    b_r = np.array([r["real_matched"]["test_final_acc"] for r in summary["task_B"]["seeds"]])

    a_wins = int(np.sum(a_c > a_r))
    c1a_acc = bool(float(a_c.mean()) >= 0.85)
    c1a_margin = bool(float(a_c.mean() - a_r.mean()) >= 0.05)
    c1a_wins = bool(a_wins >= 4)
    c1b_acc = bool(float(b_c.mean()) >= 0.80)
    c1b_noninf = bool(float(b_c.mean()) >= float(b_r.mean()) - 0.03)
    c1_pass = c1a_acc and c1a_margin and c1a_wins and c1b_acc and c1b_noninf

    # C2
    def c2_task_eval(task_key):
        rows = [r["c2_complex"] for r in summary[task_key]["seeds"]]
        ps_drops = np.array([r["phase_scramble_both_drop"] for r in rows])
        re_drops = np.array([r["real_only_both_drop"] for r in rows])
        ns_drops = np.array([r["noise_5pct_both_drop"] for r in rows])
        ps_ex = ps_drops - ns_drops
        re_ex = re_drops - ns_drops
        return {
            "ps_drop_mean": float(ps_drops.mean()),
            "ps_drop_min": float(ps_drops.min()),
            "ps_drop_ge_025_count": int(np.sum(ps_drops >= 0.25)),
            "re_drop_mean": float(re_drops.mean()),
            "re_drop_min": float(re_drops.min()),
            "re_drop_ge_025_count": int(np.sum(re_drops >= 0.25)),
            "noise_drop_mean": float(ns_drops.mean()),
            "ps_minus_noise_mean": float(ps_ex.mean()),
            "ps_minus_noise_min": float(ps_ex.min()),
            "ps_minus_noise_ge_015_count": int(np.sum(ps_ex >= 0.15)),
            "re_minus_noise_mean": float(re_ex.mean()),
            "re_minus_noise_min": float(re_ex.min()),
            "re_minus_noise_ge_015_count": int(np.sum(re_ex >= 0.15)),
            "pass_all_5_ps": bool(np.all(ps_drops >= 0.25)),
            "pass_all_5_re": bool(np.all(re_drops >= 0.25)),
            "pass_all_5_ps_ex": bool(np.all(ps_ex >= 0.15)),
            "pass_all_5_re_ex": bool(np.all(re_ex >= 0.15)),
            "pass_mean_ps_ex": bool(float(ps_ex.mean()) >= 0.15),
            "pass_mean_re_ex": bool(float(re_ex.mean()) >= 0.15),
            "pass_strict": bool(
                np.all(ps_drops >= 0.25) and np.all(re_drops >= 0.25)
                and np.all(ps_ex >= 0.15) and np.all(re_ex >= 0.15)
            ),
        }

    c2_a = c2_task_eval("task_A")
    c2_b = c2_task_eval("task_B")
    c2_pass = c2_a["pass_strict"] and c2_b["pass_strict"]

    # C3
    def c3_task_eval(task_key):
        rows = [r["c3_complex"] for r in summary[task_key]["seeds"]]
        f_im = np.array([r["obs"]["f_im_gram"] for r in rows])
        f_im_real = np.array([r["real_projected_control"]["f_im_gram"] for r in rows])
        df_h_red = np.array([r["comparisons"]["df_h_rel_reduction"] for r in rows])
        df_h_p = np.array([r["comparisons"]["df_h_p_emp"] for r in rows])
        df_im_red = np.array([r["comparisons"]["df_im_h_rel_reduction"] for r in rows])
        df_im_p = np.array([r["comparisons"]["df_im_h_p_emp"] for r in rows])
        nab_low = np.array([r["comparisons"]["nabla_s_h_lower_than_null_mean"] for r in rows])

        ok_df_h = (df_h_red >= 0.25) & (df_h_p < 0.02)
        ok_df_im = (df_im_red >= 0.25) & (df_im_p < 0.02)
        ok_both = ok_df_h & ok_df_im
        ok_both_nab = ok_both & nab_low
        return {
            "f_im_gram_mean": float(f_im.mean()),
            "f_im_gram_min": float(f_im.min()),
            "real_proj_f_im_gram_max": float(f_im_real.max()),
            "pass_f_im_gram": bool(float(f_im.mean()) >= 0.10 and float(f_im_real.max()) == 0.0),
            "df_h_rel_red_mean": float(df_h_red.mean()),
            "df_h_rel_red_min": float(df_h_red.min()),
            "df_h_pass_count": int(np.sum(ok_df_h)),
            "df_im_h_rel_red_mean": float(df_im_red.mean()),
            "df_im_h_rel_red_min": float(df_im_red.min()),
            "df_im_h_pass_count": int(np.sum(ok_df_im)),
            "both_pass_count": int(np.sum(ok_both)),
            "nabla_s_lower_count": int(np.sum(nab_low)),
            "both_plus_nabla_s_pass_count": int(np.sum(ok_both_nab)),
            "pass_strict": bool(
                float(f_im.mean()) >= 0.10
                and float(f_im_real.max()) == 0.0
                and int(np.sum(ok_both)) >= 4
            ),
            "pass_strict_with_nabla_s": bool(
                float(f_im.mean()) >= 0.10
                and float(f_im_real.max()) == 0.0
                and int(np.sum(ok_both_nab)) >= 4
            ),
        }

    c3_a = c3_task_eval("task_A")
    c3_b = c3_task_eval("task_B")
    c3_pass = c3_a["pass_strict"] and c3_b["pass_strict"]

    def _std(arr):
        return float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

    return {
        "C1": {
            "pass": c1_pass,
            "task_A_complex_mean": float(a_c.mean()),
            "task_A_complex_std": _std(a_c),
            "task_A_real_mean": float(a_r.mean()),
            "task_A_real_std": _std(a_r),
            "task_A_diff_mean": float(a_c.mean() - a_r.mean()),
            "task_A_seed_wins": a_wins,
            "task_B_complex_mean": float(b_c.mean()),
            "task_B_complex_std": _std(b_c),
            "task_B_real_mean": float(b_r.mean()),
            "task_B_real_std": _std(b_r),
            "task_B_diff_mean": float(b_c.mean() - b_r.mean()),
            "checks": {
                "c1a_acc_ge_085": c1a_acc,
                "c1a_margin_ge_005": c1a_margin,
                "c1a_wins_ge_4": c1a_wins,
                "c1b_acc_ge_080": c1b_acc,
                "c1b_noninf_ge_minus_003": c1b_noninf,
            },
        },
        "C2": {
            "pass": c2_pass,
            "task_A": c2_a,
            "task_B": c2_b,
        },
        "C3": {
            "pass": c3_pass,
            "pass_with_nabla_s": c3_a["pass_strict_with_nabla_s"] and c3_b["pass_strict_with_nabla_s"],
            "task_A": c3_a,
            "task_B": c3_b,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Q51 P-014 independent experiment")
    parser.add_argument("--out", default="results/q51_p014_results.json")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--include-fullwidth-diag", action="store_true")
    parser.add_argument("--merge-inputs", nargs="+", default=None,
                        help="Merge per-seed JSON files produced by this script")
    args = parser.parse_args()

    if args.merge_inputs:
        parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.merge_inputs]
        merged = {
            "meta": dict(parts[0]["meta"]),
            "task_A": {"seeds": []},
            "task_B": {"seeds": []},
        }
        all_seeds = []
        max_wall = 0.0
        sum_wall = 0.0
        for p in parts:
            sum_wall += float(p["meta"].get("total_wall_seconds", 0.0))
            max_wall = max(max_wall, float(p["meta"].get("total_wall_seconds", 0.0)))
            merged["task_A"]["seeds"].extend(p["task_A"]["seeds"])
            merged["task_B"]["seeds"].extend(p["task_B"]["seeds"])
            all_seeds.extend(p["meta"]["seeds"])
        merged["task_A"]["seeds"].sort(key=lambda r: r["seed"])
        merged["task_B"]["seeds"].sort(key=lambda r: r["seed"])
        merged["meta"]["seeds"] = sorted(all_seeds)
        merged["meta"]["total_wall_seconds_sum"] = round(sum_wall, 3)
        merged["meta"]["total_wall_seconds_parallel_max"] = round(max_wall, 3)
        merged["meta"]["total_wall_seconds"] = round(max_wall, 3)
        merged["criteria_eval"] = evaluate_criteria(merged)
        # Verify Task B length-gen summary and full-width diag summary
        for tk in ("task_A", "task_B"):
            if all("real_fullwidth_diag" in r for r in merged[tk]["seeds"]):
                rf_accs = [r["real_fullwidth_diag"]["test_final_acc"] for r in merged[tk]["seeds"]]
                merged[tk]["real_fullwidth_diag_mean"] = float(np.mean(rf_accs))
                merged[tk]["real_fullwidth_diag_std"] = float(np.std(rf_accs, ddof=1)) if len(rf_accs) > 1 else 0.0
        if all("len_gen_M12_acc" in r["complex"] for r in merged["task_B"]["seeds"]):
            merged["task_B"]["len_gen_M12_complex_mean"] = float(np.mean([r["complex"]["len_gen_M12_acc"] for r in merged["task_B"]["seeds"]]))
            merged["task_B"]["len_gen_M12_real_matched_mean"] = float(np.mean([r["real_matched"]["len_gen_M12_acc"] for r in merged["task_B"]["seeds"]]))
            if all("real_fullwidth_diag" in r for r in merged["task_B"]["seeds"]):
                merged["task_B"]["len_gen_M12_real_fullwidth_mean"] = float(np.mean([r["real_fullwidth_diag"]["len_gen_M12_acc"] for r in merged["task_B"]["seeds"]]))
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="ascii")
        print("=== MERGED CRITERIA SUMMARY ===")
        print(json.dumps(merged["criteria_eval"], indent=2, sort_keys=True))
        print(f"Saved merged: {out_path}")
        return

    torch.set_num_threads(1)
    assert verify_d8_group(), "D_8 group axioms failed"

    # Parameter parity check
    pc_a = count_trainable_params(NativeComplexModel(TASK_A_VOCAB, TASK_A_OUT))
    pr_a = count_trainable_params(RealTwinModel(TASK_A_VOCAB, TASK_A_OUT, inner_dim=REAL_ATTN_INNER_MATCHED))
    pr_a_full = count_trainable_params(RealTwinModel(TASK_A_VOCAB, TASK_A_OUT, inner_dim=D_REAL))
    pc_b = count_trainable_params(NativeComplexModel(TASK_B_VOCAB, TASK_B_OUT))
    pr_b = count_trainable_params(RealTwinModel(TASK_B_VOCAB, TASK_B_OUT, inner_dim=REAL_ATTN_INNER_MATCHED))
    pr_b_full = count_trainable_params(RealTwinModel(TASK_B_VOCAB, TASK_B_OUT, inner_dim=D_REAL))

    gap_a = abs(pc_a - pr_a) / float(max(pc_a, pr_a))
    gap_b = abs(pc_b - pr_b) / float(max(pc_b, pr_b))
    print(f"Task A params: complex={pc_a}, real_matched(inner={REAL_ATTN_INNER_MATCHED})={pr_a}, gap={gap_a:.4%}, real_full(64)={pr_a_full}")
    print(f"Task B params: complex={pc_b}, real_matched(inner={REAL_ATTN_INNER_MATCHED})={pr_b}, gap={gap_b:.4%}, real_full(64)={pr_b_full}")
    assert gap_a <= 0.05 and gap_b <= 0.05, "Parameter parity exceeded 5%!"

    # Initial unitarity / orthogonality check
    cm0 = NativeComplexModel(TASK_A_VOCAB, TASK_A_OUT)
    rm0 = RealTwinModel(TASK_A_VOCAB, TASK_A_OUT, inner_dim=REAL_ATTN_INNER_MATCHED)
    print(f"Init Cayley err f32: U={cm0.max_unitarity_error():.2e}, Q={rm0.max_orthogonality_error():.2e}")
    print(f"Init Cayley err f64: U={cm0.max_unitarity_error(True):.2e}, Q={rm0.max_orthogonality_error(True):.2e}")

    x_a_tr, y_a_tr, x_a_te, y_a_te, meta_a = make_task_a_data()
    x_b_tr, y_b_tr, x_b_te, y_b_te, x_b_gen, y_b_gen, meta_b = make_task_b_data()
    print(f"Task A data: tr={x_a_tr.shape}, te={x_a_te.shape}, overlap={meta_a['overlap']}")
    print(f"Task B data: tr={x_b_tr.shape}, te={x_b_te.shape}, gen_M12={x_b_gen.shape}, overlap={meta_b['overlap']}")

    if args.check_only:
        return

    t_start = time.perf_counter()
    results = {
        "meta": {
            "question": "Q51",
            "prediction_id": "P-014",
            "date": "2026-12-26",
            "device": "cpu",
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "seeds": args.seeds,
            "epochs": args.epochs,
            "batch_size": BATCH_SIZE,
            "optimizer": "AdamW",
            "lr": LR,
            "min_lr": MIN_LR,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "d_complex": D_COMPLEX,
            "d_real": D_REAL,
            "n_heads": N_HEADS,
            "n_layers": N_LAYERS,
            "real_attn_inner_matched": REAL_ATTN_INNER_MATCHED,
            "n_ablation_draws": N_ABLATION_DRAWS,
            "n_c3_samples": N_C3_SAMPLES,
            "n_c3_null_draws": N_C3_NULL_DRAWS,
            "noise_rel_norm": NOISE_REL_NORM,
            "task_A_params": {"complex": pc_a, "real_matched": pr_a, "rel_gap": gap_a, "real_fullwidth_diag": pr_a_full},
            "task_B_params": {"complex": pc_b, "real_matched": pr_b, "rel_gap": gap_b, "real_fullwidth_diag": pr_b_full},
            "data_seed_A": DATA_SEED_A,
            "data_seed_B": DATA_SEED_B,
            "task_A_meta": meta_a,
            "task_B_meta": meta_b,
            "d8_axioms_verified": True,
            "script_sha256": sha256_file(__file__),
        },
        "task_A": {"seeds": []},
        "task_B": {"seeds": []},
    }

    for task, x_tr, y_tr, x_te, y_te, vocab, n_out in [
        ("A", x_a_tr, y_a_tr, x_a_te, y_a_te, TASK_A_VOCAB, TASK_A_OUT),
        ("B", x_b_tr, y_b_tr, x_b_te, y_b_te, TASK_B_VOCAB, TASK_B_OUT),
    ]:
        y_te_final = y_te[:, -1] if task == "A" else y_te
        for seed in args.seeds:
            print(f"=== Task {task} | seed {seed} ===", flush=True)
            # Complex model
            set_seed(seed)
            cm = NativeComplexModel(vocab, n_out)
            c_res = train_one(cm, x_tr, y_tr, x_te, y_te, task, seed, epochs=args.epochs)
            c_res["unitarity_err_f32"] = cm.max_unitarity_error(False)
            c_res["unitarity_err_f64"] = cm.max_unitarity_error(True)
            if task == "B":
                c_res["len_gen_M12_acc"] = eval_final_acc(cm, x_b_gen, y_b_gen)
            c2_c = run_c2_complex(cm, x_te, y_te_final, seed, c_res["test_final_acc"])
            c3_c = run_c3_audit(cm, x_te, seed, task)
            print(
                f"  Complex: tr={c_res['train_final_acc']:.4f} te={c_res['test_final_acc']:.4f} "
                f"Uerr32={c_res['unitarity_err_f32']:.2e} "
                f"PSdrop={c2_c['phase_scramble_both_drop']:.4f} REdrop={c2_c['real_only_both_drop']:.4f} "
                f"Ndrop={c2_c['noise_5pct_both_drop']:.4f} "
                f"fIm={c3_c['obs']['f_im_gram']:.4f} "
                f"redDF={c3_c['comparisons']['df_h_rel_reduction']:.3f}(p={c3_c['comparisons']['df_h_p_emp']:.4f}) "
                f"redIm={c3_c['comparisons']['df_im_h_rel_reduction']:.3f}(p={c3_c['comparisons']['df_im_h_p_emp']:.4f}) "
                f"({c_res['wall_seconds']:.1f}s)",
                flush=True,
            )

            # Parameter-matched Real Twin
            set_seed(seed)
            rm = RealTwinModel(vocab, n_out, inner_dim=REAL_ATTN_INNER_MATCHED)
            r_res = train_one(rm, x_tr, y_tr, x_te, y_te, task, seed, epochs=args.epochs)
            r_res["orthogonality_err_f32"] = rm.max_orthogonality_error(False)
            r_res["orthogonality_err_f64"] = rm.max_orthogonality_error(True)
            if task == "B":
                r_res["len_gen_M12_acc"] = eval_final_acc(rm, x_b_gen, y_b_gen)
            c2_r = run_c2_real_twin(rm, x_te, y_te_final, seed, r_res["test_final_acc"])
            print(
                f"  RealM  : tr={r_res['train_final_acc']:.4f} te={r_res['test_final_acc']:.4f} "
                f"Qerr32={r_res['orthogonality_err_f32']:.2e} "
                f"SFdrop={c2_r['random_sign_flip_both_drop']:.4f} "
                f"HZdrop={c2_r['half_zero_both_drop']:.4f} "
                f"Ndrop={c2_r['noise_5pct_both_drop']:.4f} "
                f"({r_res['wall_seconds']:.1f}s)",
                flush=True,
            )

            row = {
                "seed": seed,
                "complex": c_res,
                "real_matched": r_res,
                "c2_complex": c2_c,
                "c2_real_matched": c2_r,
                "c3_complex": c3_c,
            }

            if args.include_fullwidth_diag:
                set_seed(seed)
                rf = RealTwinModel(vocab, n_out, inner_dim=D_REAL)
                rf_res = train_one(rf, x_tr, y_tr, x_te, y_te, task, seed, epochs=args.epochs)
                rf_res["orthogonality_err_f32"] = rf.max_orthogonality_error(False)
                rf_res["orthogonality_err_f64"] = rf.max_orthogonality_error(True)
                if task == "B":
                    rf_res["len_gen_M12_acc"] = eval_final_acc(rf, x_b_gen, y_b_gen)
                row["real_fullwidth_diag"] = rf_res
                print(
                    f"  RealFW : tr={rf_res['train_final_acc']:.4f} te={rf_res['test_final_acc']:.4f} "
                    f"Qerr32={rf_res['orthogonality_err_f32']:.2e} ({rf_res['wall_seconds']:.1f}s)",
                    flush=True,
                )

            results[f"task_{task}"]["seeds"].append(row)

    results["criteria_eval"] = evaluate_criteria(results)
    results["meta"]["total_wall_seconds"] = round(time.perf_counter() - t_start, 3)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("\n=== CRITERIA SUMMARY ===")
    print(json.dumps(results["criteria_eval"], indent=2, sort_keys=True))
    print(f"Saved: {out_path} (wall={results['meta']['total_wall_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
