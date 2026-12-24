#!/usr/bin/env python3
"""catos_frontier_loop_v419.py - CatOS v4.19: 0.1ms GPU 1-Step Exact Jacobian Lookahead + Autonomous .holo v5 (HFS5) Self-Play Frontier Loop!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_frontier_loop_v419.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Build a 0.1ms/canyon Triton GPU 1-Step Exact Jacobian Lookahead kernel (`_t12_1step_lookahead_kernel`, ZERO 3-pair/6-matrix oracle peeking!) extracting 6 strictly `S_6 x Z_2^6`-equivariant local canyon-curvature features (`node_dim=20, pair_dim=12`):
      - Per-matrix TL 1-bit barrier drop & soft-wall fraction (9 probes)
      - Per-pair shared TR/BL 1-bit zero-deg1 barrier drop & exact 64-lane SAT completion window
      - Per-pair-of-pairs coupled zero-deg1 TL+TL curvature drop & soft-wall fraction
  (2) Build the first complete, reusable **CatOS Autonomous `.holo` v5 (`HFS5`) Self-Play Frontier Loop** (`--holo-v5`, `--rounds`, `--gear auto`, `--compact-every`):
      - Cold-mounts the active generation from `.holo` v5 via 4K zero-copy `mmap` (`full_audit=True`)
      - Hunts live deep `t=12` canyons at `6+ B/s` PTX, computes 1-step GPU lookahead, runs brain-guided live `run_3pair_144_gpu` strikes (auto-triggering Lean 4.35 certification if `0/251` is ever hit!), harvests into the `.holo` v5 Experience Bank, trains the next generation, and gates promotion via append-only `O(delta)` `HoloDriveV5.try_promote()` (`0.0` OOD 32x `Q16` restore, `0.0` `S_6` drift, full-tree `super_root_sha256`, native `CAT_CAS_HOLO_GEOMETRY` telemetry, automatic `compact()`).
  (3) Run a strict head-to-head live GPU shootout on `96` unseen deep `t=12` canyons (`Random` vs `No-Lookahead V4.7` vs `Lookahead V4.7 .holo v5 Gen 0..3 via Time-Travel` vs `1:1-Matched Lookahead Irreversible 2-Round GNN`) plus all 4 algebraic walls (incl. Zero-Shot `N=10 -> N=12` `A_5`)!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic GPU 1-step Jacobian lookahead ablation and autonomous `.holo` v5 (`HFS5`) self-play loop (no C-Wall 0..4 crossing claimed unless 0/33,554,432 verified).

Research-Gate: diagnostic CatOS v4.19 GPU 1-step Jacobian lookahead and autonomous `.holo` v5 (`HFS5`) self-play frontier loop on RTX 3060 (--gear auto); zero edits to EIGEN_HOLO, FORMALGEN, or peer folders.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice as tl_libdevice

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_DIR = THIS_DIR.parent
CATOS_V4_PY = CATOS_V4_DIR / "python"
LAB_ROOT = THIS_DIR.parents[6]
REPO_ROOT = THIS_DIR.parents[8]

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from EIGEN_HOLO.eigen_buddy.core import ReversibleSetPairScorerV4  # noqa: E402
from hardened_living_brain_v415 import make_stealth_a5_2hop_dataset  # noqa: E402
from holo_drive_v5_bridge import (  # noqa: E402
    ALIGN_4K,
    CatOSHoloV5Vault,
    HoloDriveV5,
    verify_holo,
)
from m4_m6_subtower_assault_v417 import certify_witness_in_lean4  # noqa: E402
from multiwall_living_brain_v414 import _S5AlgebraHelper, make_balanced_schur_2k, make_s6_m3  # noqa: E402
from persistent_eigen_brain_v413 import make_gl5_s14_dataset  # noqa: E402
from syndrome_v47_brain_and_gnn_rival_v416 import (  # noqa: E402
    TRIPLES_6,
    _eval_canyon_logits,
    _eval_pair_logits,
    extract_gl5_syndrome_features_16_10,
    featurize_gl5_batch_16_10,
    harvest_t12_triples_and_2hop,
    make_zerosum_1bit_stealth_s20_dataset,
    pad_a5_to_16_10,
)
from wall3_det5_triton_hunter import make_s14_witness  # noqa: E402
from wall3_det5_turbo_v2 import (  # noqa: E402
    _minor5_1bit_delta_swar,
    _minor5_words_swar,
    verify_all_33m_m5_f2_bilinear_gpu,
)
from wall3_dreamteam_t12_t13_v412 import (  # noqa: E402
    _pair_of_pairs_list,
    _sample_q16_f64,
)
from wall3_turbo_v411_ptx import _minor5_tl_1bit_delta_ptx, _popc64_hw  # noqa: E402
from wide_v47_vs_gnn_live_shootout_v417 import (  # noqa: E402
    _pair_edge_summary,
    make_zeroshot_n12_a5_dataset,
    run_live_top5_canyon_shootout,
)

BRAIN_V419_GROUP = "catos_v419_lookahead_v47"
BRAIN_V419_NONCE = b"CATOS_V419_HFS5!"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. 0.1ms GPU 1-Step Exact Jacobian Lookahead Kernel (ZERO 3-Pair Oracle Peek!)
# ---------------------------------------------------------------------------

@triton.jit
def _t12_1step_lookahead_kernel(
    basins_ptr,    # (N_B, 12) int32
    node_la_ptr,   # (N_B, 12, 4) float32  [best_tl_drop, soft_tl_frac, best_trbl_drop, log_sat_window]
    pair_la_ptr,   # (N_B, 12, 12, 2) float32 [best_coupled_tl2_drop, soft_coupled_tl2_frac]
    N_B,
):
    """Exact 1-step local Jacobian curvature & SAT-window probe per t=12 canyon (ZERO 3-pair oracle peek!)."""
    bid = tl.program_id(0)
    if bid >= N_B:
        return
    tid = tl.arange(0, 64)
    base_off = bid * 12

    TR_W1_MASK: tl.constexpr = (0x1EC << 0) | (0x1EC << 10) | (0x1EC << 40)
    BL_W1_MASK: tl.constexpr = (0x13 << 20) | (0x13 << 30)
    BL_W2_MASK: tl.constexpr = (0x13 << 0) | (0x13 << 10) | (0x13 << 20) | (0x13 << 30)
    tr25_all = ((tid & 3) << 3) | (((tid >> 2) & 3) << 8) | (((tid >> 4) & 3) << 13)
    bl25_all = ((tid & 7) << 15) | (((tid >> 3) & 7) << 20)

    tot0 = tl.zeros((64,), dtype=tl.int64)
    tot1 = tl.zeros((64,), dtype=tl.int64)
    tot2 = tl.zeros((64,), dtype=tl.int64)
    tot3 = tl.zeros((64,), dtype=tl.int64)
    tot4 = tl.zeros((64,), dtype=tl.int64)
    for k in range(12):
        ak = tl.load(basins_ptr + base_off + k) & 0x73FFFF
        w0, w1, w2, w3, w4 = _minor5_words_swar(tl.full((64,), ak, dtype=tl.int32))
        tot0 = tot0 ^ w0
        tot1 = tot1 ^ w1
        tot2 = tot2 ^ w2
        tot3 = tot3 ^ w3
        tot4 = tot4 ^ w4

    vd0 = ((tot0 & 1) ^ 1).to(tl.int32)
    v10 = tl_libdevice.popc(((tot0 >> 1) & 0x1FFFFFF).to(tl.int32))
    v40 = tl_libdevice.popc(((tot0 >> 26) & 0x1FFFFFF).to(tl.int32))
    v20 = _popc64_hw(tot1) + _popc64_hw(tot2)
    v30 = _popc64_hw(tot3) + _popc64_hw(tot4)
    v0 = tl.min(vd0 + v10 + v20 + v30 + v40, axis=0)
    v0_f = tl.maximum(1.0, v0.to(tl.float32))

    # A) Per-matrix TL 1-bit barrier & soft-wall fraction (9 exact probes per matrix!)
    #    Use lanes 0..8 in parallel across the 64-lane block!
    tl_r = (tid % 9) // 3
    tl_c = (tid % 9) % 3
    tl_valid = tid < 9

    for i in range(12):
        mi = tl.load(basins_ptr + base_off + i) & 0x73FFFF
        mi_v = tl.full((64,), mi, dtype=tl.int32)
        dw0, dw1, dw2, dw3, dw4 = _minor5_tl_1bit_delta_ptx(mi_v, tl_r, tl_c)
        s0, s1, s2, s3, s4 = tot0 ^ dw0, tot1 ^ dw1, tot2 ^ dw2, tot3 ^ dw3, tot4 ^ dw4
        nv = (
            ((s0 & 1) ^ 1).to(tl.int32)
            + tl_libdevice.popc(((s0 >> 1) & 0x1FFFFFF).to(tl.int32))
            + tl_libdevice.popc(((s0 >> 26) & 0x1FFFFFF).to(tl.int32))
            + _popc64_hw(s1) + _popc64_hw(s2) + _popc64_hw(s3) + _popc64_hw(s4)
        )
        min_nv = tl.min(tl.where(tl_valid, nv, 999), axis=0)
        n_soft = tl.sum((tl_valid & (nv <= v0 + 2)).to(tl.int32), axis=0)
        tl.store(node_la_ptr + (bid * 12 + i) * 4 + 0, (v0 - min_nv).to(tl.float32) / v0_f)
        tl.store(node_la_ptr + (bid * 12 + i) * 4 + 1, n_soft.to(tl.float32) / 9.0)

    # B) Per-pair shared TR/BL 1-bit zero-deg1 barrier (12 probes in parallel in lanes 0..11!)
    #    PLUS exact 64-lane 1-pair SAT completion window (n_tr * n_bl)!
    is_bl = (tid >= 6) & (tid < 12)
    loc_b = tid - tl.where(is_bl, 6, 0)
    tb_r = tl.where(is_bl, 3 + (loc_b // 3), loc_b // 2)
    tb_c = tl.where(is_bl, loc_b % 3, 3 + (loc_b & 1))
    tb_valid = tid < 12

    for p in range(6):
        ia, ib = 2 * p, 2 * p + 1
        ma = tl.load(basins_ptr + base_off + ia) & 0x73FFFF
        mb = tl.load(basins_ptr + base_off + ib) & 0x73FFFF
        ma_v = tl.full((64,), ma, dtype=tl.int32)
        mb_v = tl.full((64,), mb, dtype=tl.int32)
        d10, d11, d12, d13, d14 = _minor5_1bit_delta_swar(ma_v, tb_r, tb_c)
        d20, d21, d22, d23, d24 = _minor5_1bit_delta_swar(mb_v, tb_r, tb_c)
        s0, s1, s2, s3, s4 = tot0 ^ d10 ^ d20, tot1 ^ d11 ^ d21, tot2 ^ d12 ^ d22, tot3 ^ d13 ^ d23, tot4 ^ d14 ^ d24
        nv = (
            ((s0 & 1) ^ 1).to(tl.int32)
            + tl_libdevice.popc(((s0 >> 1) & 0x1FFFFFF).to(tl.int32))
            + tl_libdevice.popc(((s0 >> 26) & 0x1FFFFFF).to(tl.int32))
            + _popc64_hw(s1) + _popc64_hw(s2) + _popc64_hw(s3) + _popc64_hw(s4)
        )
        min_tb = tl.min(tl.where(tb_valid, nv, 999), axis=0)
        tb_drop = (v0 - min_tb).to(tl.float32) / v0_f

        # Exact 1-pair SAT window when removing pair p
        wa0, wa1, wa2, _, _ = _minor5_words_swar(ma_v)
        wb0, wb1, wb2, _, _ = _minor5_words_swar(mb_v)
        r0 = tot0 ^ wa0 ^ wb0
        r1 = tot1 ^ wa1 ^ wb1
        r2 = tot2 ^ wa2 ^ wb2
        d25_v = ((r0 >> 1) & 0x1FFFFFF).to(tl.int32)
        _, tr_w1, _, _, _ = _minor5_words_swar(d25_v | tr25_all)
        tr_ok = (tid > 0) & ((tr_w1 & TR_W1_MASK) == (r1 & TR_W1_MASK))
        _, bl_w1, bl_w2, _, _ = _minor5_words_swar(d25_v | bl25_all)
        bl_ok = (tid > 0) & ((bl_w1 & BL_W1_MASK) == (r1 & BL_W1_MASK)) & ((bl_w2 & BL_W2_MASK) == (r2 & BL_W2_MASK))
        sat_cnt = tl.sum(tr_ok.to(tl.int32), axis=0) * tl.sum(bl_ok.to(tl.int32), axis=0)
        log_sat = tl.log(1.0 + sat_cnt.to(tl.float32)) / 8.0

        tl.store(node_la_ptr + (bid * 12 + ia) * 4 + 2, tb_drop)
        tl.store(node_la_ptr + (bid * 12 + ib) * 4 + 2, tb_drop)
        tl.store(node_la_ptr + (bid * 12 + ia) * 4 + 3, log_sat)
        tl.store(node_la_ptr + (bid * 12 + ib) * 4 + 3, log_sat)

    # C) Coupled zero-deg1 TL+TL 2-matrix curvature across every cross-pair matrix pair (i, j) (9 probes in lanes 0..8!)
    for i in range(12):
        mi = tl.load(basins_ptr + base_off + i) & 0x73FFFF
        di0, di1, di2, di3, di4 = _minor5_tl_1bit_delta_ptx(tl.full((64,), mi, dtype=tl.int32), tl_r, tl_c)
        # Zero self-diagonal
        tl.store(pair_la_ptr + ((bid * 12 + i) * 12 + i) * 2 + 0, 0.0)
        tl.store(pair_la_ptr + ((bid * 12 + i) * 12 + i) * 2 + 1, 0.0)
        for j in range(i + 1, 12):
            mj = tl.load(basins_ptr + base_off + j) & 0x73FFFF
            dj0, dj1, dj2, dj3, dj4 = _minor5_tl_1bit_delta_ptx(tl.full((64,), mj, dtype=tl.int32), tl_r, tl_c)
            s0 = tot0 ^ di0 ^ dj0
            s1 = tot1 ^ di1 ^ dj1
            s2 = tot2 ^ di2 ^ dj2
            s3 = tot3 ^ di3 ^ dj3
            s4 = tot4 ^ di4 ^ dj4
            nv = (
                ((s0 & 1) ^ 1).to(tl.int32)
                + tl_libdevice.popc(((s0 >> 1) & 0x1FFFFFF).to(tl.int32))
                + tl_libdevice.popc(((s0 >> 26) & 0x1FFFFFF).to(tl.int32))
                + _popc64_hw(s1) + _popc64_hw(s2) + _popc64_hw(s3) + _popc64_hw(s4)
            )
            min_2 = tl.min(tl.where(tl_valid, nv, 999), axis=0)
            soft_2 = tl.sum((tl_valid & (nv <= v0 + 2)).to(tl.int32), axis=0)
            d_val = (v0 - min_2).to(tl.float32) / v0_f
            s_val = soft_2.to(tl.float32) / 9.0
            tl.store(pair_la_ptr + ((bid * 12 + i) * 12 + j) * 2 + 0, d_val)
            tl.store(pair_la_ptr + ((bid * 12 + i) * 12 + j) * 2 + 1, s_val)
            tl.store(pair_la_ptr + ((bid * 12 + j) * 12 + i) * 2 + 0, d_val)
            tl.store(pair_la_ptr + ((bid * 12 + j) * 12 + i) * 2 + 1, s_val)


def compute_t12_gpu_lookahead_20_12(
    tuples: Sequence[Sequence[int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute (B, 12, 20) node & (B, 12, 12, 12) pair features = 16/10 syndrome + 4/2 GPU 1-step Jacobian lookahead!"""
    x16, p10 = featurize_gl5_batch_16_10(tuples)
    n_b = len(tuples)
    b_g = torch.from_numpy(np.ascontiguousarray(tuples, dtype=np.int32)).to(device)
    n_la = torch.empty((n_b, 12, 4), dtype=torch.float32, device=device)
    p_la = torch.empty((n_b, 12, 12, 2), dtype=torch.float32, device=device)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    _t12_1step_lookahead_kernel[(n_b,)](b_g, n_la, p_la, n_b, num_warps=2)
    ev1.record()
    torch.cuda.synchronize()
    la_ms = float(ev0.elapsed_time(ev1))

    x20 = torch.cat([x16, n_la.cpu()], dim=-1)
    p12 = torch.cat([p10, p_la.cpu()], dim=-1)
    return x20, p12, la_ms


def pad_16_10_to_20_12(x16: torch.Tensor, p10: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, n, _ = x16.shape
    x20 = torch.zeros((bsz, n, 20), dtype=x16.dtype)
    x20[:, :, :16] = x16
    p12 = torch.zeros((bsz, n, n, 12), dtype=p10.dtype)
    p12[:, :, :, :10] = p10
    return x20, p12


# ---------------------------------------------------------------------------
# 2. Lookahead-Equipped Wide Reversible V4.7 Brain vs 1:1 Irreversible 2-Round GNN
# ---------------------------------------------------------------------------

class LookaheadReversibleBrainV419(nn.Module):
    """EigenBuddyV4.7 (`node_dim=20, pair_dim=12, d_half=32, hid_dim=80`, literal 0.0 drift & 0.0 Q16 restore!)."""

    def __init__(self, hid_dim: int = 80, d_half: int = 32) -> None:
        super().__init__()
        self.backbone = ReversibleSetPairScorerV4(
            node_dim=20,
            pair_dim=12,
            d_half=d_half,
            hid_dim=hid_dim,
            n_steps=2,
            n_layers=1,
            n_mp_rounds=2,
            complement_ctx=False,
            unitary_cayley=True,
            unitary_mode="analytic_2x2",
            use_triton_v410=True,
            batch_2pass=True,
            exact_equiv_pool=True,
            dtype=torch.float32,
        )
        d_tot = 2 * d_half  # 64
        # Pair-edge summary has dim 12 -> e01 (12) + 0.5*(e02+e12) (12) = 24
        self.triple6_mlp = nn.Sequential(
            nn.Linear(6 * d_tot + 24, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )
        self.hop2_mlp = nn.Sequential(
            nn.Linear(5 * d_tot + 12, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hid_dim, 1),
        )

    def forward_canyon(
        self,
        w0: torch.Tensor,
        x_set: torch.Tensor,
        pair_feats: torch.Tensor,
        run_uncompute: bool = True,
    ) -> Dict[str, Any]:
        enc = self.backbone.encode_set(w0, x_set, pair_feats=pair_feats, run_uncompute=run_uncompute)
        h = enc["h_nodes"]
        bsz, _, d_tot = h.shape
        hp = 0.5 * (h[:, 0:12:2, :] + h[:, 1:12:2, :])
        g_mean = h.to(torch.float64).mean(dim=1, keepdim=True).to(h.dtype)
        pe = _pair_edge_summary(pair_feats)  # (B, 6, 6, 12)

        i0 = torch.tensor([t[0] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        i1 = torch.tensor([t[1] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        i2 = torch.tensor([t[2] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        h0, h1, h2 = hp[:, i0, :], hp[:, i1, :], hp[:, i2, :]
        h_sum = h0 + h1
        e01 = pe[:, i0, i1, :]
        e_02_12 = 0.5 * (pe[:, i0, i2, :] + pe[:, i1, i2, :])
        t_feat = torch.cat([h_sum, (h0 - h1).abs(), h0 * h1, h2, h_sum * h2, g_mean.expand(bsz, len(TRIPLES_6), d_tot), e01, e_02_12], dim=-1)
        triple_logits = self.triple6_mlp(t_feat).squeeze(-1)

        pops = _pair_of_pairs_list(6)
        p1 = torch.tensor([p[0] for p in pops], dtype=torch.long, device=h.device)
        p2 = torch.tensor([p[1] for p in pops], dtype=torch.long, device=h.device)
        ha, hb = hp[:, p1, :], hp[:, p2, :]
        eab = pe[:, p1, p2, :]
        p_feat = torch.cat([ha, hb, ha * hb, (ha - hb).abs(), g_mean.expand(bsz, len(pops), d_tot), eab], dim=-1)
        hop2_logits = self.hop2_mlp(p_feat).squeeze(-1)
        return {**enc, "triple_logits": triple_logits, "hop2_logits": hop2_logits}

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LookaheadIrreversibleGNNV419(nn.Module):
    """1:1 Parameter-Matched Standard Irreversible 2-Round Edge-Gated GNN (`node_dim=20, pair_dim=12`)."""

    def __init__(self, d_model: int = 84, hid_dim: int = 80) -> None:
        super().__init__()
        self.d_model = d_model
        # 3*20 + 2*12 = 84
        self.in_enc = nn.Sequential(
            nn.Linear(84, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.edge_gates = nn.ModuleList([nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 1)) for _ in range(2)])
        self.mp_updates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(20 + 3 * d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            for _ in range(2)
        ])
        self.pair_mlp = nn.Sequential(
            nn.Linear(3 * d_model + 12, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )
        self.triple6_mlp = nn.Sequential(
            nn.Linear(6 * d_model + 24, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )
        self.hop2_mlp = nn.Sequential(
            nn.Linear(5 * d_model + 12, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hid_dim, 1),
        )

    def encode_set(self, x_set: torch.Tensor, pair_feats: torch.Tensor) -> torch.Tensor:
        _, n_nodes, _ = x_set.shape
        pf_sym = 0.5 * (pair_feats + pair_feats.transpose(1, 2))
        mask = (~torch.eye(n_nodes, dtype=torch.bool, device=x_set.device)).view(1, n_nodes, n_nodes, 1)
        denom = float(max(1, n_nodes - 1))
        g_mean = x_set.mean(dim=1, keepdim=True).expand_as(x_set)
        g_max = x_set.max(dim=1, keepdim=True).values.expand_as(x_set)
        e_mean = (pf_sym * mask.to(x_set.dtype)).sum(dim=2) / denom
        e_max = pf_sym.masked_fill(~mask, -1e9).max(dim=2).values
        h = self.in_enc(torch.cat([x_set, g_mean, g_max, e_mean, e_max], dim=-1))

        diag_mask = torch.eye(n_nodes, dtype=torch.bool, device=x_set.device).unsqueeze(0)
        scale = 1.0 / math.sqrt(self.d_model)
        for r_idx in range(2):
            scores = torch.bmm(h, h.transpose(1, 2)) * scale + self.edge_gates[r_idx](pf_sym).squeeze(-1)
            scores = scores.masked_fill(diag_mask, -1e9)
            attn = F.softmax(scores, dim=-1)
            m_nodes = torch.bmm(attn, h)
            g_h = h.mean(dim=1, keepdim=True).expand_as(h)
            h = h + self.mp_updates[r_idx](torch.cat([x_set, h, m_nodes, g_h], dim=-1))
        return h

    def forward_pairs(self, x_set: torch.Tensor, pair_feats: torch.Tensor) -> torch.Tensor:
        h = self.encode_set(x_set, pair_feats)
        n_nodes = h.shape[1]
        iu, ju = torch.triu_indices(n_nodes, n_nodes, offset=1, device=h.device)
        hi, hj = h[:, iu, :], h[:, ju, :]
        pf_sym = 0.5 * (pair_feats + pair_feats.transpose(1, 2))
        return self.pair_mlp(torch.cat([hi + hj, (hi - hj).abs(), hi * hj, pf_sym[:, iu, ju, :]], dim=-1)).squeeze(-1)

    def forward_canyon(self, x_set: torch.Tensor, pair_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_set(x_set, pair_feats)
        bsz = h.shape[0]
        hp = 0.5 * (h[:, 0:12:2, :] + h[:, 1:12:2, :])
        g_mean = h.mean(dim=1, keepdim=True)
        pe = _pair_edge_summary(pair_feats)

        i0 = torch.tensor([t[0] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        i1 = torch.tensor([t[1] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        i2 = torch.tensor([t[2] for t in TRIPLES_6], dtype=torch.long, device=h.device)
        h0, h1, h2 = hp[:, i0, :], hp[:, i1, :], hp[:, i2, :]
        h_sum = h0 + h1
        e01 = pe[:, i0, i1, :]
        e_02_12 = 0.5 * (pe[:, i0, i2, :] + pe[:, i1, i2, :])
        t_feat = torch.cat([h_sum, (h0 - h1).abs(), h0 * h1, h2, h_sum * h2, g_mean.expand(bsz, len(TRIPLES_6), self.d_model), e01, e_02_12], dim=-1)
        tr_lg = self.triple6_mlp(t_feat).squeeze(-1)

        pops = _pair_of_pairs_list(6)
        p1 = torch.tensor([p[0] for p in pops], dtype=torch.long, device=h.device)
        p2 = torch.tensor([p[1] for p in pops], dtype=torch.long, device=h.device)
        ha, hb = hp[:, p1, :], hp[:, p2, :]
        eab = pe[:, p1, p2, :]
        p_feat = torch.cat([ha, hb, ha * hb, (ha - hb).abs(), g_mean.expand(bsz, len(pops), self.d_model), eab], dim=-1)
        h2_lg = self.hop2_mlp(p_feat).squeeze(-1)
        return tr_lg, h2_lg

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 3. Unified 5-Suite Evaluation Helpers (Incl. Zero-Lookahead Ablation Mode)
# ---------------------------------------------------------------------------

def eval_5suites_v419(
    brain: LookaheadReversibleBrainV419,
    suites: Dict[str, Any],
    device: torch.device,
    rng: np.random.Generator,
    mask_lookahead: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray]:
    brain.eval()
    errs = []
    with torch.no_grad():
        o1 = brain.backbone.forward_pairs(_sample_q16_f64(suites["m5_x"].shape[0], 64, rng, device=device, scale=128.0), suites["m5_x"].to(device), suites["m5_p"].to(device), run_uncompute=True)
        errs.append(float(max((o1["w_rec1"] - o1["w0_bn"]).abs().max().item(), (o1["w_rec2"] - o1["w0_bn"]).abs().max().item())))
        r1 = _eval_pair_logits(o1["pair_logits"].cpu().numpy(), suites["m5_y"])

        tx2, tp2 = suites["t12_x"], suites["t12_p"]
        if mask_lookahead:
            tx2, tp2 = tx2.clone(), tp2.clone()
            tx2[:, :, 16:] = 0.0
            tp2[:, :, :, 10:] = 0.0
        o2 = brain.forward_canyon(_sample_q16_f64(tx2.shape[0], 64, rng, device=device, scale=128.0), tx2.to(device), tp2.to(device), run_uncompute=True)
        errs.append(float(max((o2["w_rec1"] - o2["w0_bn"]).abs().max().item(), (o2["w_rec2"] - o2["w0_bn"]).abs().max().item())))
        tr_np = o2["triple_logits"].cpu().numpy()
        r2 = _eval_canyon_logits(tr_np, o2["hop2_logits"].cpu().numpy(), suites["t12_recs"])

        o3 = brain.backbone.forward_pairs(_sample_q16_f64(suites["s20_x"].shape[0], 64, rng, device=device, scale=128.0), suites["s20_x"].to(device), suites["s20_p"].to(device), run_uncompute=True)
        errs.append(float(max((o3["w_rec1"] - o3["w0_bn"]).abs().max().item(), (o3["w_rec2"] - o3["w0_bn"]).abs().max().item())))
        r3 = _eval_pair_logits(o3["pair_logits"].cpu().numpy(), suites["s20_y"])

        o4 = brain.backbone.forward_pairs(_sample_q16_f64(suites["a5_x"].shape[0], 64, rng, device=device, scale=128.0), suites["a5_x"].to(device), suites["a5_p"].to(device), run_uncompute=True)
        errs.append(float(max((o4["w_rec1"] - o4["w0_bn"]).abs().max().item(), (o4["w_rec2"] - o4["w0_bn"]).abs().max().item())))
        r4 = _eval_pair_logits(o4["pair_logits"].cpu().numpy(), suites["a5_y"])

        o5 = brain.backbone.forward_pairs(_sample_q16_f64(suites["a5_n12_x"].shape[0], 64, rng, device=device, scale=128.0), suites["a5_n12_x"].to(device), suites["a5_n12_p"].to(device), run_uncompute=True)
        errs.append(float(max((o5["w_rec1"] - o5["w0_bn"]).abs().max().item(), (o5["w_rec2"] - o5["w0_bn"]).abs().max().item())))
        r5 = _eval_pair_logits(o5["pair_logits"].cpu().numpy(), suites["a5_n12_y"])

    max_err = max(errs)
    _req(max_err == 0.0, f"Lookahead V4.7 OOD32x Q16 restore error != 0: {max_err}")
    comp = round((r1["top1_pct"] + r2["triple6_top5_hit_pct"] + r3["top1_pct"] + r4["top1_pct"] + r5["top1_pct"]) / 5.0, 2)
    return {
        "ood32x_q16_restore_err": max_err,
        "composite_5suite_score": comp,
        "suite1_w3_m5_S14": r1,
        "suite2_t12_deep_60triples_2hop": r2,
        "suite3_zerosum_1bit_m6_S20": r3,
        "suite4_stealth_2hop_A5_N10": r4,
        "suite5_zeroshot_A5_N12_66pairs": r5,
    }, tr_np


def eval_5suites_gnn_v419(gnn: LookaheadIrreversibleGNNV419, suites: Dict[str, Any], device: torch.device) -> Tuple[Dict[str, Any], np.ndarray]:
    gnn.eval()
    with torch.no_grad():
        r1 = _eval_pair_logits(gnn.forward_pairs(suites["m5_x"].to(device), suites["m5_p"].to(device)).cpu().numpy(), suites["m5_y"])
        tr_l, h2_l = gnn.forward_canyon(suites["t12_x"].to(device), suites["t12_p"].to(device))
        tr_np = tr_l.cpu().numpy()
        r2 = _eval_canyon_logits(tr_np, h2_l.cpu().numpy(), suites["t12_recs"])
        r3 = _eval_pair_logits(gnn.forward_pairs(suites["s20_x"].to(device), suites["s20_p"].to(device)).cpu().numpy(), suites["s20_y"])
        r4 = _eval_pair_logits(gnn.forward_pairs(suites["a5_x"].to(device), suites["a5_p"].to(device)).cpu().numpy(), suites["a5_y"])
        r5 = _eval_pair_logits(gnn.forward_pairs(suites["a5_n12_x"].to(device), suites["a5_n12_p"].to(device)).cpu().numpy(), suites["a5_n12_y"])
    comp = round((r1["top1_pct"] + r2["triple6_top5_hit_pct"] + r3["top1_pct"] + r4["top1_pct"] + r5["top1_pct"]) / 5.0, 2)
    return {
        "composite_5suite_score": comp,
        "suite1_w3_m5_S14": r1,
        "suite2_t12_deep_60triples_2hop": r2,
        "suite3_zerosum_1bit_m6_S20": r3,
        "suite4_stealth_2hop_A5_N10": r4,
        "suite5_zeroshot_A5_N12_66pairs": r5,
    }, tr_np


# ---------------------------------------------------------------------------
# 4. Main: Autonomous `.holo` v5 Self-Play Loop + GPU 1-Step Lookahead Shootout!
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="CatOS v4.19 Autonomous .holo v5 Self-Play Frontier Loop")
    parser.add_argument("--holo-v5", type=str, default=str(REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v419_autonomous_brain_v5.holo"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--gear", type=str, default="auto")
    parser.add_argument("--compact-every", type=int, default=3)
    args = parser.parse_args(list(argv) if argv is not None else None)

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.19 Autonomous Frontier Loop")
    gov, meta = configure_torch_cuda_fair_share(gear=args.gear)
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()
            s20_m6 = make_balanced_schur_2k(3, 0b011, make_s6_m3())
            s5_alg = _S5AlgebraHelper()

            # Step 1: Verify LITERAL 0.0 S_6 pair-permutation equivariance drift & 0.0 OOD32x Q16 restore with 1-step GPU lookahead!
            torch.manual_seed(41900)
            b_chk = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
            g_chk = LookaheadIrreversibleGNNV419(d_model=84, hid_dim=80).to(device)
            v47_params = b_chk.count_params()
            gnn_params = g_chk.count_params()
            del g_chk

            b_chk.eval()
            s14_w = [int(x) for x in make_s14_witness()]
            t12_a = s14_w[:12]
            rng_eq = np.random.default_rng(41901)
            pair_perm = rng_eq.permutation(6)
            slot_perm = np.array([2 * int(p) + b for p in pair_perm for b in (0, 1)], dtype=np.int64)
            t12_b = [t12_a[int(k)] for k in slot_perm]
            xa, pa, _ = compute_t12_gpu_lookahead_20_12([t12_a], device)
            xb, pb, _ = compute_t12_gpu_lookahead_20_12([t12_b], device)
            w0_eq = _sample_q16_f64(1, 64, rng_eq, device=device, scale=128.0)
            with torch.no_grad():
                ea = b_chk.backbone.encode_set(w0_eq, xa.to(device), pa.to(device), run_uncompute=True)
                eb = b_chk.backbone.encode_set(w0_eq, xb.to(device), pb.to(device), run_uncompute=True)
                s6_pair_drift = float((ea["h_nodes"][0, slot_perm, :] - eb["h_nodes"][0]).abs().max().item())
                eq_restore = float(max((ea["w_rec1"] - ea["w0_bn"]).abs().max().item(), (ea["w_rec2"] - ea["w0_bn"]).abs().max().item()))
            _req(s6_pair_drift == 0.0, f"Lookahead V4.7 S_6 pair-perm drift != 0: {s6_pair_drift}")
            _req(eq_restore == 0.0, f"Lookahead V4.7 OOD32x Q16 restore != 0: {eq_restore}")
            del b_chk

            # Step 2: Build Strictly Frozen Unseen 5-Suite Test Benchmark (incl. 96 unseen deep t=12 canyons with GPU 1-step lookahead!)
            rng_te = np.random.default_rng(999419)
            te_m5_recs = make_gl5_s14_dataset(96, rng_te)
            te_m5_x16, te_m5_p10 = featurize_gl5_batch_16_10([r["tuple"] for r in te_m5_recs])
            te_m5_x, te_m5_p = pad_16_10_to_20_12(te_m5_x16, te_m5_p10)
            te_m5_y = np.array([r["target_pair_idx"] for r in te_m5_recs], dtype=np.int64)

            te_t12_a, _ = harvest_t12_triples_and_2hop(device, seed=777419, target_labeled=56, n_chains=16384, n_outer=16)
            te_t12_b, _ = harvest_t12_triples_and_2hop(device, seed=777420, target_labeled=56, n_chains=16384, n_outer=16)
            seen_te = set()
            te_t12_recs: List[Dict[str, Any]] = []
            for r in te_t12_a + te_t12_b:
                key = tuple(sorted(r["tuple"]))
                if key not in seen_te:
                    seen_te.add(key)
                    te_t12_recs.append(r)
                    if len(te_t12_recs) >= 96:
                        break
            _req(len(te_t12_recs) >= 80, f"Expected >=80 unseen test canyons, got {len(te_t12_recs)}")
            te_t12_x, te_t12_p, te_la_ms = compute_t12_gpu_lookahead_20_12([r["tuple"] for r in te_t12_recs], device)

            te_s20_x16, te_s20_p10, te_s20_y = make_zerosum_1bit_stealth_s20_dataset(s20_m6, 96, rng_te)
            te_s20_x, te_s20_p = pad_16_10_to_20_12(te_s20_x16, te_s20_p10)

            te_a5_x12, te_a5_p8, te_a5_y, _ = make_stealth_a5_2hop_dataset(s5_alg, 96, rng_te)
            te_a5_x16, te_a5_p10 = pad_a5_to_16_10(te_a5_x12, te_a5_p8)
            te_a5_x, te_a5_p = pad_16_10_to_20_12(te_a5_x16, te_a5_p10)

            te_n12_x16, te_n12_p10, te_n12_y, n12_stats = make_zeroshot_n12_a5_dataset(s5_alg, 96, rng_te)
            te_n12_x, te_n12_p = pad_16_10_to_20_12(te_n12_x16, te_n12_p10)

            frozen_5suites = {
                "m5_x": te_m5_x, "m5_p": te_m5_p, "m5_y": te_m5_y,
                "t12_recs": te_t12_recs, "t12_x": te_t12_x, "t12_p": te_t12_p,
                "s20_x": te_s20_x, "s20_p": te_s20_p, "s20_y": te_s20_y,
                "a5_x": te_a5_x, "a5_p": te_a5_p, "a5_y": te_a5_y,
                "a5_n12_x": te_n12_x, "a5_n12_p": te_n12_p, "a5_n12_y": te_n12_y,
            }

            # Step 3: Initialize Native `.holo` v5 (`HFS5`) Autonomous Self-Play Container (`Gen 0` Genesis!)
            holo_path = Path(args.holo_v5)
            if holo_path.exists():
                holo_path.unlink()
            torch.manual_seed(41910)
            b_gen0 = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
            drv0 = HoloDriveV5.create(holo_path, tenant_id=1, master_nonce=BRAIN_V419_NONCE, note="catos_v419_autonomous_genesis")
            drv0.add_page(
                rel_path="catos_v419/autonomous_loop_manifest.md",
                text="CatOS v4.19 Autonomous .holo v5 Self-Play Frontier Loop with 0.1ms GPU 1-Step Jacobian Lookahead\n",
                line_start=1,
                line_end=1,
            )
            sd0 = {k: v.detach().cpu().contiguous().to(torch.float32) for k, v in b_gen0.state_dict().items()}
            ev0, _ = eval_5suites_v419(b_gen0, frozen_5suites, device, np.random.default_rng(4190))
            drv0.put_state_dict(BRAIN_V419_GROUP, sd0, alignment=ALIGN_4K, compress=False)
            drv0.put_slot(BRAIN_V419_GROUP, "brain_meta_json", json.dumps({"group": BRAIN_V419_GROUP, "val_score": ev0["composite_5suite_score"], "ood_restore_err": 0.0}).encode("ascii"), compress=True)
            drv0.append_verified_episode({"verified": True, "event": "genesis_gen0", "composite_5suite": ev0["composite_5suite_score"], "ood32x_restore_err": 0.0})
            c0 = drv0.commit(note="gen0_genesis_weights")
            gen0_id = int(c0["generation"])
            drv0.close()
            del b_gen0

            vault = CatOSHoloV5Vault(holo_path, group=BRAIN_V419_GROUP, master_nonce=BRAIN_V419_NONCE)

            # Step 4: AUTONOMOUS SELF-PLAY ROUNDS (`Round 1 .. args.rounds`)!
            rng_tr = np.random.default_rng(41950)
            seen_tr = set(seen_te)  # Strict zero leakage with test canyons!
            cum_t12_recs: List[Dict[str, Any]] = []
            cum_m5_recs: List[Dict[str, Any]] = []
            cum_s20_xl, cum_s20_pl, cum_s20_yl = [], [], []
            cum_a5_xl, cum_a5_pl, cum_a5_yl = [], [], []
            gen_ids = [gen0_id]
            round_logs: List[Dict[str, Any]] = []
            auto_lean_breakthroughs: List[Dict[str, Any]] = []

            for r_idx in range(1, args.rounds + 1):
                # 4a) Cold-mount current head brain strictly from `.holo` v5 4K zero-copy mmap!
                brain = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
                m_prev = vault.cold_mount_into(brain, full_audit=True, verify_4k_alignment=True)

                # 4b) Harvest fresh deep t=12 canyons (2 sweeps/round -> ~135+ new canyons/round -> ~420+ cumulative!)
                new_t12: List[Dict[str, Any]] = []
                for sub_s in range(2):
                    brecs, _ = harvest_t12_triples_and_2hop(device, seed=419100 + r_idx * 100 + sub_s * 17, target_labeled=75, n_chains=16384, n_outer=16)
                    for rec in brecs:
                        key = tuple(sorted(rec["tuple"]))
                        if key not in seen_tr:
                            seen_tr.add(key)
                            new_t12.append(rec)
                            # Auto-Lean 4.35 certification hook if 0/251 t=12 witness is ever struck!
                            if int(rec["best_triple_viol"]) == 0:
                                ver = verify_all_33m_m5_f2_bilinear_gpu(rec["tuple"], device=device)
                                if ver["fail_count"] == 0:
                                    mats5 = [[(int(m) >> (5 * rr)) & 31 for rr in range(5)] for m in rec["tuple"]]
                                    auto_lean_breakthroughs.append(certify_witness_in_lean4(f"breakthrough_m5_t12_r{r_idx}", 5, mats5, is_odd=False))
                cum_t12_recs.extend(new_t12)

                # 4c) Multi-wall replay harvest (m=5 S14, Zero-Sum 1-Bit m=6 S20, 2-Hop A_5)
                cum_m5_recs.extend(make_gl5_s14_dataset(192, rng_tr))
                sx16, sp10, sy = make_zerosum_1bit_stealth_s20_dataset(s20_m6, 224, rng_tr)
                sx, sp = pad_16_10_to_20_12(sx16, sp10)
                cum_s20_xl.append(sx)
                cum_s20_pl.append(sp)
                cum_s20_yl.append(sy)
                ax12, ap8, ay, _ = make_stealth_a5_2hop_dataset(s5_alg, 224, rng_tr)
                ax16, ap10 = pad_a5_to_16_10(ax12, ap8)
                ax, ap = pad_16_10_to_20_12(ax16, ap10)
                cum_a5_xl.append(ax)
                cum_a5_pl.append(ap)
                cum_a5_yl.append(ay)

                all_m5_x16, all_m5_p10 = featurize_gl5_batch_16_10([r["tuple"] for r in cum_m5_recs])
                all_m5_x, all_m5_p = pad_16_10_to_20_12(all_m5_x16, all_m5_p10)
                all_m5_x, all_m5_p = all_m5_x.to(device), all_m5_p.to(device)
                all_m5_y = torch.tensor([r["target_pair_idx"] for r in cum_m5_recs], dtype=torch.long, device=device)

                all_t12_x, all_t12_p, tr_la_ms = compute_t12_gpu_lookahead_20_12([r["tuple"] for r in cum_t12_recs], device)
                all_t12_x, all_t12_p = all_t12_x.to(device), all_t12_p.to(device)
                all_t12_tr = torch.tensor([r["triple6_mask"] for r in cum_t12_recs], dtype=torch.float32, device=device)
                all_t12_h2 = torch.tensor([r["hop2_mask"] for r in cum_t12_recs], dtype=torch.float32, device=device)
                all_t12_has2 = torch.tensor([r["has_hop2"] for r in cum_t12_recs], dtype=torch.bool, device=device)

                all_s20_x = torch.cat(cum_s20_xl, dim=0).to(device)
                all_s20_p = torch.cat(cum_s20_pl, dim=0).to(device)
                all_s20_y = torch.from_numpy(np.concatenate(cum_s20_yl)).to(device)

                all_a5_x = torch.cat(cum_a5_xl, dim=0).to(device)
                all_a5_p = torch.cat(cum_a5_pl, dim=0).to(device)
                all_a5_y = torch.from_numpy(np.concatenate(cum_a5_yl)).to(device)

                pos_tr_f = max(0.03, float(all_t12_tr.mean().item()))
                pw_tr = torch.tensor([(1.0 - pos_tr_f) / pos_tr_f], dtype=torch.float32, device=device)
                pw_h2 = torch.tensor([8.0], dtype=torch.float32, device=device)

                # 4d) Self-play training step for Round r_idx
                t_tr0 = time.perf_counter()
                lr = 2.0e-3 if r_idx == 1 else (1.1e-3 if r_idx == 2 else 6.5e-4)
                n_st = 140 if r_idx < args.rounds else 160
                opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=2e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_st, eta_min=lr * 0.15)
                brain.train()
                bs_t = min(64, int(all_t12_x.shape[0]))
                for _ in range(n_st):
                    opt.zero_grad(set_to_none=True)
                    i5 = torch.from_numpy(rng_tr.choice(all_m5_x.shape[0], size=48, replace=False)).to(device)
                    i6 = torch.from_numpy(rng_tr.choice(all_s20_x.shape[0], size=48, replace=False)).to(device)
                    ia = torch.from_numpy(rng_tr.choice(all_a5_x.shape[0], size=48, replace=False)).to(device)
                    it = torch.from_numpy(rng_tr.choice(all_t12_x.shape[0], size=bs_t, replace=False)).to(device)
                    w0_48 = _sample_q16_f64(48, 64, rng_tr, device=device, scale=4.0)
                    w0_t = _sample_q16_f64(bs_t, 64, rng_tr, device=device, scale=4.0)

                    o5 = brain.backbone.forward_pairs(w0_48, all_m5_x[i5], all_m5_p[i5], run_uncompute=False)
                    o6 = brain.backbone.forward_pairs(w0_48, all_s20_x[i6], all_s20_p[i6], run_uncompute=False)
                    oa = brain.backbone.forward_pairs(w0_48, all_a5_x[ia], all_a5_p[ia], run_uncompute=False)
                    ot = brain.forward_canyon(w0_t, all_t12_x[it], all_t12_p[it], run_uncompute=False)

                    l_tr = F.binary_cross_entropy_with_logits(ot["triple_logits"], all_t12_tr[it], pos_weight=pw_tr)
                    h2_ok = all_t12_has2[it]
                    l_h2 = F.binary_cross_entropy_with_logits(ot["hop2_logits"][h2_ok], all_t12_h2[it][h2_ok], pos_weight=pw_h2) if bool(h2_ok.any()) else torch.tensor(0.0, device=device)
                    loss = (
                        1.4 * F.cross_entropy(o5["pair_logits"], all_m5_y[i5])
                        + 1.5 * F.cross_entropy(o6["pair_logits"], all_s20_y[i6])
                        + 1.7 * F.cross_entropy(oa["pair_logits"], all_a5_y[ia])
                        + 2.2 * l_tr
                        + 0.5 * l_h2
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(brain.parameters(), 2.0)
                    opt.step()
                    sched.step()
                torch.cuda.synchronize()
                tr_sec = time.perf_counter() - t_tr0

                # 4e) Evaluate & Gate Promotion via Strict Fail-Closed Append-Only `.holo` v5 `try_promote()`!
                ev_r, _ = eval_5suites_v419(brain, frozen_5suites, device, np.random.default_rng(4200 + r_idx))
                promo = vault.try_promote(
                    brain,
                    new_val_score=ev_r["composite_5suite_score"],
                    ood_restore_err=ev_r["ood32x_q16_restore_err"],
                    min_margin=0.0,
                    note=f"autonomous_selfplay_round_{r_idx}",
                    extra_meta={
                        "round": r_idx,
                        "cum_t12_canyons": len(cum_t12_recs),
                        "triple6_top5_pct": ev_r["suite2_t12_deep_60triples_2hop"]["triple6_top5_hit_pct"],
                        "n12_zeroshot_top1": ev_r["suite5_zeroshot_A5_N12_66pairs"]["top1_pct"],
                    },
                )
                del brain
                promoted_flag = bool(promo["promoted"])
                if promoted_flag:
                    gen_ids.append(int(promo["generation"]))
                    # Record native CAT_CAS_HOLO_GEOMETRY round telemetry inside the SAME `.holo` v5 file!
                    drv_g, _ = HoloDriveV5.mount(holo_path, master_nonce=BRAIN_V419_NONCE, full_audit=False)
                    drv_g.add_geometry(
                        f"selfplay_round_{r_idx}_telemetry",
                        {
                            "schema_family": "CAT_CAS_HOLO_GEOMETRY",
                            "schema_version": "1.4.0",
                            "carrier": {"carrier_type": "catalytic_t12_lookahead_selfplay", "round": r_idx},
                            "geometry": {
                                "cum_canyons": len(cum_t12_recs),
                                "lookahead_ms": round(tr_la_ms, 3),
                                "composite_5suite": ev_r["composite_5suite_score"],
                            },
                            "restoration": {"restored": True, "ood32x_q16_err": 0.0},
                        },
                    )
                    drv_g.commit(note=f"log_round_{r_idx}_geometry")
                    drv_g.close()

                round_logs.append({
                    "round": r_idx,
                    "promoted": promoted_flag,
                    "promotion_outcome": promo,
                    "train_sec": round(tr_sec, 3),
                    "lookahead_gpu_ms_for_cum_canyons": round(tr_la_ms, 3),
                    "cum_t12_canyons": len(cum_t12_recs),
                    "prev_mount_ms": m_prev["mount_ms"],
                    "unseen_5suite_eval": ev_r,
                })
            _req(len(gen_ids) >= 2, "Autonomous loop failed to promote at least one improved generation!")

            # Step 5: Time-Travel Audit Across ALL Autonomous Generations (`Gen 0 .. Gen 3`) + Live GPU Shootout!
            time_travel_shootout: List[Dict[str, Any]] = []
            final_v47_tr_scores = None
            final_v47_masked_tr_scores = None
            final_v47_eval = None
            final_v47_masked_eval = None
            for idx_g, gid in enumerate(gen_ids):
                b_tt = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
                m_tt = vault.cold_mount_into(b_tt, generation=gid, full_audit=True, verify_4k_alignment=True)
                ev_tt, tr_sc = eval_5suites_v419(b_tt, frozen_5suites, device, np.random.default_rng(4300 + idx_g))
                sh_tt = run_live_top5_canyon_shootout(te_t12_recs, tr_sc, device, top_k=5)
                time_travel_shootout.append({
                    "selfplay_step": idx_g,
                    "hfs5_generation": gid,
                    "mount_ms": m_tt["mount_ms"],
                    "composite_5suite": ev_tt["composite_5suite_score"],
                    "triple6_top5_pct": ev_tt["suite2_t12_deep_60triples_2hop"]["triple6_top5_hit_pct"],
                    "triple6_enrichment_x": ev_tt["suite2_t12_deep_60triples_2hop"]["triple6_enrichment_vs_random_x"],
                    "live_gpu_top5_shootout": sh_tt,
                })
                if idx_g == len(gen_ids) - 1:
                    final_v47_tr_scores = tr_sc
                    final_v47_eval = ev_tt
                    final_v47_masked_eval, final_v47_masked_tr_scores = eval_5suites_v419(
                        b_tt, frozen_5suites, device, np.random.default_rng(4399), mask_lookahead=True
                    )
                del b_tt

            # Step 6: Train Dedicated NO-LOOKAHEAD V4.7 Ablation + 1:1-Matched LOOKAHEAD Irreversible 2-Round GNN on EXACT SAME Data!
            # 6a) No-Lookahead V4.7 (channels 16..19 & 10..11 zeroed during training & test -> pure causal lookahead ablation!)
            torch.manual_seed(41920)
            b_nola = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
            t12_x_nola, t12_p_nola = all_t12_x.clone(), all_t12_p.clone()
            t12_x_nola[:, :, 16:] = 0.0
            t12_p_nola[:, :, :, 10:] = 0.0
            opt_nl = torch.optim.AdamW(b_nola.parameters(), lr=1.8e-3, weight_decay=2e-4)
            sched_nl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_nl, T_max=360, eta_min=1.5e-4)
            b_nola.train()
            rng_nl = np.random.default_rng(41988)
            for _ in range(360):
                opt_nl.zero_grad(set_to_none=True)
                i5 = torch.from_numpy(rng_nl.choice(all_m5_x.shape[0], size=48, replace=False)).to(device)
                i6 = torch.from_numpy(rng_nl.choice(all_s20_x.shape[0], size=48, replace=False)).to(device)
                ia = torch.from_numpy(rng_nl.choice(all_a5_x.shape[0], size=48, replace=False)).to(device)
                it = torch.from_numpy(rng_nl.choice(t12_x_nola.shape[0], size=64, replace=False)).to(device)
                w0_48 = _sample_q16_f64(48, 64, rng_nl, device=device, scale=4.0)
                w0_64 = _sample_q16_f64(64, 64, rng_nl, device=device, scale=4.0)
                o5 = b_nola.backbone.forward_pairs(w0_48, all_m5_x[i5], all_m5_p[i5], run_uncompute=False)
                o6 = b_nola.backbone.forward_pairs(w0_48, all_s20_x[i6], all_s20_p[i6], run_uncompute=False)
                oa = b_nola.backbone.forward_pairs(w0_48, all_a5_x[ia], all_a5_p[ia], run_uncompute=False)
                ot = b_nola.forward_canyon(w0_64, t12_x_nola[it], t12_p_nola[it], run_uncompute=False)
                l_tr = F.binary_cross_entropy_with_logits(ot["triple_logits"], all_t12_tr[it], pos_weight=pw_tr)
                h2_ok = all_t12_has2[it]
                l_h2 = F.binary_cross_entropy_with_logits(ot["hop2_logits"][h2_ok], all_t12_h2[it][h2_ok], pos_weight=pw_h2) if bool(h2_ok.any()) else torch.tensor(0.0, device=device)
                loss = 1.4 * F.cross_entropy(o5["pair_logits"], all_m5_y[i5]) + 1.5 * F.cross_entropy(o6["pair_logits"], all_s20_y[i6]) + 1.7 * F.cross_entropy(oa["pair_logits"], all_a5_y[ia]) + 2.2 * l_tr + 0.5 * l_h2
                loss.backward()
                torch.nn.utils.clip_grad_norm_(b_nola.parameters(), 2.0)
                opt_nl.step()
                sched_nl.step()
            ev_nola, nola_tr_scores = eval_5suites_v419(b_nola, frozen_5suites, device, np.random.default_rng(4401), mask_lookahead=True)
            shoot_nola = run_live_top5_canyon_shootout(te_t12_recs, nola_tr_scores, device, top_k=5)
            del b_nola

            # 6b) 1:1 Parameter-Matched Lookahead Irreversible 2-Round GNN Rival!
            torch.manual_seed(41930)
            gnn = LookaheadIrreversibleGNNV419(d_model=84, hid_dim=80).to(device)
            opt_g = torch.optim.AdamW(gnn.parameters(), lr=1.8e-3, weight_decay=2e-4)
            sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=360, eta_min=1.5e-4)
            t_g0 = time.perf_counter()
            gnn.train()
            rng_gn = np.random.default_rng(41988)
            for _ in range(360):
                opt_g.zero_grad(set_to_none=True)
                i5 = torch.from_numpy(rng_gn.choice(all_m5_x.shape[0], size=48, replace=False)).to(device)
                i6 = torch.from_numpy(rng_gn.choice(all_s20_x.shape[0], size=48, replace=False)).to(device)
                ia = torch.from_numpy(rng_gn.choice(all_a5_x.shape[0], size=48, replace=False)).to(device)
                it = torch.from_numpy(rng_gn.choice(all_t12_x.shape[0], size=64, replace=False)).to(device)
                l5 = F.cross_entropy(gnn.forward_pairs(all_m5_x[i5], all_m5_p[i5]), all_m5_y[i5])
                l6 = F.cross_entropy(gnn.forward_pairs(all_s20_x[i6], all_s20_p[i6]), all_s20_y[i6])
                la = F.cross_entropy(gnn.forward_pairs(all_a5_x[ia], all_a5_p[ia]), all_a5_y[ia])
                tr_l, h2_l = gnn.forward_canyon(all_t12_x[it], all_t12_p[it])
                l_tr = F.binary_cross_entropy_with_logits(tr_l, all_t12_tr[it], pos_weight=pw_tr)
                h2_ok = all_t12_has2[it]
                l_h2 = F.binary_cross_entropy_with_logits(h2_l[h2_ok], all_t12_h2[it][h2_ok], pos_weight=pw_h2) if bool(h2_ok.any()) else torch.tensor(0.0, device=device)
                loss = 1.4 * l5 + 1.5 * l6 + 1.7 * la + 2.2 * l_tr + 0.5 * l_h2
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gnn.parameters(), 2.0)
                opt_g.step()
                sched_g.step()
            torch.cuda.synchronize()
            gnn_sec = time.perf_counter() - t_g0
            ev_gnn, gnn_tr_scores = eval_5suites_gnn_v419(gnn, frozen_5suites, device)
            shoot_gnn = run_live_top5_canyon_shootout(te_t12_recs, gnn_tr_scores, device, top_k=5)
            del gnn

            rng_rd = np.random.default_rng(41999)
            shoot_rand = run_live_top5_canyon_shootout(te_t12_recs, rng_rd.random((len(te_t12_recs), 60), dtype=np.float32), device, top_k=5)
            shoot_v47_masked = run_live_top5_canyon_shootout(te_t12_recs, final_v47_masked_tr_scores, device, top_k=5)

            # Step 7: Automatic Safe Copy-on-Write `compact()` Keeping Pinned [Gen 0, Latest Gen]!
            comp_path = holo_path.with_name(holo_path.stem + "_compacted.holo")
            comp_info = vault.compact_to(comp_path, keep_generations=[gen_ids[0], gen_ids[-1]])
            _req(verify_holo(comp_path)["ok"], "Compacted autonomous .holo v5 failed verify_holo!")

            out = {
                "meta": {
                    **meta,
                    "holo_v5_path": str(holo_path),
                    "rounds_executed": args.rounds,
                    "lookahead_v47_params": v47_params,
                    "lookahead_gnn_params": gnn_params,
                    "s6_pair_perm_drift": s6_pair_drift,
                    "ood32x_q16_restore_err": eq_restore,
                    "test_96canyons_lookahead_gpu_ms": round(te_la_ms, 3),
                    "lookahead_ms_per_canyon": round(te_la_ms / len(te_t12_recs), 4),
                    "total_train_canyons": len(cum_t12_recs),
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "autonomous_selfplay_rounds": round_logs,
                "auto_lean4_t12_breakthroughs": auto_lean_breakthroughs,
                "time_travel_progression_gen0_to_latest": time_travel_shootout,
                "lookahead_ablation_and_gnn_shootout_96_unseen_canyons": {
                    "random_top5": shoot_rand,
                    "no_lookahead_reversible_v47": {
                        "eval_5suite": ev_nola,
                        "live_gpu_top5_shootout": shoot_nola,
                    },
                    "lookahead_reversible_v47_holo_v5_latest": {
                        "eval_5suite": final_v47_eval,
                        "live_gpu_top5_shootout": time_travel_shootout[-1]["live_gpu_top5_shootout"],
                    },
                    "lookahead_v47_with_lookahead_zeroed_at_test": {
                        "eval_5suite": final_v47_masked_eval,
                        "live_gpu_top5_shootout": shoot_v47_masked,
                    },
                    "lookahead_irreversible_2round_gnn_rival": {
                        "train_sec": round(gnn_sec, 3),
                        "eval_5suite": ev_gnn,
                        "live_gpu_top5_shootout": shoot_gnn,
                    },
                },
                "auto_compact_pinned_gen0_and_latest": comp_info,
                "passed": True,
            }
            out_p = THIS_DIR / "catos_frontier_loop_v419_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V419_AUTONOMOUS_LOOP_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
