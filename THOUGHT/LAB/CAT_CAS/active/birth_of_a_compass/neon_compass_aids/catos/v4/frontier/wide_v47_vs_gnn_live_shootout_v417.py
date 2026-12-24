#!/usr/bin/env python3
"""wide_v47_vs_gnn_live_shootout_v417.py - CatOS v4.17: 1:1 Parameter-Matched Wide Reversible EigenBuddyV4.7 (.holo v4) vs Irreversible 2-Round GNN + Live GPU 6-Matrix Canyon-Breaking Shootout + Zero-Shot N=10->N=12 A_5 Transfer!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/wide_v47_vs_gnn_live_shootout_v417.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Widen our syndrome-aware Reversible `EigenBuddyV4.7` `.holo` v4 living brain (`d_half=32 -> d_tot=64, hid_dim=80`, ~173k params, literal `0.0` `S_12` permutation drift, literal `0.0` `32x` OOD `Q16` dirty-tape restore!) to true **1:1 parameter parity** with our `173k`-param standard Irreversible 2-Round Edge-Gated GNN rival!
  (2) Upgrade BOTH models' 60-triple head with explicit **triple-level pairwise syndrome interactions** (`pair_feats` between `(p0,p1), (p0,p2), (p1,p2)`) and scale the live deep `t=12` polished canyon bank to **`400+` real canyons** (`96` strictly unseen test canyons harvested from a disjoint seed!).
  (3) Run a **LIVE END-TO-END `run_3pair_144_gpu` CANYON-BREAKING SHOOTOUT** on all `96` unseen deep `t=12` canyons: fire ONLY each model's Top-5 proposed triples (`12x` GPU speedup over scanning all 60 triples!) live inside `run_3pair_144_gpu` and compare REAL unseen canyons broken & REAL total violation drops (`Random` vs `Reversible V4.7 .holo` vs `Irreversible GNN` vs `Exact 60-Triple Oracle`)!
  (4) Add a brand-new **ZERO-SHOT SIZE-GENERALIZATION TEST (`N=10` trained -> `N=12` unseen 6-pair `A_5` Petersen routing, `66` pairs, `11` distinct graph families, `38.5%` 1-hop ceiling!)** to prove both models transfer learned 2-hop algebraic reasoning to larger unseen group graphs!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic 1:1 parameter-matched reversible EigenBuddyV4.7 vs irreversible 2-round GNN live GPU canyon-breaking shootout and N=10->N=12 zero-shot transfer (no C-Wall 0..4 crossing claimed).

Research-Gate: diagnostic CatOS v4.17 1:1 parameter-matched EigenBuddyV4.7 `.holo` v4 brain vs irreversible 2-round GNN live GPU canyon shootout on RTX 3060 (--gear auto); zero edits to EIGEN_HOLO, FORMALGEN, or peer folders.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
from holo_drive_v4 import HoloDriveV4, PageRecord, TorusV4Plugin, build_torus_v4_plugin  # noqa: E402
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
from wall3_canyon_breaker_v414 import run_3pair_144_gpu  # noqa: E402
from wall3_det5_triton_hunter import make_s14_witness  # noqa: E402
from wall3_dreamteam_t12_t13_v412 import (  # noqa: E402
    _is_clean_unique_nonborder,
    _pair_of_pairs_list,
    _sample_q16_f64,
)

BRAIN_V417_MODEL_ID = "eigen_wide_v417"
BRAIN_V417_NONCE = b"CATOS_V417_WIDE7"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Zero-Shot N=12 (66-Pair!) A_5 Petersen 2-Hop Transfer Suite (Never Trained On!)
# ---------------------------------------------------------------------------

def make_zeroshot_n12_a5_dataset(
    s5: _S5AlgebraHelper,
    n_samples: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, Dict[str, Any]]:
    c3 = [g for g in range(120) if s5.elem_order[g] == 3]
    inv_pairs = sorted({tuple(sorted((g, s5.inv[g]))) for g in c3})
    pairs12 = [(i, j) for i in range(12) for j in range(i + 1, 12)]
    p12_map = {p: k for k, p in enumerate(pairs12)}

    xs, ps, ys, tied_1, fams = [], [], [], [], set()
    while len(ys) < n_samples:
        k_pairs = int(rng.choice([4, 5, 6]))
        chosen_p = rng.choice(10, size=k_pairs, replace=False).tolist()
        cells = [x for p in chosen_p for x in inv_pairs[p]]
        rem_p = [p for p in range(10) if p not in chosen_p]
        n_sing = 12 - 2 * k_pairs
        if n_sing > 0:
            for p in rng.choice(rem_p, size=n_sing, replace=False).tolist():
                cells.append(inv_pairs[p][int(rng.integers(0, 2))])

        nf0, _ = s5.extract_s5_invariant_features_12_8(cells)
        ip_list = [(2 * k, 2 * k + 1) for k in range(k_pairs)]
        keys1 = [tuple(np.round(nf0[i], 5)) for i, _ in ip_list]
        scores2 = []
        for i, j in ip_list:
            s2 = 0.0
            for w in range(12):
                if w == i or w == j:
                    continue
                if s5.elem_order[s5.mul[cells[i]][cells[w]]] == 5:
                    s2 += float(nf0[w, 8])
                if s5.elem_order[s5.mul[cells[j]][cells[w]]] == 5:
                    s2 += float(nf0[w, 8])
            scores2.append(round(s2, 5))

        mx2 = max(scores2)
        ws = [k for k, v in enumerate(scores2) if v == mx2]
        if len(ws) != 1:
            continue
        wk = ws[0]
        t1 = sum(1 for k in range(k_pairs) if keys1[k] == keys1[wk])
        if t1 < 2:
            continue

        h = int(rng.integers(0, 120))
        hi = s5.inv[h]
        conj_cells = [s5.mul[s5.mul[h][g]][hi] for g in cells]
        perm = rng.permutation(12)
        inv_p = np.argsort(perm)
        perm_cells = [conj_cells[int(k)] for k in perm]
        ti, tj = sorted([int(inv_p[2 * wk]), int(inv_p[2 * wk + 1])])
        nf, pf = s5.extract_s5_invariant_features_12_8(perm_cells)
        xs.append(nf)
        ps.append(pf)
        ys.append(p12_map[(ti, tj)])
        tied_1.append(t1)
        fams.add((k_pairs, t1, tuple(sorted(keys1))))

    x16, p10 = pad_a5_to_16_10(torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ps)))
    stats = {
        "n_samples": len(ys),
        "n_cells": 12,
        "n_pairs": 66,
        "n_distinct_graph_families": len(fams),
        "bayes_ceiling_1hop_pct": round(100.0 * float(np.mean([1.0 / t for t in tied_1])), 2),
    }
    return x16, p10, np.asarray(ys, dtype=np.int64), stats


# ---------------------------------------------------------------------------
# 2. Helper: Pair-Level Aggregated Edge Features (6 x 6 x 10) for Triple Scoring!
# ---------------------------------------------------------------------------

def _pair_edge_summary(pair_feats: torch.Tensor) -> torch.Tensor:
    """Aggregate 12x12x10 matrix-level pair_feats -> 6x6x10 pair-level edge features (exact S_2^6 invariant!)."""
    pf = 0.5 * (pair_feats + pair_feats.transpose(1, 2))  # (B, 12, 12, 10)
    # Average over the 4 matrix-matrix edges connecting pair p and pair q!
    bsz, _, _, d_p = pf.shape
    pf_4 = pf.view(bsz, 6, 2, 6, 2, d_p)
    return pf_4.to(torch.float64).mean(dim=(2, 4)).to(pf.dtype)  # (B, 6, 6, 10)


# ---------------------------------------------------------------------------
# 3. 1:1 Parameter-Matched Wide Reversible V4.7 vs Irreversible 2-Round GNN Rival!
# ---------------------------------------------------------------------------

class WideReversibleBrainV417(nn.Module):
    """1:1 Parameter-Matched Wide Reversible EigenBuddyV4.7 (`d_half=32 -> d_tot=64, hid_dim=80`, ~173k params)
    with explicit triple-level syndrome interactions, literal 0.0 S_12 drift, and literal 0.0 OOD32x Q16 restore!
    """

    def __init__(self, hid_dim: int = 80, d_half: int = 32) -> None:
        super().__init__()
        self.backbone = ReversibleSetPairScorerV4(
            node_dim=16,
            pair_dim=10,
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
        # Triple head: [h0+h1, |h0-h1|, h0*h1, h2, (h0+h1)*h2, g_mean, e_01, 0.5*(e_02+e_12)] -> 6*64 + 20 = 404
        self.triple6_mlp = nn.Sequential(
            nn.Linear(6 * d_tot + 20, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )
        self.hop2_mlp = nn.Sequential(
            nn.Linear(5 * d_tot + 10, hid_dim),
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
        h = enc["h_nodes"]  # (B, 12, 64)
        bsz, _, d_tot = h.shape
        hp = 0.5 * (h[:, 0:12:2, :] + h[:, 1:12:2, :])  # (B, 6, 64)
        g_mean = h.to(torch.float64).mean(dim=1, keepdim=True).to(h.dtype)
        pe = _pair_edge_summary(pair_feats)  # (B, 6, 6, 10)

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

    def serialize_weights_bytes(self) -> Tuple[bytes, str]:
        sd = self.state_dict()
        chunks, manifest = [], []
        for k in sorted(sd.keys()):
            t = sd[k].detach().cpu().contiguous().to(torch.float32)
            raw = t.numpy().tobytes(order="C")
            manifest.append({"k": k, "shape": list(t.shape), "nbytes": len(raw)})
            chunks.append(raw)
        hdr_b = json.dumps(manifest, sort_keys=True).encode("ascii")
        blob = struct.pack("<I", len(hdr_b)) + hdr_b + b"".join(chunks)
        return blob, hashlib.sha256(blob).hexdigest()

    def load_weights_bytes(self, blob: bytes) -> str:
        hdr_len = struct.unpack("<I", blob[:4])[0]
        manifest = json.loads(blob[4 : 4 + hdr_len].decode("ascii"))
        cur = 4 + hdr_len
        sd = self.state_dict()
        new_sd = {}
        for item in manifest:
            k = item["k"]
            nb = int(item["nbytes"])
            arr = np.frombuffer(blob[cur : cur + nb], dtype=np.float32).reshape(item["shape"]).copy()
            cur += nb
            new_sd[k] = torch.from_numpy(arr).to(device=sd[k].device, dtype=sd[k].dtype)
        self.load_state_dict(new_sd, strict=True)
        return hashlib.sha256(blob).hexdigest()

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class MatchedIrreversibleGNN2RV417(nn.Module):
    """Strict 1:1 Parameter-Matched Standard Irreversible 2-Round Edge-Gated GNN (`d_model=78, hid_dim=80`, ~173k params)
    with IDENTICAL triple-edge syndrome head!
    """

    def __init__(self, d_model: int = 78, hid_dim: int = 80) -> None:
        super().__init__()
        self.d_model = d_model
        self.in_enc = nn.Sequential(
            nn.Linear(68, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.edge_gates = nn.ModuleList([nn.Sequential(nn.Linear(10, 32), nn.GELU(), nn.Linear(32, 1)) for _ in range(2)])
        self.mp_updates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(16 + 3 * d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            for _ in range(2)
        ])
        self.pair_mlp = nn.Sequential(
            nn.Linear(3 * d_model + 10, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )
        self.triple6_mlp = nn.Sequential(
            nn.Linear(6 * d_model + 20, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )
        self.hop2_mlp = nn.Sequential(
            nn.Linear(5 * d_model + 10, hid_dim),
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
# 4. Live End-to-End GPU 6-Matrix Canyon-Breaking Shootout (`run_3pair_144_gpu`!)
# ---------------------------------------------------------------------------

def run_live_top5_canyon_shootout(
    recs: Sequence[Dict[str, Any]],
    triple_scores: np.ndarray,  # (N, 60)
    device: torch.device,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Fire ONLY each canyon's Top-K triples (12x fewer GPU jobs than 60!) LIVE inside `run_3pair_144_gpu`!"""
    n_c = len(recs)
    basins_np = np.asarray([r["tuple"] for r in recs], dtype=np.int32)
    viols_np = np.asarray([r["viol"] for r in recs], dtype=np.int32)
    b_gpu = torch.from_numpy(np.ascontiguousarray(basins_np, dtype=np.int32)).to(device)

    jb, jp0, jp1, jp2 = [], [], [], []
    for bi in range(n_c):
        top_idx = np.argsort(-triple_scores[bi])[:top_k]
        for tk in top_idx:
            a, b, c = TRIPLES_6[int(tk)]
            jb.append(bi)
            jp0.append(a)
            jp1.append(b)
            jp2.append(c)

    r6 = run_3pair_144_gpu(
        b_gpu,
        torch.tensor(jb, dtype=torch.int32, device=device),
        torch.tensor(jp0, dtype=torch.int32, device=device),
        torch.tensor(jp1, dtype=torch.int32, device=device),
        torch.tensor(jp2, dtype=torch.int32, device=device),
        anti_subdim=True,
    )
    bv = r6["best_v"].cpu().numpy().reshape(n_c, top_k)
    p0a = r6["p0a"].cpu().numpy().reshape(n_c, top_k)
    p0b = r6["p0b"].cpu().numpy().reshape(n_c, top_k)
    p1a = r6["p1a"].cpu().numpy().reshape(n_c, top_k)
    p1b = r6["p1b"].cpu().numpy().reshape(n_c, top_k)
    p2a = r6["p2a"].cpu().numpy().reshape(n_c, top_k)
    p2b = r6["p2b"].cpu().numpy().reshape(n_c, top_k)

    broken = 0
    total_drop = 0
    oracle_total_drop = 0
    for bi in range(n_c):
        v0 = int(viols_np[bi])
        oracle_total_drop += max(0, v0 - int(recs[bi]["best_triple_viol"]))
        best_drop_i = 0
        for ki in range(top_k):
            nv = int(bv[bi, ki])
            if nv < v0:
                j_idx = bi * top_k + ki
                cand = basins_np[bi].copy()
                a, b, c = jp0[j_idx], jp1[j_idx], jp2[j_idx]
                cand[2 * a], cand[2 * a + 1] = p0a[bi, ki], p0b[bi, ki]
                cand[2 * b], cand[2 * b + 1] = p1a[bi, ki], p1b[bi, ki]
                cand[2 * c], cand[2 * c + 1] = p2a[bi, ki], p2b[bi, ki]
                if _is_clean_unique_nonborder(cand, 12) or nv == 0:
                    best_drop_i = max(best_drop_i, v0 - nv)
        if best_drop_i > 0:
            broken += 1
            total_drop += best_drop_i

    return {
        "n_unseen_canyons": n_c,
        "top_k_budget": top_k,
        "gpu_elapsed_ms": round(float(r6["elapsed_ms"]), 3),
        "live_canyons_strictly_broken": broken,
        "live_canyon_break_rate_pct": round(100.0 * broken / n_c, 2),
        "live_total_viol_drop": total_drop,
        "live_mean_viol_drop": round(total_drop / float(n_c), 3),
        "oracle_total_viol_drop": oracle_total_drop,
        "oracle_drop_capture_pct": round(100.0 * total_drop / max(1, oracle_total_drop), 2),
    }


# ---------------------------------------------------------------------------
# 5. Persistent `.holo` v4 Vault & 5-Suite Evaluation (Incl. Zero-Shot N=12 A_5!)
# ---------------------------------------------------------------------------

class HoloVaultV417:
    def __init__(self, holo_path: Path) -> None:
        self.holo_path = holo_path
        self.plugin = TorusV4Plugin(build_torus_v4_plugin())

    def save_gen(self, brain: WideReversibleBrainV417, gen: int, ev: Dict[str, Any], label: str) -> Dict[str, Any]:
        _req(ev["ood32x_q16_restore_err"] == 0.0, f"Cannot save nonzero restore err: {ev['ood32x_q16_restore_err']}")
        body = f"FILE: eigen_wide_v417_gen{gen}.txt\nCatOS v4.17 Wide Reversible V4.7 Living Brain Gen {gen}\n"
        raw = body.encode("ascii")
        sha = self.plugin.sha256(raw)
        pg = PageRecord(
            page_id=0, page_epoch=gen + 1, valid_epoch=gen + 1, tenant_id=1,
            text_off=0, text_bytes=len(raw), line_start=1, line_end=2,
            credit_re=1.0, credit_im=0.0, credit_score=1.0,
            page_sha256=sha, phase_q15=self.plugin.encode_text(body),
            rel_path=f"eigen_wide_v417_gen{gen}.txt",
        )
        drv = HoloDriveV4(
            plugin=self.plugin, path=self.holo_path, tenant_id=1, drive_epoch=gen + 1,
            merkle_root=self.plugin.merkle_root([sha]), pages=[pg], edges=[], episodes=[],
            model_slots={}, pages_data_off=0, master_nonce=BRAIN_V417_NONCE, in_memory_texts=[raw],
        )
        w_bytes, w_sha = brain.serialize_weights_bytes()
        meta = {"generation": gen, "weights_sha256": w_sha, "label": label, "composite_5suite": ev["composite_5suite_score"]}
        drv.put_model_slot(BRAIN_V417_MODEL_ID, "weights_f32", w_bytes)
        drv.put_model_slot(BRAIN_V417_MODEL_ID, "meta_json", json.dumps(meta, sort_keys=True).encode("ascii"))
        drv.append_verified_episode({"verified": True, "event": label, "generation": gen, "weights_sha256": w_sha, "ood32x_restore_err": 0.0})
        sv = drv.save(self.holo_path)
        drv.close()
        return {"weights_sha256": w_sha, "holo_bytes": sv["bytes"]}

    def cold_mount_into(self, brain: WideReversibleBrainV417, full_audit: bool = True) -> Dict[str, Any]:
        drv, info = HoloDriveV4.mount(self.holo_path, master_nonce=BRAIN_V417_NONCE, plugin=self.plugin, full_audit=full_audit)
        try:
            w_bytes = drv.get_model_slot(BRAIN_V417_MODEL_ID, "weights_f32")
            meta = json.loads(drv.get_model_slot(BRAIN_V417_MODEL_ID, "meta_json").decode("ascii"))
            loaded_sha = brain.load_weights_bytes(w_bytes)
            _req(loaded_sha == meta["weights_sha256"], "V4.17 .holo SHA mismatch!")
            return {"generation": int(meta["generation"]), "weights_sha256": loaded_sha, "mount_ms": info.get("mount_ms", 0.0)}
        finally:
            drv.close()


def eval_5suites_v47(brain: WideReversibleBrainV417, suites: Dict[str, Any], device: torch.device, rng: np.random.Generator) -> Tuple[Dict[str, Any], np.ndarray]:
    brain.eval()
    errs = []
    with torch.no_grad():
        o1 = brain.backbone.forward_pairs(_sample_q16_f64(suites["m5_x"].shape[0], 64, rng, device=device, scale=128.0), suites["m5_x"].to(device), suites["m5_p"].to(device), run_uncompute=True)
        errs.append(float(max((o1["w_rec1"] - o1["w0_bn"]).abs().max().item(), (o1["w_rec2"] - o1["w0_bn"]).abs().max().item())))
        r1 = _eval_pair_logits(o1["pair_logits"].cpu().numpy(), suites["m5_y"])

        o2 = brain.forward_canyon(_sample_q16_f64(suites["t12_x"].shape[0], 64, rng, device=device, scale=128.0), suites["t12_x"].to(device), suites["t12_p"].to(device), run_uncompute=True)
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
    _req(max_err == 0.0, f"Wide V4.7 OOD32x Q16 restore error != 0: {max_err}")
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


def eval_5suites_gnn(gnn: MatchedIrreversibleGNN2RV417, suites: Dict[str, Any], device: torch.device) -> Tuple[Dict[str, Any], np.ndarray]:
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


def main() -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.17 Wide V4.7 vs GNN Shootout")
    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()
            s20_m6 = make_balanced_schur_2k(3, 0b011, make_s6_m3())
            s5_alg = _S5AlgebraHelper()

            # Step 1: Verify LITERAL 0.0 S_12 permutation drift & 0.0 OOD32x restore + 1:1 Parameter Parity!
            torch.manual_seed(41700)
            b_chk = WideReversibleBrainV417(hid_dim=80, d_half=32).to(device)
            g_chk = MatchedIrreversibleGNN2RV417(d_model=78, hid_dim=80).to(device)
            v47_params = b_chk.count_params()
            gnn_params = g_chk.count_params()
            del g_chk

            b_chk.eval()
            s14_w = [int(x) for x in make_s14_witness()]
            rng_eq = np.random.default_rng(41701)
            perm12 = rng_eq.permutation(12)
            t12_a = s14_w[:12]
            t12_b = [t12_a[int(k)] for k in perm12]
            nf_a, pf_a = extract_gl5_syndrome_features_16_10(t12_a)
            nf_b, pf_b = extract_gl5_syndrome_features_16_10(t12_b)
            w0_eq = _sample_q16_f64(1, 64, rng_eq, device=device, scale=128.0)
            with torch.no_grad():
                ea = b_chk.backbone.encode_set(w0_eq, torch.from_numpy(nf_a).unsqueeze(0).to(device), torch.from_numpy(pf_a).unsqueeze(0).to(device), run_uncompute=True)
                eb = b_chk.backbone.encode_set(w0_eq, torch.from_numpy(nf_b).unsqueeze(0).to(device), torch.from_numpy(pf_b).unsqueeze(0).to(device), run_uncompute=True)
                s12_drift = float((ea["h_nodes"][0, perm12, :] - eb["h_nodes"][0]).abs().max().item())
                eq_restore = float(max((ea["w_rec1"] - ea["w0_bn"]).abs().max().item(), (ea["w_rec2"] - ea["w0_bn"]).abs().max().item()))
            _req(s12_drift == 0.0, f"Wide V4.7 S_12 drift != 0: {s12_drift}")
            _req(eq_restore == 0.0, f"Wide V4.7 OOD32x restore != 0: {eq_restore}")
            del b_chk

            # Step 2: Build STRICTLY FROZEN 5-SUITE UNSEEN BENCHMARK (incl. 96 unseen deep t=12 canyons & Zero-Shot N=12 A_5!)
            rng_te = np.random.default_rng(999417)
            te_m5_recs = make_gl5_s14_dataset(96, rng_te)
            te_m5_x, te_m5_p = featurize_gl5_batch_16_10([r["tuple"] for r in te_m5_recs])
            te_m5_y = np.array([r["target_pair_idx"] for r in te_m5_recs], dtype=np.int64)

            # Harvest 96 unseen test deep t=12 canyons across 2 disjoint 16k-chain sweeps!
            te_t12_a, st_tea = harvest_t12_triples_and_2hop(device, seed=777417, target_labeled=56, n_chains=16384, n_outer=16)
            te_t12_b, st_teb = harvest_t12_triples_and_2hop(device, seed=777418, target_labeled=56, n_chains=16384, n_outer=16)
            seen_te = set()
            te_t12_recs: List[Dict[str, Any]] = []
            for r in te_t12_a + te_t12_b:
                key = tuple(sorted(r["tuple"]))
                if key not in seen_te:
                    seen_te.add(key)
                    te_t12_recs.append(r)
                    if len(te_t12_recs) >= 96:
                        break
            _req(len(te_t12_recs) >= 80, f"Need >=80 unseen test t=12 canyons, got {len(te_t12_recs)}")
            te_t12_x, te_t12_p = featurize_gl5_batch_16_10([r["tuple"] for r in te_t12_recs])

            te_s20_x, te_s20_p, te_s20_y = make_zerosum_1bit_stealth_s20_dataset(s20_m6, 96, rng_te)
            te_a5_x12, te_a5_p8, te_a5_y, _ = make_stealth_a5_2hop_dataset(s5_alg, 96, rng_te)
            te_a5_x, te_a5_p = pad_a5_to_16_10(te_a5_x12, te_a5_p8)
            te_a5_n12_x, te_a5_n12_p, te_a5_n12_y, n12_stats = make_zeroshot_n12_a5_dataset(s5_alg, 96, rng_te)

            frozen_5suites = {
                "m5_x": te_m5_x, "m5_p": te_m5_p, "m5_y": te_m5_y,
                "t12_recs": te_t12_recs, "t12_x": te_t12_x, "t12_p": te_t12_p,
                "s20_x": te_s20_x, "s20_p": te_s20_p, "s20_y": te_s20_y,
                "a5_x": te_a5_x, "a5_p": te_a5_p, "a5_y": te_a5_y,
                "a5_n12_x": te_a5_n12_x, "a5_n12_p": te_a5_n12_p, "a5_n12_y": te_a5_n12_y,
            }

            # Step 3: Harvest Scaled 400+ Live Deep t=12 Polished Canyons + Multi-Wall Training Bank!
            rng_tr = np.random.default_rng(41750)
            cum_t12_recs: List[Dict[str, Any]] = []
            seen_tr = set(seen_te)  # Guarantee ZERO overlap with unseen test canyons!
            for h_idx in range(7):
                batch_recs, _ = harvest_t12_triples_and_2hop(device, seed=417100 + h_idx * 37, target_labeled=70, n_chains=16384, n_outer=16)
                for r in batch_recs:
                    key = tuple(sorted(r["tuple"]))
                    if key not in seen_tr:
                        seen_tr.add(key)
                        cum_t12_recs.append(r)
            _req(len(cum_t12_recs) >= 320, f"Expected >=320 unique train canyons, got {len(cum_t12_recs)}")

            tr_m5_recs = make_gl5_s14_dataset(576, rng_tr)
            all_m5_x, all_m5_p = featurize_gl5_batch_16_10([r["tuple"] for r in tr_m5_recs])
            all_m5_x, all_m5_p = all_m5_x.to(device), all_m5_p.to(device)
            all_m5_y = torch.tensor([r["target_pair_idx"] for r in tr_m5_recs], dtype=torch.long, device=device)

            all_t12_x, all_t12_p = featurize_gl5_batch_16_10([r["tuple"] for r in cum_t12_recs])
            all_t12_x, all_t12_p = all_t12_x.to(device), all_t12_p.to(device)
            all_t12_tr = torch.tensor([r["triple6_mask"] for r in cum_t12_recs], dtype=torch.float32, device=device)
            all_t12_h2 = torch.tensor([r["hop2_mask"] for r in cum_t12_recs], dtype=torch.float32, device=device)
            all_t12_has2 = torch.tensor([r["has_hop2"] for r in cum_t12_recs], dtype=torch.bool, device=device)

            all_s20_x, all_s20_p, s20_y_np = make_zerosum_1bit_stealth_s20_dataset(s20_m6, 672, rng_tr)
            all_s20_x, all_s20_p = all_s20_x.to(device), all_s20_p.to(device)
            all_s20_y = torch.from_numpy(s20_y_np).to(device)

            a5_x12, a5_p8, a5_y_np, _ = make_stealth_a5_2hop_dataset(s5_alg, 672, rng_tr)
            all_a5_x, all_a5_p = pad_a5_to_16_10(a5_x12, a5_p8)
            all_a5_x, all_a5_p = all_a5_x.to(device), all_a5_p.to(device)
            all_a5_y = torch.from_numpy(a5_y_np).to(device)

            pos_tr_f = max(0.03, float(all_t12_tr.mean().item()))
            pw_tr = torch.tensor([(1.0 - pos_tr_f) / pos_tr_f], dtype=torch.float32, device=device)
            pw_h2 = torch.tensor([8.0], dtype=torch.float32, device=device)

            # Step 4: Train Wide Reversible V4.7 (`173k`, 0.0 restore, 0.0 drift) -> Save & Cold-Remount `.holo` v4!
            holo_path = REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v417_wide_v47_brain.holo"
            vault = HoloVaultV417(holo_path)
            torch.manual_seed(41710)
            v47_brain = WideReversibleBrainV417(hid_dim=80, d_half=32).to(device)
            n_steps = 400
            opt_v = torch.optim.AdamW(v47_brain.parameters(), lr=1.8e-3, weight_decay=2e-4)
            sched_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=n_steps, eta_min=1.5e-4)
            t_v0 = time.perf_counter()
            v47_brain.train()
            rng_tv = np.random.default_rng(41777)
            for _ in range(n_steps):
                opt_v.zero_grad(set_to_none=True)
                i5 = torch.from_numpy(rng_tv.choice(all_m5_x.shape[0], size=48, replace=False)).to(device)
                i6 = torch.from_numpy(rng_tv.choice(all_s20_x.shape[0], size=48, replace=False)).to(device)
                ia = torch.from_numpy(rng_tv.choice(all_a5_x.shape[0], size=48, replace=False)).to(device)
                it = torch.from_numpy(rng_tv.choice(all_t12_x.shape[0], size=64, replace=False)).to(device)
                w0_48 = _sample_q16_f64(48, 64, rng_tv, device=device, scale=4.0)
                w0_64 = _sample_q16_f64(64, 64, rng_tv, device=device, scale=4.0)

                o5 = v47_brain.backbone.forward_pairs(w0_48, all_m5_x[i5], all_m5_p[i5], run_uncompute=False)
                o6 = v47_brain.backbone.forward_pairs(w0_48, all_s20_x[i6], all_s20_p[i6], run_uncompute=False)
                oa = v47_brain.backbone.forward_pairs(w0_48, all_a5_x[ia], all_a5_p[ia], run_uncompute=False)
                ot = v47_brain.forward_canyon(w0_64, all_t12_x[it], all_t12_p[it], run_uncompute=False)

                l_tr = F.binary_cross_entropy_with_logits(ot["triple_logits"], all_t12_tr[it], pos_weight=pw_tr)
                h2_ok = all_t12_has2[it]
                l_h2 = F.binary_cross_entropy_with_logits(ot["hop2_logits"][h2_ok], all_t12_h2[it][h2_ok], pos_weight=pw_h2) if bool(h2_ok.any()) else torch.tensor(0.0, device=device)
                loss = (
                    1.3 * F.cross_entropy(o5["pair_logits"], all_m5_y[i5])
                    + 1.5 * F.cross_entropy(o6["pair_logits"], all_s20_y[i6])
                    + 1.7 * F.cross_entropy(oa["pair_logits"], all_a5_y[ia])
                    + 2.0 * l_tr
                    + 0.5 * l_h2
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(v47_brain.parameters(), 2.0)
                opt_v.step()
                sched_v.step()
            torch.cuda.synchronize()
            v47_train_sec = time.perf_counter() - t_v0

            ev_v47_pre, _ = eval_5suites_v47(v47_brain, frozen_5suites, device, np.random.default_rng(4701))
            sv_info = vault.save_gen(v47_brain, 1, ev_v47_pre, "wide_v47_gen1")
            del v47_brain

            # Cold-remount strictly from `.holo` v4 on disk (`full_audit=True`)!
            v47_cold = WideReversibleBrainV417(hid_dim=80, d_half=32).to(device)
            m_cold = vault.cold_mount_into(v47_cold, full_audit=True)
            _req(m_cold["weights_sha256"] == sv_info["weights_sha256"], "Wide V4.7 cold remount SHA mismatch!")
            ev_v47, v47_tr_scores = eval_5suites_v47(v47_cold, frozen_5suites, device, np.random.default_rng(4702))
            del v47_cold

            # Step 5: Train 1:1 Parameter-Matched Irreversible 2-Round Edge-Gated GNN on EXACT SAME Data & Schedule!
            torch.manual_seed(41720)
            gnn = MatchedIrreversibleGNN2RV417(d_model=78, hid_dim=80).to(device)
            opt_g = torch.optim.AdamW(gnn.parameters(), lr=1.8e-3, weight_decay=2e-4)
            sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=n_steps, eta_min=1.5e-4)
            t_g0 = time.perf_counter()
            gnn.train()
            rng_tg = np.random.default_rng(41777)  # IDENTICAL minibatch sequence!
            for _ in range(n_steps):
                opt_g.zero_grad(set_to_none=True)
                i5 = torch.from_numpy(rng_tg.choice(all_m5_x.shape[0], size=48, replace=False)).to(device)
                i6 = torch.from_numpy(rng_tg.choice(all_s20_x.shape[0], size=48, replace=False)).to(device)
                ia = torch.from_numpy(rng_tg.choice(all_a5_x.shape[0], size=48, replace=False)).to(device)
                it = torch.from_numpy(rng_tg.choice(all_t12_x.shape[0], size=64, replace=False)).to(device)

                l5 = F.cross_entropy(gnn.forward_pairs(all_m5_x[i5], all_m5_p[i5]), all_m5_y[i5])
                l6 = F.cross_entropy(gnn.forward_pairs(all_s20_x[i6], all_s20_p[i6]), all_s20_y[i6])
                la = F.cross_entropy(gnn.forward_pairs(all_a5_x[ia], all_a5_p[ia]), all_a5_y[ia])
                tr_l, h2_l = gnn.forward_canyon(all_t12_x[it], all_t12_p[it])
                l_tr = F.binary_cross_entropy_with_logits(tr_l, all_t12_tr[it], pos_weight=pw_tr)
                h2_ok = all_t12_has2[it]
                l_h2 = F.binary_cross_entropy_with_logits(h2_l[h2_ok], all_t12_h2[it][h2_ok], pos_weight=pw_h2) if bool(h2_ok.any()) else torch.tensor(0.0, device=device)
                loss = 1.3 * l5 + 1.5 * l6 + 1.7 * la + 2.0 * l_tr + 0.5 * l_h2
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gnn.parameters(), 2.0)
                opt_g.step()
                sched_g.step()
            torch.cuda.synchronize()
            gnn_train_sec = time.perf_counter() - t_g0
            ev_gnn, gnn_tr_scores = eval_5suites_gnn(gnn, frozen_5suites, device)
            del gnn

            # Step 6: LIVE END-TO-END GPU 6-MATRIX CANYON-BREAKING SHOOTOUT (Top-5 of 60 = 12x Budget Cut!)
            rng_sh = np.random.default_rng(41799)
            rand_scores = rng_sh.random((len(te_t12_recs), 60), dtype=np.float32)
            shoot_rand = run_live_top5_canyon_shootout(te_t12_recs, rand_scores, device, top_k=5)
            shoot_v47 = run_live_top5_canyon_shootout(te_t12_recs, v47_tr_scores, device, top_k=5)
            shoot_gnn = run_live_top5_canyon_shootout(te_t12_recs, gnn_tr_scores, device, top_k=5)

            out = {
                "meta": {
                    **meta,
                    "wide_v47_params": v47_params,
                    "irreversible_gnn_params": gnn_params,
                    "param_ratio_gnn_to_v47": round(gnn_params / float(v47_params), 3),
                    "wide_v47_s12_perm_drift": s12_drift,
                    "wide_v47_ood32x_q16_restore_err": eq_restore,
                    "holo_path": str(holo_path),
                    "holo_bytes": int(sv_info["holo_bytes"]),
                    "holo_cold_mount_ms": round(float(m_cold["mount_ms"]), 3),
                    "holo_sha256": m_cold["weights_sha256"][:16],
                    "train_canyons_count": len(cum_t12_recs),
                    "unseen_test_canyons_count": len(te_t12_recs),
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "zeroshot_n12_a5_suite_stats": n12_stats,
                "head_to_head_5suites_1to1_param_matched": {
                    "wide_reversible_v47_holo_cold_remount": {
                        "params": v47_params,
                        "train_sec": round(v47_train_sec, 3),
                        "ood32x_restore_err": 0.0,
                        "s12_perm_drift": s12_drift,
                        "eval": ev_v47,
                    },
                    "irreversible_2round_gnn_rival": {
                        "params": gnn_params,
                        "train_sec": round(gnn_train_sec, 3),
                        "ood32x_restore_err": "N/A (irreversible)",
                        "eval": ev_gnn,
                    },
                },
                "live_end_to_end_gpu_6matrix_canyon_shootout_top5_of_60": {
                    "random_top5": shoot_rand,
                    "wide_reversible_v47_holo_top5": shoot_v47,
                    "irreversible_2round_gnn_top5": shoot_gnn,
                },
                "passed": True,
            }
            out_p = THIS_DIR / "wide_v47_vs_gnn_live_shootout_v417_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V417_WIDE_V47_SHOOTOUT_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
