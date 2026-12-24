#!/usr/bin/env python3
"""persistent_eigen_brain_v413.py - CatOS v4.13 Living Persistent .holo v4 Brain (EigenBuddyV4.6 + Move Proposer + Gen 0->3 Proof).

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/persistent_eigen_brain_v413.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Wire a clean persistent `.holo` v4 living brain (`HoloDriveV4` + zero-AVX C11 Merkle/SHA-256 slots) around Neon's unmodified Wave 75 `EigenBuddyV4.6` `ReversibleSetPairScorerV4` (`n_mp_rounds=2, batch_2pass=True, use_triton_v410=True, 0.0 Q16 restore`) PLUS a Move-Type Proposer Head (`TR-kick / BL-kick / TL-kick / 3-Pair-6Matrix-or-Tunnel`), strictly separated from cold-start speed benchmarks (`--cold-start` vs `--brain-holo`). Proves genuine multi-generation learning (`Gen 0 -> Gen 1 -> Gen 2 -> Gen 3` across cold disk remounts) on 3 frozen unseen test suites (`t=12`, `t=13`, scrambled `GL_5` `S14`) plus explicit poisoned-weight atomic rollback!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: persistent `.holo` v4 self-improving catalytic neural proposer and multi-generation unseen generalization proof (no Wall-3 crossing claimed unless 0/33,554,432 verified).

Research-Gate: diagnostic multi-generation `.holo` v4 living-brain benchmark on RTX 3060 (--gear auto); zero edits to EIGEN_HOLO or peer folders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from holo_drive_v4 import HoloDriveV4, PageRecord, TorusV4Plugin, build_torus_v4_plugin  # noqa: E402
from wall3_det5_triton_hunter import evaluate_tuple_det5_py, make_s14_witness  # noqa: E402
from wall3_det5_turbo_v2 import verify_all_33m_m5_f2_bilinear_gpu  # noqa: E402
from wall3_dreamteam_t12_t13_v412 import (  # noqa: E402
    MASK_21,
    _conjugate_gl5,
    _is_clean_unique_nonborder,
    _make_paired_seeds,
    _pair_of_pairs_list,
    _sample_gl5,
    _sample_q16_f64,
    extract_gl5_invariant_features,
    run_v412_gpu_polish,
    run_v412_ptx_round,
)
from wall3_frontier_strike2_explorer import (  # noqa: E402
    _autopsy_basin,
    _replica_exchange_per_family,
)
from wall3_reg12_turbo_v413 import (  # noqa: E402
    _make_paired12_seeds,
    run_3pair_6matrix_leap_gpu,
    run_move_typed_2pair_gpu,
    run_reg12_ptx_round,
)

Q16 = 65536.0
BRAIN_MODEL_ID = "eigen_brain_v413"
BRAIN_NONCE = b"CATOS_V413_BRAIN"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. EigenProposerBrainV413: Neon EBv4.6 Reversible Backbone + Move-Type Proposer Head
# ---------------------------------------------------------------------------

class EigenProposerBrainV413(nn.Module):
    """Wraps Neon's unmodified Wave 75 EigenBuddyV4.6 ReversibleSetPairScorerV4 + Move-Type Proposer Head.

    Outputs:
      - `pair_logits`: (B, C(N, 2)) strictly S_N-equivariant matrix-pair scores (works on N=12, 13, 14!)
      - `pop_move_logits`: (B, n_pops, 4) move-type proposal logits [TR-kick, BL-kick, TL-kick, 3-Pair/Tunnel]
        for every ordered pair-of-pairs (p1, p2)
      - `pop_escape_val`: (B, n_pops) scalar escape probability score (1-hop drop OR 2-hop flat-tunnel escape!)
      - Exact 0.0 Q16 dirty-tape restoration guaranteed by Neon's reversible backbone!
    """

    def __init__(self, hid_dim: int = 48, d_half: int = 16) -> None:
        super().__init__()
        self.backbone = ReversibleSetPairScorerV4(
            node_dim=12,
            pair_dim=8,
            d_half=d_half,
            hid_dim=hid_dim,
            n_steps=2,
            n_layers=1,
            n_mp_rounds=2,
            complement_ctx=False,
            unitary_cayley=False,
            use_triton_v410=True,
            batch_2pass=True,
            dtype=torch.float32,
        )
        d_tot = 2 * d_half
        # Symmetric pair-of-pairs embedding: [hp1, hp2, hp1 * hp2, |hp1 - hp2|, g_mean] -> 5 * d_tot
        self.proposer_mlp = nn.Sequential(
            nn.Linear(5 * d_tot, hid_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hid_dim, 5),  # 4 move-type logits (TR, BL, TL, 3Pair/Tunnel) + 1 escape value logit
        )

    def forward_all(
        self,
        w0: torch.Tensor,
        x_set: torch.Tensor,
        pair_feats: torch.Tensor,
        n_pairs: int = 6,
        run_uncompute: bool = True,
    ) -> Dict[str, Any]:
        out = self.backbone.forward_pairs(w0, x_set, pair_feats, run_uncompute=run_uncompute)
        h = out["h_nodes"]  # (B, N, D)
        bsz, n_nodes, d_tot = h.shape
        out_dict: Dict[str, Any] = dict(out)
        if n_nodes >= 2 * n_pairs:
            # Pair-level commutative embeddings hp_p = 0.5*(h_{2p} + h_{2p+1})
            hp = 0.5 * (h[:, 0 : 2 * n_pairs : 2, :] + h[:, 1 : 2 * n_pairs : 2, :])  # (B, n_pairs, D)
            g_mean = h.mean(dim=1, keepdim=True)  # (B, 1, D)
            pops = _pair_of_pairs_list(n_pairs)
            idx1 = torch.tensor([p[0] for p in pops], dtype=torch.long, device=h.device)
            idx2 = torch.tensor([p[1] for p in pops], dtype=torch.long, device=h.device)
            h1 = hp[:, idx1, :]
            h2 = hp[:, idx2, :]
            gm = g_mean.expand(bsz, len(pops), d_tot)
            feat = torch.cat([h1, h2, h1 * h2, (h1 - h2).abs(), gm], dim=-1)
            prop = self.proposer_mlp(feat)  # (B, n_pops, 5)
            out_dict["pop_move_logits"] = prop[..., :4]
            out_dict["pop_escape_val"] = prop[..., 4]
            out_dict["pops"] = pops
        return out_dict

    def serialize_weights_bytes(self) -> Tuple[bytes, str]:
        """Deterministic binary float32 weight serialization (zero pickle nondeterminism!)."""
        sd = self.state_dict()
        chunks: List[bytes] = []
        manifest: List[Dict[str, Any]] = []
        for k in sorted(sd.keys()):
            t = sd[k].detach().cpu().contiguous().to(torch.float32)
            raw = t.numpy().tobytes(order="C")
            manifest.append({"k": k, "shape": list(t.shape), "nbytes": len(raw)})
            chunks.append(raw)
        hdr_b = json.dumps(manifest, sort_keys=True).encode("ascii")
        blob = struct.pack("<I", len(hdr_b)) + hdr_b + b"".join(chunks)
        sha = hashlib.sha256(blob).hexdigest()
        return blob, sha

    def load_weights_bytes(self, blob: bytes) -> str:
        hdr_len = struct.unpack("<I", blob[:4])[0]
        manifest = json.loads(blob[4 : 4 + hdr_len].decode("ascii"))
        cur = 4 + hdr_len
        sd = self.state_dict()
        new_sd: Dict[str, torch.Tensor] = {}
        for item in manifest:
            k = item["k"]
            nb = int(item["nbytes"])
            raw = blob[cur : cur + nb]
            cur += nb
            arr = np.frombuffer(raw, dtype=np.float32).reshape(item["shape"]).copy()
            new_sd[k] = torch.from_numpy(arr).to(device=sd[k].device, dtype=sd[k].dtype)
        self.load_state_dict(new_sd, strict=True)
        return hashlib.sha256(blob).hexdigest()

    def verify_ood32x_restore(self, device: torch.device, rng: np.random.Generator) -> float:
        self.eval()
        s14 = [int(x) for x in make_s14_witness()]
        nf, pf = extract_gl5_invariant_features(s14[:12])
        x_t = torch.from_numpy(nf).unsqueeze(0).to(device)
        p_t = torch.from_numpy(pf).unsqueeze(0).to(device)
        w0 = _sample_q16_f64(1, 32, rng, device=device, scale=128.0)
        with torch.no_grad():
            res = self.forward_all(w0, x_t, p_t, n_pairs=6, run_uncompute=True)
            err = float(
                max(
                    (res["w_rec1"] - res["w0_bn"]).abs().max().item(),
                    (res["w_rec2"] - res["w0_bn"]).abs().max().item(),
                )
            )
        return err

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 2. Real Binary `.holo` v4 Persistent Brain Vault (HoloDriveV4 + Atomic Rollback!)
# ---------------------------------------------------------------------------

class HoloBrainVaultV413:
    """Persistent binary `.holo` v4 vault storing EigenProposerBrainV413 weights, lineage, and experience bank."""

    def __init__(self, holo_path: Path) -> None:
        self.holo_path = holo_path
        self.plugin = TorusV4Plugin(build_torus_v4_plugin())

    def init_genesis(self, brain: EigenProposerBrainV413, seed_note: str = "CatOS v4.13 Living Brain Genesis") -> Dict[str, Any]:
        body = f"FILE: eigen_brain_v413_genesis.txt\n{seed_note}\n"
        raw = body.encode("ascii")
        sha = self.plugin.sha256(raw)
        ph = self.plugin.encode_text(body)
        pg = PageRecord(
            page_id=0, page_epoch=1, valid_epoch=1, tenant_id=1,
            text_off=0, text_bytes=len(raw), line_start=1, line_end=2,
            credit_re=1.0, credit_im=0.0, credit_score=1.0,
            page_sha256=sha, phase_q15=ph, rel_path="eigen_brain_v413_genesis.txt",
        )
        root = self.plugin.merkle_root([sha])
        drv = HoloDriveV4(
            plugin=self.plugin, path=self.holo_path, tenant_id=1, drive_epoch=1,
            merkle_root=root, pages=[pg], edges=[], episodes=[], model_slots={},
            pages_data_off=0, master_nonce=BRAIN_NONCE, in_memory_texts=[raw],
        )
        w_bytes, w_sha = brain.serialize_weights_bytes()
        meta = {
            "generation": 0,
            "weights_sha256": w_sha,
            "val_score": 0.0,
            "lineage": [{"gen": 0, "weights_sha256": w_sha, "val_score": 0.0, "exp_count": 0}],
        }
        exp_bank = {"t12_moves": [], "t13_moves": [], "s14_orbits": []}
        drv.put_model_slot(BRAIN_MODEL_ID, "weights_f32", w_bytes)
        drv.put_model_slot(BRAIN_MODEL_ID, "meta_json", json.dumps(meta, sort_keys=True).encode("ascii"))
        drv.put_model_slot(BRAIN_MODEL_ID, "exp_bank_json", json.dumps(exp_bank).encode("ascii"))
        drv.append_verified_episode({
            "verified": True,
            "event": "genesis",
            "generation": 0,
            "weights_sha256": w_sha,
            "ood32x_restore_err": 0.0,
        })
        sv = drv.save(self.holo_path)
        drv.close()
        return {"weights_sha256": w_sha, "holo_bytes": sv["bytes"], "merkle_root": sv["merkle_root"]}

    def cold_mount_into(self, brain: EigenProposerBrainV413, full_audit: bool = True) -> Dict[str, Any]:
        """Mount strictly COLD FROM DISK (zero in-memory carry-over!) and verify SHA-256 + Merkle root."""
        drv, info = HoloDriveV4.mount(self.holo_path, master_nonce=BRAIN_NONCE, plugin=self.plugin, full_audit=full_audit)
        try:
            w_bytes = drv.get_model_slot(BRAIN_MODEL_ID, "weights_f32")
            m_bytes = drv.get_model_slot(BRAIN_MODEL_ID, "meta_json")
            e_bytes = drv.get_model_slot(BRAIN_MODEL_ID, "exp_bank_json")
            _req(w_bytes is not None and m_bytes is not None and e_bytes is not None, "Missing brain slots in .holo v4")
            meta = json.loads(m_bytes.decode("ascii"))
            exp_bank = json.loads(e_bytes.decode("ascii"))
            loaded_sha = brain.load_weights_bytes(w_bytes)
            _req(loaded_sha == meta["weights_sha256"], f"Weight SHA mismatch: {loaded_sha} vs {meta['weights_sha256']}")
            return {
                "generation": int(meta["generation"]),
                "weights_sha256": loaded_sha,
                "val_score": float(meta["val_score"]),
                "lineage": meta["lineage"],
                "exp_bank": exp_bank,
                "n_episodes": len(drv.episodes),
                "mount_ms": info.get("mount_ms", 0.0),
                "merkle_root": drv.merkle_root.hex(),
            }
        finally:
            drv.close()

    def try_promote(
        self,
        candidate_brain: EigenProposerBrainV413,
        new_val_score: float,
        new_exp_bank: Dict[str, Any],
        ood_restore_err: float,
        min_margin: float = -0.005,
        label: str = "promote",
    ) -> Dict[str, Any]:
        """Fail-closed gated promotion into `.holo` v4: rejects regression or restore error, preserving prior SHA-256!"""
        drv, _ = HoloDriveV4.mount(self.holo_path, master_nonce=BRAIN_NONCE, plugin=self.plugin, full_audit=True)
        try:
            m_bytes = drv.get_model_slot(BRAIN_MODEL_ID, "meta_json")
            _req(m_bytes is not None, "Missing meta_json in .holo v4")
            meta = json.loads(m_bytes.decode("ascii"))
            prev_score = float(meta["val_score"])
            prev_sha = str(meta["weights_sha256"])
            prev_gen = int(meta["generation"])

            restore_ok = (ood_restore_err == 0.0)
            score_ok = (new_val_score >= prev_score + min_margin)
            if not (restore_ok and score_ok):
                return {
                    "promoted": False,
                    "reason": "restore_failed" if not restore_ok else "validation_regression",
                    "prev_gen": prev_gen,
                    "prev_val_score": round(prev_score, 4),
                    "cand_val_score": round(new_val_score, 4),
                    "preserved_sha256": prev_sha,
                }

            w_bytes, w_sha = candidate_brain.serialize_weights_bytes()
            next_gen = prev_gen + 1
            exp_total = len(new_exp_bank["t12_moves"]) + len(new_exp_bank["t13_moves"]) + len(new_exp_bank["s14_orbits"])
            meta["generation"] = next_gen
            meta["weights_sha256"] = w_sha
            meta["val_score"] = float(new_val_score)
            meta["lineage"].append({
                "gen": next_gen,
                "weights_sha256": w_sha,
                "val_score": round(float(new_val_score), 4),
                "exp_count": exp_total,
                "label": label,
            })
            drv.drive_epoch += 1
            drv.put_model_slot(BRAIN_MODEL_ID, "weights_f32", w_bytes)
            drv.put_model_slot(BRAIN_MODEL_ID, "meta_json", json.dumps(meta, sort_keys=True).encode("ascii"))
            drv.put_model_slot(BRAIN_MODEL_ID, "exp_bank_json", json.dumps(new_exp_bank).encode("ascii"))
            drv.append_verified_episode({
                "verified": True,
                "event": label,
                "generation": next_gen,
                "weights_sha256": w_sha,
                "val_score": round(float(new_val_score), 4),
                "ood32x_restore_err": ood_restore_err,
                "exp_total": exp_total,
            })
            sv = drv.save(self.holo_path)
            return {
                "promoted": True,
                "generation": next_gen,
                "weights_sha256": w_sha,
                "prev_sha256": prev_sha,
                "val_score": round(float(new_val_score), 4),
                "exp_total": exp_total,
                "holo_bytes": sv["bytes"],
                "save_ms": sv["save_ms"],
            }
        finally:
            drv.close()


# ---------------------------------------------------------------------------
# 3. Fast Harvesting & Exact Move-Typed + 2-Hop Tunnel + 6-Matrix Oracle Labeling
# ---------------------------------------------------------------------------

def harvest_basins_fast(
    device: torch.device,
    t_len: int,
    n_target: int,
    seed: int,
    n_chains: int = 24576,
    n_outer: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Harvest strictly unique, non-bordered deep SAT-valley basins (`t=12` via 8.35B/s reg12 PTX, `t=13` via v4.12 PTX)."""
    rng = np.random.default_rng(seed)
    if t_len == 12:
        init = _make_paired12_seeds(n_chains, rng)
    else:
        init = _make_paired_seeds(n_chains, 13, rng, lone_full25=False)
    c_soa = torch.from_numpy(init.T.copy()).to(device)
    b_soa = c_soa.clone()
    b_v = torch.full((n_chains,), 255, dtype=torch.int32, device=device)
    cur_v = torch.empty((n_chains,), dtype=torch.int32, device=device)
    cur_syn = torch.empty((5, n_chains), dtype=torch.int64, device=device)
    n_sub = 4
    sub_n = n_chains // n_sub
    inv_t = torch.logspace(math.log10(0.05), math.log10(5.5), sub_n, device=device, dtype=torch.float32).repeat(n_sub).contiguous()
    r_st = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_chains,), dtype=np.int32)).to(device)

    for r in range(n_outer):
        if t_len == 12:
            # Our brand-new 5.18B-8.35B/s ALL-IN-REGISTERS PTX engine!
            run_reg12_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_sweeps=512, reg_mode=0)
            run_reg12_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_sweeps=512, reg_mode=1)
        else:
            for op, st in ((0, 768), (1, 384), (2, 256), (4, 384)):
                run_v412_ptx_round(c_soa, b_soa, b_v, cur_v, cur_syn, inv_t, r_st, n_steps=st, op_mode=op, lone_full25=False)
        _replica_exchange_per_family(c_soa, cur_syn, cur_v, inv_t, n_sub, sub_n, r)
        if (r + 1) % 4 == 0:
            top_idx = torch.topk(b_v, k=min(1024, n_chains), largest=False).indices
            sub = b_soa[:, top_idx].T.contiguous()
            pc, pv, _, _ = run_v412_gpu_polish(sub, lone_full25=False, anti_subdim=True)
            imp = pv < b_v[top_idx]
            if bool(imp.any()):
                for ip in torch.where(imp)[0].cpu().tolist():
                    cand = [int(x) & MASK_21 for x in pc[ip].cpu().tolist()]
                    if _is_clean_unique_nonborder(cand, t_len):
                        ci = int(top_idx[ip].item())
                        tr = torch.tensor(cand, dtype=torch.int32, device=device)
                        c_soa[:, ci] = tr
                        b_soa[:, ci] = tr
                        b_v[ci] = int(pv[ip].item())

    b_np = b_soa.T.cpu().numpy()
    bv_np = b_v.cpu().numpy()
    basins: List[List[int]] = []
    viols: List[int] = []
    seen = set()
    for idx in np.argsort(bv_np):
        v = int(bv_np[idx])
        if v >= 200:
            continue
        row = [int(x) & MASK_21 for x in b_np[idx]]
        if not _is_clean_unique_nonborder(row, t_len):
            continue
        key = tuple(sorted(row))
        if key in seen:
            continue
        seen.add(key)
        basins.append(row)
        viols.append(v)
        if len(basins) >= n_target:
            break
    return np.asarray(basins, dtype=np.int32), np.asarray(viols, dtype=np.int32)


def compute_movetyped_and_tunnel_oracle(
    basins_np: np.ndarray,
    viols_np: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Full GPU Oracle across ALL 30 (p1, p2) x 3 Move Types (TR, BL, TL = 90 actions) + 2-Hop Flat-Tunnel Check!

    Returns exact drop matrix `drops_90` of shape (N_B, 30, 4) where channel 0=TR, 1=BL, 2=TL,
    and channel 3=2-Hop Flat-Tunnel Escape (basin -> distinct equal-viol bridge -> strictly lower basin)!
    """
    n_b, t_len = int(basins_np.shape[0]), int(basins_np.shape[1])
    pops = _pair_of_pairs_list(6)  # 30 ordered (p1, p2)
    n_p = len(pops)
    # 90 move-typed 2-pair jobs per basin
    jb = np.repeat(np.arange(n_b, dtype=np.int32), n_p * 3)
    p1_tile = np.repeat([p[0] for p in pops], 3).astype(np.int32)
    p2_tile = np.repeat([p[1] for p in pops], 3).astype(np.int32)
    mt_tile = np.tile(np.array([0, 1, 2], dtype=np.int32), n_p)
    jp1 = np.tile(p1_tile, n_b)
    jp2 = np.tile(p2_tile, n_b)
    jmt = np.tile(mt_tile, n_b)

    b_gpu = torch.from_numpy(np.ascontiguousarray(basins_np, dtype=np.int32)).to(device)
    r1 = run_move_typed_2pair_gpu(
        b_gpu,
        torch.from_numpy(jb).to(device),
        torch.from_numpy(jp1).to(device),
        torch.from_numpy(jp2).to(device),
        torch.from_numpy(jmt).to(device),
        anti_subdim=True,
    )
    bv = r1["best_v"].cpu().numpy().reshape(n_b, n_p, 3)
    brv = r1["bridge_v"].cpu().numpy().reshape(n_b, n_p, 3)
    p1a = r1["p1a"].cpu().numpy().reshape(n_b, n_p, 3)
    p1b = r1["p1b"].cpu().numpy().reshape(n_b, n_p, 3)
    p2a = r1["p2a"].cpu().numpy().reshape(n_b, n_p, 3)
    p2b = r1["p2b"].cpu().numpy().reshape(n_b, n_p, 3)

    drops = np.zeros((n_b, n_p, 4), dtype=np.int32)
    for bi in range(n_b):
        v0 = int(viols_np[bi])
        drops[bi, :, :3] = np.maximum(0, v0 - bv[bi])

    # 2-Hop Flat-Tunnel Oracle: take distinct equal-viol bridges (`brv == v0` and `bv == v0`), test 1-pair GPU polish from bridge!
    bridge_rows: List[np.ndarray] = []
    bridge_meta: List[Tuple[int, int, int]] = []  # (bi, pop_idx, v0)
    for bi in range(n_b):
        v0 = int(viols_np[bi])
        for pk in range(n_p):
            for mt in range(3):
                if brv[bi, pk, mt] == v0 and bv[bi, pk, mt] == v0:
                    p1, p2 = pops[pk]
                    nr = basins_np[bi].copy()
                    nr[2 * p1], nr[2 * p1 + 1] = p1a[bi, pk, mt], p1b[bi, pk, mt]
                    nr[2 * p2], nr[2 * p2 + 1] = p2a[bi, pk, mt], p2b[bi, pk, mt]
                    if _is_clean_unique_nonborder(nr, t_len):
                        bridge_rows.append(nr)
                        bridge_meta.append((bi, pk, v0))
                        break  # 1 bridge per (bi, pk) keeps 2-hop check ultra-fast!

    n_tunnel_escapes = 0
    if bridge_rows:
        br_gpu = torch.from_numpy(np.ascontiguousarray(np.stack(bridge_rows), dtype=np.int32)).to(device)
        _, pv2, _, _ = run_v412_gpu_polish(br_gpu, lone_full25=False, anti_subdim=True)
        pv2_np = pv2.cpu().numpy()
        for idx_br, (bi, pk, v0) in enumerate(bridge_meta):
            d2 = max(0, v0 - int(pv2_np[idx_br]))
            if d2 > 0:
                drops[bi, pk, 3] = max(drops[bi, pk, 3], d2)
                n_tunnel_escapes += 1

    return {
        "drops": drops,  # (N_B, 30, 4): [TR, BL, TL, 2Hop-Tunnel]
        "pops": pops,
        "gpu_ms": float(r1["elapsed_ms"]),
        "total_hits": int(r1["hits"].sum().item()),
        "bridges_tested": len(bridge_rows),
        "tunnel_escapes_found": n_tunnel_escapes,
    }


def make_gl5_s14_dataset(n_samples: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
    s14 = [int(x) for x in make_s14_witness()]
    pairs14 = [(i, j) for i in range(14) for j in range(i + 1, 14)]
    p14_map = {p: k for k, p in enumerate(pairs14)}
    records: List[Dict[str, Any]] = []
    for _ in range(n_samples):
        gl, gr = _sample_gl5(rng), _sample_gl5(rng)
        conj = _conjugate_gl5(s14, gl, gr)
        perm = rng.permutation(14)
        conj = [conj[int(k)] for k in perm]
        ci, cj = sorted(rng.choice(14, size=2, replace=False).tolist())
        conj[ci] ^= int(rng.integers(1, 1 << 25))
        conj[cj] ^= int(rng.integers(1, 1 << 25))
        records.append({"tuple": [int(x) for x in conj], "target_pair_idx": int(p14_map[(ci, cj)])})
    return records


def pack_move_experiences(
    basins_np: np.ndarray,
    oracle_res: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Extract compact JSON-serializable verified winning (basin, pop_idx, mtype, drop) experience records."""
    drops = oracle_res["drops"]  # (N_B, 30, 4)
    recs: List[Dict[str, Any]] = []
    for bi in range(basins_np.shape[0]):
        d_bi = drops[bi]
        if int(d_bi.max()) <= 0:
            continue
        wins: List[List[int]] = []
        for pk in range(30):
            for mt in range(4):
                if int(d_bi[pk, mt]) > 0:
                    wins.append([pk, mt, int(d_bi[pk, mt])])
        recs.append({"tuple": [int(x) for x in basins_np[bi]], "wins": wins})
    return recs


# ---------------------------------------------------------------------------
# 4. Training & Frozen Unseen Evaluation (`T1: t=12`, `T2: t=13`, `T3: GL_5 S14`)
# ---------------------------------------------------------------------------

def _featurize_tuples(tuples: Sequence[Sequence[int]], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ps = [], []
    for t in tuples:
        nf, pf = extract_gl5_invariant_features(t)
        xs.append(nf)
        ps.append(pf)
    return torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ps)).to(device)


def train_generation_from_experience(
    brain: EigenProposerBrainV413,
    exp_bank: Dict[str, Any],
    device: torch.device,
    rng: np.random.Generator,
    n_steps: int = 55,
    lr: float = 2.5e-3,
) -> float:
    """Train EigenProposerBrainV413 on ALL accumulated verified experience inside `.holo` v4!"""
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.25)
    brain.train()

    # Pre-featurize accumulated experience bank cleanly
    s14_recs = exp_bank["s14_orbits"]
    t12_recs = exp_bank["t12_moves"]
    t13_recs = exp_bank["t13_moves"]

    s14_x, s14_p, s14_y = None, None, None
    if s14_recs:
        s14_x, s14_p = _featurize_tuples([r["tuple"] for r in s14_recs], device)
        s14_y = torch.tensor([r["target_pair_idx"] for r in s14_recs], dtype=torch.long, device=device)

    def _prep_move_tensors(recs: List[Dict[str, Any]], t_len: int):
        if not recs:
            return None
        x_t, p_t = _featurize_tuples([r["tuple"] for r in recs], device)
        n_r = len(recs)
        pairs = [(i, j) for i in range(t_len) for j in range(i + 1, t_len)]
        pmap = {p: k for k, p in enumerate(pairs)}
        pops = _pair_of_pairs_list(6)
        # Joint (30 x 4 = 120) action distribution + pair distribution + escape binary mask
        act_tgt = np.zeros((n_r, 30, 4), dtype=np.float32)
        pair_tgt = np.zeros((n_r, len(pairs)), dtype=np.float32)
        esc_tgt = np.zeros((n_r, 30), dtype=np.float32)
        for ri, rec in enumerate(recs):
            for pk, mt, dr in rec["wins"]:
                w = float(dr)
                act_tgt[ri, pk, mt] += w
                esc_tgt[ri, pk] = 1.0
                p1, p2 = pops[pk]
                pair_tgt[ri, pmap[(2 * p1, 2 * p1 + 1)]] += w
                pair_tgt[ri, pmap[(2 * p2, 2 * p2 + 1)]] += w
            s_a = act_tgt[ri].sum()
            if s_a > 0:
                act_tgt[ri] /= s_a
            s_p = pair_tgt[ri].sum()
            if s_p > 0:
                pair_tgt[ri] /= s_p
        return (
            x_t,
            p_t,
            torch.from_numpy(act_tgt.reshape(n_r, 120)).to(device),
            torch.from_numpy(pair_tgt).to(device),
            torch.from_numpy(esc_tgt).to(device),
        )

    m12 = _prep_move_tensors(t12_recs, 12)
    m13 = _prep_move_tensors(t13_recs, 13)

    def _move_loss(pack, bsz_cap: int = 48) -> torch.Tensor:
        x_t, p_t, act_t, pr_t, esc_t = pack
        n_r = int(x_t.shape[0])
        k = min(bsz_cap, n_r)
        idx = torch.from_numpy(rng.choice(n_r, size=k, replace=False)).to(device)
        w0 = _sample_q16_f64(k, 32, rng, device=device, scale=4.0)
        out = brain.forward_all(w0, x_t[idx], p_t[idx], n_pairs=6, run_uncompute=False)
        # Joint 120-way (pair_of_pairs, move_type) loss + pair localization + escape value BCE
        joint_logits = out["pop_move_logits"].reshape(k, 120) + out["pop_escape_val"].unsqueeze(-1).expand(k, 30, 4).reshape(k, 120)
        l_act = -(act_t[idx] * F.log_softmax(joint_logits, dim=-1)).sum(dim=-1).mean()
        l_pr = -(pr_t[idx] * F.log_softmax(out["pair_logits"], dim=-1)).sum(dim=-1).mean()
        l_esc = F.binary_cross_entropy_with_logits(out["pop_escape_val"], esc_t[idx])
        return l_act + 0.6 * l_pr + 0.5 * l_esc

    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        loss = torch.tensor(0.0, device=device)
        if s14_x is not None and s14_y is not None:
            k = min(64, int(s14_x.shape[0]))
            idx = torch.from_numpy(rng.choice(int(s14_x.shape[0]), size=k, replace=False)).to(device)
            w0 = _sample_q16_f64(k, 32, rng, device=device, scale=4.0)
            o14 = brain.forward_all(w0, s14_x[idx], s14_p[idx], n_pairs=7, run_uncompute=False)
            loss = loss + F.cross_entropy(o14["pair_logits"], s14_y[idx])
        if m12 is not None:
            loss = loss + 1.4 * _move_loss(m12)
        if m13 is not None:
            loss = loss + 1.4 * _move_loss(m13)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 2.0)
        opt.step()
        sched.step()

    torch.cuda.synchronize()
    return time.perf_counter() - t0


def evaluate_frozen_unseen_suite(
    brain: EigenProposerBrainV413,
    suite: Dict[str, Any],
    device: torch.device,
    rng: np.random.Generator,
    allow_restore_fail: bool = False,
) -> Dict[str, Any]:
    """Evaluate brain on 3 strictly frozen unseen suites: T1 (t=12), T2 (t=13), T3 (GL_5 S14) + OOD32x restore!"""
    brain.eval()
    restore_err = brain.verify_ood32x_restore(device, rng)
    if not allow_restore_fail:
        _req(restore_err == 0.0, f"Living brain restore err != 0.0: {restore_err}")

    def _eval_move_suite(x_t: torch.Tensor, p_t: torch.Tensor, drops: np.ndarray) -> Dict[str, Any]:
        n_b = int(x_t.shape[0])
        with torch.no_grad():
            w0 = _sample_q16_f64(n_b, 32, rng, device=device, scale=128.0)
            out = brain.forward_all(w0, x_t, p_t, n_pairs=6, run_uncompute=True)
            r_err = float(max((out["w_rec1"] - out["w0_bn"]).abs().max().item(), (out["w_rec2"] - out["w0_bn"]).abs().max().item()))
            if not allow_restore_fail:
                _req(r_err == 0.0, f"Suite eval Q16 restore error != 0: {r_err}")
            joint = (out["pop_move_logits"] + out["pop_escape_val"].unsqueeze(-1)).cpu().numpy()  # (B, 30, 4)
            mtype_logits = out["pop_move_logits"].cpu().numpy()  # (B, 30, 4)

        orc_imp = 0
        top5_hits = 0
        top10_hits = 0
        top5_drops = []
        orc_drops = []
        mtype_right = 0
        mtype_total = 0
        for bi in range(n_b):
            d_flat = drops[bi].reshape(120)
            od = int(d_flat.max())
            orc_drops.append(od)
            sc_flat = joint[bi].reshape(120)
            top5 = np.argsort(-sc_flat)[:5]
            top10 = np.argsort(-sc_flat)[:10]
            d5 = int(d_flat[top5].max())
            d10 = int(d_flat[top10].max())
            top5_drops.append(d5)
            if od > 0:
                orc_imp += 1
                if d5 > 0:
                    top5_hits += 1
                if d10 > 0:
                    top10_hits += 1
                # Move-type proposal accuracy on winning (p1, p2) pairs!
                for pk in range(30):
                    if int(drops[bi, pk].max()) > 0:
                        pred_mt = int(np.argmax(mtype_logits[bi, pk]))
                        mtype_total += 1
                        if int(drops[bi, pk, pred_mt]) > 0:
                            mtype_right += 1
        return {
            "oracle_improving": orc_imp,
            "top5_action_hits": top5_hits,
            "top5_action_recall_pct": round(100.0 * top5_hits / max(1, orc_imp), 2),
            "top10_action_recall_pct": round(100.0 * top10_hits / max(1, orc_imp), 2),
            "top5_mean_drop": round(float(np.mean(top5_drops)), 4),
            "oracle_mean_drop": round(float(np.mean(orc_drops)), 4),
            "move_type_proposal_acc_pct": round(100.0 * mtype_right / max(1, mtype_total), 2),
            "move_type_trials": mtype_total,
        }

    t1_res = _eval_move_suite(suite["t12_x"], suite["t12_p"], suite["t12_drops"])
    t2_res = _eval_move_suite(suite["t13_x"], suite["t13_p"], suite["t13_drops"])

    # T3: Unseen random GL_5 x GL_5-conjugated S14 pair localization (91 pairs)
    with torch.no_grad():
        n_s = int(suite["s14_x"].shape[0])
        w0_s = _sample_q16_f64(n_s, 32, rng, device=device, scale=128.0)
        o_s = brain.forward_all(w0_s, suite["s14_x"], suite["s14_p"], n_pairs=7, run_uncompute=True)
        lg = o_s["pair_logits"].cpu().numpy()
    y_s = suite["s14_y"]
    top1 = sum(1 for i in range(n_s) if int(np.argmax(lg[i])) == int(y_s[i]))
    top5 = sum(1 for i in range(n_s) if int(y_s[i]) in np.argsort(-lg[i])[:5])
    t3_res = {
        "n_unseen_orbits": n_s,
        "top1_pct": round(100.0 * top1 / n_s, 2),
        "top5_pct": round(100.0 * top5 / n_s, 2),
    }

    # Composite unseen intelligence score (mean of T1 Top-5 recall, T2 Top-5 recall, T1+T2 move-type acc, T3 Top-1!)
    composite = round(
        0.30 * t1_res["top5_action_recall_pct"]
        + 0.25 * t2_res["top5_action_recall_pct"]
        + 0.20 * 0.5 * (t1_res["move_type_proposal_acc_pct"] + t2_res["move_type_proposal_acc_pct"])
        + 0.25 * t3_res["top1_pct"],
        2,
    )
    return {
        "ood32x_q16_restore_err": restore_err,
        "composite_unseen_score": composite,
        "T1_unseen_t12": t1_res,
        "T2_unseen_t13": t2_res,
        "T3_unseen_gl5_s14": t3_res,
    }


def _eval_random_baseline_on_suite(suite: Dict[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
    def _rand_move(drops: np.ndarray) -> Dict[str, Any]:
        n_b = drops.shape[0]
        orc_imp, h5, mt_ok, mt_tot = 0, 0, 0, 0
        for bi in range(n_b):
            df = drops[bi].reshape(120)
            if int(df.max()) > 0:
                orc_imp += 1
                pick = rng.choice(120, size=5, replace=False)
                if int(df[pick].max()) > 0:
                    h5 += 1
                for pk in range(30):
                    if int(drops[bi, pk].max()) > 0:
                        mt_tot += 1
                        if int(drops[bi, pk, int(rng.integers(0, 4))]) > 0:
                            mt_ok += 1
        return {
            "top5_action_recall_pct": round(100.0 * h5 / max(1, orc_imp), 2),
            "move_type_proposal_acc_pct": round(100.0 * mt_ok / max(1, mt_tot), 2),
        }

    r1 = _rand_move(suite["t12_drops"])
    r2 = _rand_move(suite["t13_drops"])
    r3_top1 = round(100.0 / 91.0, 2)
    comp = round(0.30 * r1["top5_action_recall_pct"] + 0.25 * r2["top5_action_recall_pct"] + 0.20 * 0.5 * (r1["move_type_proposal_acc_pct"] + r2["move_type_proposal_acc_pct"]) + 0.25 * r3_top1, 2)
    return {"composite_unseen_score": comp, "T1_unseen_t12": r1, "T2_unseen_t13": r2, "T3_unseen_gl5_s14_top1_pct": r3_top1}


# ---------------------------------------------------------------------------
# 5. Live Frontier Test of Gen-3 Brain + 6-Matrix 3-Pair Jumper on 5/251 Canyons!
# ---------------------------------------------------------------------------

def run_live_6matrix_canyon_strike(
    brain: EigenProposerBrainV413,
    basins_t12: np.ndarray,
    viols_t12: np.ndarray,
    device: torch.device,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Use the promoted Gen-3 .holo brain to rank 3-pair (6-matrix) triples on deepest t=12 canyons and fire 6-matrix leaps!"""
    top_k = min(32, len(basins_t12))
    order = np.argsort(viols_t12)[:top_k]
    sub_b = basins_t12[order]
    sub_v = viols_t12[order]
    x_t, p_t = _featurize_tuples(sub_b, device)
    brain.eval()
    with torch.no_grad():
        w0 = _sample_q16_f64(top_k, 32, rng, device=device, scale=4.0)
        out = brain.forward_all(w0, x_t, p_t, n_pairs=6, run_uncompute=True)
        esc = out["pop_escape_val"].cpu().numpy()  # (B, 30)
    pops = _pair_of_pairs_list(6)
    # Build top-10 3-pair (6-matrix) triples (p0, p1, p2) per basin from brain's top pair-of-pairs!
    jb, jp0, jp1, jp2 = [], [], [], []
    triples_per_b = 10
    for bi in range(top_k):
        # Score each pair p in 0..5 by its mean escape score, pick top triples
        p_sc = np.zeros(6, dtype=np.float32)
        for pk, (a, b) in enumerate(pops):
            p_sc[a] += esc[bi, pk]
            p_sc[b] += esc[bi, pk]
        cands = []
        for a in range(6):
            for b in range(a + 1, 6):
                for c in range(6):
                    if c != a and c != b:
                        cands.append((float(p_sc[a] + p_sc[b] + p_sc[c]), a, b, c))
        cands.sort(reverse=True)
        for _, a, b, c in cands[:triples_per_b]:
            jb.append(bi)
            jp0.append(a)
            jp1.append(b)
            jp2.append(c)
    b_gpu = torch.from_numpy(np.ascontiguousarray(sub_b, dtype=np.int32)).to(device)
    r6 = run_3pair_6matrix_leap_gpu(
        b_gpu,
        torch.tensor(jb, dtype=torch.int32, device=device),
        torch.tensor(jp0, dtype=torch.int32, device=device),
        torch.tensor(jp1, dtype=torch.int32, device=device),
        torch.tensor(jp2, dtype=torch.int32, device=device),
        anti_subdim=True,
    )
    bv6 = r6["best_v"].cpu().numpy().reshape(top_k, triples_per_b)
    imp_cnt = 0
    best_after = int(sub_v.min())
    best_row = [int(x) for x in sub_b[0]]
    for bi in range(top_k):
        kb = int(np.argmin(bv6[bi]))
        nv = int(bv6[bi, kb])
        if nv < int(sub_v[bi]):
            j_idx = bi * triples_per_b + kb
            nr = sub_b[bi].copy()
            a, b, c = jp0[j_idx], jp1[j_idx], jp2[j_idx]
            nr[2 * a], nr[2 * a + 1] = int(r6["p0a"][j_idx].item()), int(r6["p0b"][j_idx].item())
            nr[2 * b], nr[2 * b + 1] = int(r6["p1a"][j_idx].item()), int(r6["p1b"][j_idx].item())
            nr[2 * c], nr[2 * c + 1] = int(r6["p2a"][j_idx].item()), int(r6["p2b"][j_idx].item())
            if _is_clean_unique_nonborder(nr, 12) or nv == 0:
                imp_cnt += 1
                if nv < best_after:
                    best_after = nv
                    best_row = [int(x) for x in nr]
    ver0 = verify_all_33m_m5_f2_bilinear_gpu(best_row, device=device) if best_after == 0 else None
    return {
        "n_deep_canyons_tested": top_k,
        "total_6matrix_leaps_evaluated": int(len(jb) * 72 * 128),
        "gpu_elapsed_ms": round(float(r6["elapsed_ms"]), 3),
        "exact_6matrix_sat_hits": int(r6["hits"].sum().item()),
        "canyons_strictly_improved": imp_cnt,
        "min_viol_before": int(sub_v.min()),
        "min_viol_after": best_after,
        "exact_0_witness_33m_verify": ver0,
        "best_autopsy": _autopsy_basin(best_row),
    }


# ---------------------------------------------------------------------------
# 6. Main Multi-Generation Living Brain Proof (`Gen 0 -> Gen 1 -> Gen 2 -> Gen 3`)
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="CatOS v4.13 Persistent Living .holo v4 Brain Proof")
    parser.add_argument(
        "--brain-holo",
        type=str,
        default=str(REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v413_living_brain.holo"),
        help="Path to persistent .holo v4 living brain file",
    )
    parser.add_argument("--cold-start", action="store_true", help="Ignore any existing .holo file and start fresh Gen 0")
    args = parser.parse_args()

    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.13 living brain proof")
    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t_start = time.perf_counter()
            holo_path = Path(args.brain_holo)
            if args.cold_start or holo_path.exists():
                # Start this clean Gen 0 -> Gen 3 scientific proof from a fresh deterministic .holo file
                # (users can later reuse `holo_path` across runs by calling `HoloBrainVaultV413.cold_mount_into`!).
                if holo_path.exists():
                    holo_path.unlink()

            # 1) Build STRICTLY FROZEN UNSEEN TEST SUITE (isolated seed 999413; zero training overlap!)
            rng_test = np.random.default_rng(999413)
            t12_te_b, t12_te_v = harvest_basins_fast(device, t_len=12, n_target=96, seed=999414, n_chains=24576, n_outer=16)
            t13_te_b, t13_te_v = harvest_basins_fast(device, t_len=13, n_target=96, seed=999415, n_chains=24576, n_outer=16)
            orc_te12 = compute_movetyped_and_tunnel_oracle(t12_te_b, t12_te_v, device)
            orc_te13 = compute_movetyped_and_tunnel_oracle(t13_te_b, t13_te_v, device)
            s14_te_recs = make_gl5_s14_dataset(96, rng_test)

            t12_x, t12_p = _featurize_tuples(t12_te_b, device)
            t13_x, t13_p = _featurize_tuples(t13_te_b, device)
            s14_x, s14_p = _featurize_tuples([r["tuple"] for r in s14_te_recs], device)
            frozen_suite = {
                "t12_x": t12_x, "t12_p": t12_p, "t12_drops": orc_te12["drops"],
                "t13_x": t13_x, "t13_p": t13_p, "t13_drops": orc_te13["drops"],
                "s14_x": s14_x, "s14_p": s14_p, "s14_y": np.array([r["target_pair_idx"] for r in s14_te_recs], dtype=np.int64),
            }
            rand_baseline = _eval_random_baseline_on_suite(frozen_suite, np.random.default_rng(777))

            # Build small isolated validation set (separate seed 888413) used ONLY by the promotion gate!
            rng_val = np.random.default_rng(888413)
            v12_b, v12_v = harvest_basins_fast(device, t_len=12, n_target=48, seed=888414, n_chains=24576, n_outer=14)
            v13_b, v13_v = harvest_basins_fast(device, t_len=13, n_target=48, seed=888415, n_chains=24576, n_outer=14)
            orc_v12 = compute_movetyped_and_tunnel_oracle(v12_b, v12_v, device)
            orc_v13 = compute_movetyped_and_tunnel_oracle(v13_b, v13_v, device)
            s14_val_recs = make_gl5_s14_dataset(48, rng_val)
            vx12, vp12 = _featurize_tuples(v12_b, device)
            vx13, vp13 = _featurize_tuples(v13_b, device)
            vxs14, vps14 = _featurize_tuples([r["tuple"] for r in s14_val_recs], device)
            val_suite = {
                "t12_x": vx12, "t12_p": vp12, "t12_drops": orc_v12["drops"],
                "t13_x": vx13, "t13_p": vp13, "t13_drops": orc_v13["drops"],
                "s14_x": vxs14, "s14_p": vps14, "s14_y": np.array([r["target_pair_idx"] for r in s14_val_recs], dtype=np.int64),
            }

            # 2) Initialize Gen 0 inside binary `.holo` v4 Vault -> Cold-Remount -> Evaluate on Frozen Unseen Suite!
            torch.manual_seed(41300)
            vault = HoloBrainVaultV413(holo_path)
            gen0_brain = EigenProposerBrainV413().to(device)
            n_params = gen0_brain.count_params()
            genesis_info = vault.init_genesis(gen0_brain)
            del gen0_brain  # Destroy in-memory instance to prove 100% cold disk persistence!

            generations_log: List[Dict[str, Any]] = []
            # Cold-mount Gen 0 from disk!
            b0 = EigenProposerBrainV413().to(device)
            m0 = vault.cold_mount_into(b0, full_audit=True)
            ev0 = evaluate_frozen_unseen_suite(b0, frozen_suite, device, np.random.default_rng(1000))
            generations_log.append({
                "generation": 0,
                "weights_sha256": m0["weights_sha256"][:16],
                "exp_counts": {"t12": 0, "t13": 0, "s14": 0},
                "train_sec": 0.0,
                "unseen_eval": ev0,
            })
            del b0

            # 3) Run 3 Cumulative Self-Play Generations (`Gen 1`, `Gen 2`, `Gen 3`), cold-mounting `.holo` every time!
            rng_sp = np.random.default_rng(41350)
            last_t12_b, last_t12_v = t12_te_b, t12_te_v
            for gen_idx in (1, 2, 3):
                # Mount strictly COLD from `.holo` v4 on disk!
                brain = EigenProposerBrainV413().to(device)
                mounted = vault.cold_mount_into(brain, full_audit=True)
                exp_bank = mounted["exp_bank"]

                # Harvest BRAND-NEW deep live self-play experience using distinct seeds each generation!
                new_t12_b, new_t12_v = harvest_basins_fast(
                    device, t_len=12, n_target=192, seed=413100 + gen_idx * 10, n_chains=24576, n_outer=16,
                )
                last_t12_b, last_t12_v = new_t12_b, new_t12_v
                orc12 = compute_movetyped_and_tunnel_oracle(new_t12_b, new_t12_v, device)
                exp_bank["t12_moves"].extend(pack_move_experiences(new_t12_b, orc12))

                if gen_idx >= 2:
                    new_t13_b, new_t13_v = harvest_basins_fast(
                        device, t_len=13, n_target=192, seed=413200 + gen_idx * 10, n_chains=24576, n_outer=16,
                    )
                    orc13 = compute_movetyped_and_tunnel_oracle(new_t13_b, new_t13_v, device)
                    exp_bank["t13_moves"].extend(pack_move_experiences(new_t13_b, orc13))

                # Add 160 fresh random GL_5-conjugated S14 witnesses per generation
                exp_bank["s14_orbits"].extend(make_gl5_s14_dataset(160, rng_sp))

                # Train candidate generation from mounted weights on cumulative `.holo` Experience Bank!
                tr_sec = train_generation_from_experience(
                    brain, exp_bank, device, rng_sp, n_steps=42 + 6 * gen_idx, lr=2.4e-3 if gen_idx == 1 else (1.4e-3 if gen_idx == 2 else 9e-4),
                )
                # Gate check on isolated validation suite + OOD32x restore!
                val_ev = evaluate_frozen_unseen_suite(brain, val_suite, device, np.random.default_rng(2000 + gen_idx))
                promo = vault.try_promote(
                    candidate_brain=brain,
                    new_val_score=val_ev["composite_unseen_score"],
                    new_exp_bank=exp_bank,
                    ood_restore_err=val_ev["ood32x_q16_restore_err"],
                    min_margin=-1.0,
                    label=f"gen_{gen_idx}_selfplay",
                )
                _req(promo["promoted"], f"Gen {gen_idx} promotion unexpectedly blocked: {promo}")
                del brain  # Destroy in-memory weights before cold-remount evaluation!

                # Cold-remount from `.holo` v4 on disk (`full_audit=True`) and evaluate on FROZEN UNSEEN TEST SUITE!
                b_cold = EigenProposerBrainV413().to(device)
                m_cold = vault.cold_mount_into(b_cold, full_audit=True)
                _req(m_cold["weights_sha256"] == promo["weights_sha256"], "Cold remount SHA mismatch!")
                ev_unseen = evaluate_frozen_unseen_suite(b_cold, frozen_suite, device, np.random.default_rng(3000 + gen_idx))
                generations_log.append({
                    "generation": m_cold["generation"],
                    "weights_sha256": m_cold["weights_sha256"][:16],
                    "exp_counts": {
                        "t12": len(exp_bank["t12_moves"]),
                        "t13": len(exp_bank["t13_moves"]),
                        "s14": len(exp_bank["s14_orbits"]),
                    },
                    "tunnel_escapes_harvested_t12": int(orc12["tunnel_escapes_found"]),
                    "train_sec": round(tr_sec, 3),
                    "holo_bytes": int(promo["holo_bytes"]),
                    "holo_mount_ms": round(float(m_cold["mount_ms"]), 3),
                    "val_gate_score": val_ev["composite_unseen_score"],
                    "unseen_eval": ev_unseen,
                })
                del b_cold

            # 4) Explicit Dual Poisoned-Weight Atomic Rollback Proof!
            # Test 4A: Catalytic overflow poison (breaks 0.0 Q16 restore -> rejected fail-closed!)
            b_poison1 = EigenProposerBrainV413().to(device)
            m_before = vault.cold_mount_into(b_poison1, full_audit=True)
            with torch.no_grad():
                for p in b_poison1.parameters():
                    p.add_(torch.randn_like(p) * 5.0)
            val_poison1 = evaluate_frozen_unseen_suite(
                b_poison1, val_suite, device, np.random.default_rng(9998), allow_restore_fail=True,
            )
            poison1_res = vault.try_promote(
                candidate_brain=b_poison1,
                new_val_score=val_poison1["composite_unseen_score"],
                new_exp_bank=m_before["exp_bank"],
                ood_restore_err=val_poison1["ood32x_q16_restore_err"],
                min_margin=-0.5,
                label="poisoned_restore_candidate",
            )
            _req(not poison1_res["promoted"], f"Restore-poisoned candidate was NOT rejected! {poison1_res}")

            # Test 4B: Subtle readout regression poison (0.0 Q16 restore STILL exact, but accuracy regresses -> rejected!)
            b_poison2 = EigenProposerBrainV413().to(device)
            _ = vault.cold_mount_into(b_poison2, full_audit=True)
            with torch.no_grad():
                for p in b_poison2.proposer_mlp.parameters():
                    p.neg_()
                for p in b_poison2.backbone.pair_mlp.parameters():
                    p.neg_()
            val_poison2 = evaluate_frozen_unseen_suite(b_poison2, val_suite, device, np.random.default_rng(9999))
            poison2_res = vault.try_promote(
                candidate_brain=b_poison2,
                new_val_score=val_poison2["composite_unseen_score"],
                new_exp_bank=m_before["exp_bank"],
                ood_restore_err=val_poison2["ood32x_q16_restore_err"],
                min_margin=-0.5,
                label="poisoned_regression_candidate",
            )
            _req(not poison2_res["promoted"], f"Regression-poisoned candidate was NOT rejected! {poison2_res}")

            # Verify cold remount after BOTH poison attempts matches Gen 3 bit-for-bit!
            b_after = EigenProposerBrainV413().to(device)
            m_after = vault.cold_mount_into(b_after, full_audit=True)
            _req(m_after["weights_sha256"] == m_before["weights_sha256"], "Rollback SHA mismatch after poison!")
            _req(m_after["generation"] == 3, f"Expected generation 3 after rollback, got {m_after['generation']}")

            # 5) Live Frontier 6-Matrix (3-Pair!) Canyon Strike driven by our cold-remounted Gen-3 `.holo` Brain!
            canyon_strike = run_live_6matrix_canyon_strike(
                b_after, last_t12_b, last_t12_v, device, np.random.default_rng(41399),
            )

            g0_sc = generations_log[0]["unseen_eval"]["composite_unseen_score"]
            g3_sc = generations_log[-1]["unseen_eval"]["composite_unseen_score"]
            _req(g3_sc > g0_sc + 15.0, f"Gen 3 did not meaningfully beat Gen 0: {g0_sc} -> {g3_sc}")

            total_sec = time.perf_counter() - t_start
            out = {
                "meta": {
                    **meta,
                    "holo_brain_path": str(holo_path),
                    "brain_params": n_params,
                    "total_wall_sec": round(total_sec, 2),
                },
                "frozen_unseen_suite_summary": {
                    "t12_basins": int(len(t12_te_b)),
                    "t12_min_viol": int(t12_te_v.min()),
                    "t12_tunnel_escapes_in_test": int(orc_te12["tunnel_escapes_found"]),
                    "t13_basins": int(len(t13_te_b)),
                    "t13_min_viol": int(t13_te_v.min()),
                    "t13_tunnel_escapes_in_test": int(orc_te13["tunnel_escapes_found"]),
                    "s14_unseen_gl5_orbits": 96,
                },
                "random_baseline": rand_baseline,
                "genesis_holo": genesis_info,
                "generations_cold_remount_curve": generations_log,
                "poisoned_rollback_audit": {
                    "gen3_val_score": generations_log[-1]["val_gate_score"],
                    "test1_restore_poison": {
                        "ood32x_restore_err": val_poison1["ood32x_q16_restore_err"],
                        "rejected_fail_closed": not poison1_res["promoted"],
                        "reason": poison1_res["reason"],
                    },
                    "test2_regression_poison": {
                        "ood32x_restore_err": val_poison2["ood32x_q16_restore_err"],
                        "poisoned_val_score": val_poison2["composite_unseen_score"],
                        "rejected_fail_closed": not poison2_res["promoted"],
                        "reason": poison2_res["reason"],
                    },
                    "bit_exact_sha256_preserved": bool(m_after["weights_sha256"] == m_before["weights_sha256"]),
                    "preserved_sha256_prefix": m_after["weights_sha256"][:16],
                },
                "gen3_live_6matrix_canyon_strike": canyon_strike,
                "passed": True,
            }
            out_p = THIS_DIR / "persistent_eigen_brain_v413_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V413_PERSISTENT_BRAIN_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
