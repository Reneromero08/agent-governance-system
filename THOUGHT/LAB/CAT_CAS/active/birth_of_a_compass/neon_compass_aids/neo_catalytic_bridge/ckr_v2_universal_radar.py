#!/usr/bin/env python3
"""ckr_v2_universal_radar.py - ONE Universal EigenBuddy Probe-Gain Radar + Gated Sleep Consolidation (0% GPU).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave61_63_ckr_v2_master.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Replace 6 hardcoded toy heads with ONE universal complex-phase probe-gain/wall radar over real CatalyticCoreV2 + NativeEigenCoreV2, updated strictly via between-wave gated sleep consolidation on real logged CkrExperienceRecords
BRANCH_STATUS: OPEN
OFF_MOONSHOT: empirical CKR v2 gated sleep-consolidation verification outside Wall-2 formal crossing claims

CONSTRUCTION INPUTS: read-only real CatalyticCoreV2 + NativeEigenCoreV2 cores (EIGEN_HOLO),
  strictly real verified CkrExperienceRecords logged passively during Waves 61-62 (0 synthetic rows!).
VERIFICATION INPUTS: strictly unseen Wave 63 prospective probe pools vs Random, Torus-Similarity,
  and Linear Ridge baselines, exact CatalyticFeistelV2.feistel_inverse() check, and poisoned rollback.
"""
from __future__ import annotations

import copy
import hashlib
import io
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parents[4]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from EIGEN_HOLO.eigen_buddy.core.catalytic_core_v2 import CatalyticCoreV2  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402

from ckr_v2_kernel import CKR_TORUS_DIM, CkrExperienceRecord, CkrV2Runtime  # noqa: E402


def _q15_to_complex_chunk(q15: Sequence[int], d_out: int) -> torch.Tensor:
    """Fold raw 128-dim Q15 phase vector onto unit-circle complex phasors of dimension d_out (NO answer features!)."""
    arr = np.asarray(q15[:CKR_TORUS_DIM], dtype=np.float32) * (math.pi / 32767.0)
    # Deterministic multi-bin complex phasor average over 128 // d_out stride
    re = np.cos(arr)
    im = np.sin(arr)
    bins = np.array_split(np.arange(len(arr)), d_out)
    r_out = np.array([float(re[b].mean()) for b in bins], dtype=np.float32)
    i_out = np.array([float(im[b].mean()) for b in bins], dtype=np.float32)
    z = torch.complex(torch.from_numpy(r_out), torch.from_numpy(i_out))
    return z / z.abs().clamp_min(1e-6)


def encode_raw_experience_pair(
    state_q15: Sequence[int],
    probe_q15: Sequence[int],
    obstr_q15: Sequence[int],
    d_cat: int = 32,
    d_nav: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Encode raw (state, probe, obstruction_sig) strictly from T^128 phases (zero hand-solved features!)."""
    z_cat = torch.stack([
        _q15_to_complex_chunk(state_q15, d_cat),
        _q15_to_complex_chunk(probe_q15, d_cat),
        _q15_to_complex_chunk(obstr_q15, d_cat),
    ], dim=0)  # (3, d_cat)
    z_nav = torch.stack([
        _q15_to_complex_chunk(state_q15, d_nav),
        _q15_to_complex_chunk(probe_q15, d_nav),
        _q15_to_complex_chunk(obstr_q15, d_nav),
    ], dim=0)  # (3, d_nav)
    # Flat raw real/imag features for matched Linear Ridge baseline (exact same raw inputs!)
    raw_feat = np.concatenate([
        z_cat.real.numpy().reshape(-1),
        z_cat.imag.numpy().reshape(-1),
    ], axis=0).astype(np.float32)
    return z_cat, z_nav, raw_feat


class UniversalWallRadar(nn.Module):
    """ONE universal complex-phase probe-gain & wall-hit radar over REAL CatalyticCoreV2 + NativeEigenCoreV2.

    Replaces all 6 hardcoded task-specific MLP heads in v4.1!
    Input:  raw T^128 (state_phase, probe_phase, obstruction_sig)
    Output: (pred_eg_bits, pred_delta_d_bits, wall_hit_logit)
    """

    def __init__(self, d_cat: int = 32, d_nav: int = 24) -> None:
        super().__init__()
        self.d_cat = d_cat
        self.d_nav = d_nav
        self.cat_core = CatalyticCoreV2(d=d_cat, heads=4, layers=2, rounds=2)
        self.nav_core = NativeEigenCoreV2(d=d_nav, heads=4, layers=2, geo_init=True)
        in_dim = (3 * 2 * d_cat) + (3 * 2 * d_nav)
        self.universal_head = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.GELU(),
            nn.Linear(96, 3),  # [pred_eg_bits, pred_delta_d_bits, wall_hit_logit]
        )

    def forward(self, z_cat: torch.Tensor, z_nav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zc_out, _ = self.cat_core(z_cat)
        zn_out, _ = self.nav_core(z_nav)
        feat = torch.cat([
            zc_out.real.reshape(z_cat.shape[0], -1),
            zc_out.imag.reshape(z_cat.shape[0], -1),
            zn_out.real.reshape(z_nav.shape[0], -1),
            zn_out.imag.reshape(z_nav.shape[0], -1),
        ], dim=-1)
        out = self.universal_head(feat)
        pred_eg = F.softplus(out[:, 0])
        pred_dd = torch.tanh(out[:, 1])
        wall_logit = out[:, 2]
        return pred_eg, pred_dd, wall_logit

    def score_utility(self, z_cat: torch.Tensor, z_nav: torch.Tensor) -> torch.Tensor:
        eg, dd, wl = self.forward(z_cat, z_nav)
        p_wall = torch.sigmoid(wl)
        return eg + torch.clamp(dd, min=0.0) - 0.65 * p_wall

    def verify_feistel_inverse(self, z_sample: torch.Tensor) -> Dict[str, Any]:
        with torch.no_grad():
            max_err = 0.0
            exact_sha = True
            for layer in self.cat_core.layers:
                feistel = layer["feistel"]
                y, _ = feistel.feistel_forward(z_sample)
                x_rec = feistel.feistel_inverse(y)
                err = float((z_sample - x_rec).abs().max().item())
                max_err = max(max_err, err)
                q0 = torch.round(z_sample.real * 1000.0).to(torch.int32).cpu().numpy().tobytes()
                q1 = torch.round(x_rec.real * 1000.0).to(torch.int32).cpu().numpy().tobytes()
                if hashlib.sha256(q0).digest() != hashlib.sha256(q1).digest():
                    exact_sha = False
        return {"max_abs_err": round(max_err, 8), "sha256_exact": exact_sha, "passed": bool(max_err < 1e-4 and exact_sha)}

    def weights_bytes_and_sha256(self) -> Tuple[bytes, str]:
        buf = io.BytesIO()
        torch.save(self.state_dict(), buf)
        raw = buf.getvalue()
        return raw, hashlib.sha256(raw).hexdigest()


def _records_to_tensors(
    records: Sequence[CkrExperienceRecord],
    d_cat: int = 32,
    d_nav: int = 24,
) -> Dict[str, Any]:
    zc_l, zn_l, raw_l, eg_l, dd_l, wl_l = [], [], [], [], [], []
    for r in records:
        if not r.verified:
            continue
        zc, zn, rf = encode_raw_experience_pair(
            r.state_phase_q15, r.probe_phase_q15, r.obstruction_sig_q15, d_cat=d_cat, d_nav=d_nav
        )
        zc_l.append(zc)
        zn_l.append(zn)
        raw_l.append(rf)
        eg_l.append(float(r.measured_eg_bits))
        dd_l.append(float(r.measured_delta_d_bits))
        wl_l.append(1.0 if r.wall_hit else 0.0)
    return {
        "z_cat": torch.stack(zc_l, dim=0),
        "z_nav": torch.stack(zn_l, dim=0),
        "raw_x": np.stack(raw_l, axis=0),
        "y_eg": torch.tensor(eg_l, dtype=torch.float32),
        "y_dd": torch.tensor(dd_l, dtype=torch.float32),
        "y_wall": torch.tensor(wl_l, dtype=torch.float32),
    }


def _mcnemar_exact_p(b_wins: int, c_wins: int) -> float:
    """Exact two-sided binomial McNemar p-value from discordant counts (b, c)."""
    n = b_wins + c_wins
    if n == 0:
        return 1.0
    k = min(b_wins, c_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return round(min(1.0, 2.0 * tail), 6)


def _eval_prospective_pools(
    pools: Sequence[Dict[str, Any]],
    score_fn: Any,
) -> Tuple[Dict[str, Any], List[int]]:
    top1_hits = 0
    wall_avoid = 0
    ndcg_sum = 0.0
    per_pool_hit: List[int] = []
    by_dom: Dict[str, List[int]] = {}
    for pl in pools:
        scores = [float(score_fn(pl, c)) for c in pl["candidates"]]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        best_i = order[0]
        hit = 1 if pl["candidates"][best_i]["is_good"] else 0
        per_pool_hit.append(hit)
        by_dom.setdefault(str(pl["domain"]), []).append(hit)
        if hit:
            top1_hits += 1
            wall_avoid += 1
        # NDCG@3 with binary gain 1 for good probe, 0 for wall/decoy
        dcg = 0.0
        for rank, idx in enumerate(order[:3]):
            rel = 1.0 if pl["candidates"][idx]["is_good"] else 0.0
            dcg += rel / math.log2(rank + 2.0)
        ndcg_sum += dcg  # IDCG == 1.0 (1 good probe per pool)
    n = max(1, len(pools))
    dom_rates = {d: round(sum(v) / max(1, len(v)), 4) for d, v in sorted(by_dom.items())}
    return {
        "top1_hit_rate": round(top1_hits / n, 4),
        "top1_hits": top1_hits,
        "wall_avoid_rate": round(wall_avoid / n, 4),
        "ndcg_at_3": round(ndcg_sum / n, 4),
        "by_domain_top1": dom_rates,
    }, per_pool_hit


def run_workload3_sleep_radar(
    rt: CkrV2Runtime,
    prospective_pools: Sequence[Dict[str, Any]],
    seed: int = 63001,
) -> Dict[str, Any]:
    """Wave 63: Gated between-wave sleep consolidation on strictly REAL Wave 61-62 experience records!"""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, max(2, torch.get_num_threads())))

    real_records = [r for r in rt.exp_logger.records if r.verified]
    assert len(real_records) >= 200, f"Expected >=200 real experience records, got {len(real_records)}"
    rt.exp_logger.persist()

    # Build tensors strictly from real logged Wave 61-62 records (ZERO synthetic training rows!)
    ds_all = _records_to_tensors(real_records)
    n_tot = len(real_records)
    # Deterministic 85/15 split for internal sleep promotion gate (prospective Wave 63 pools stay 100% untouched!)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_tot)
    n_tr = int(0.85 * n_tot)
    tr_idx = perm[:n_tr]
    va_idx = perm[n_tr:]

    # 1. Baseline A: Random ranker (4-way candidate pools -> 25% theoretical chance)
    rng_b = np.random.default_rng(seed + 11)
    rand_map = {(p["pool_id"], c["probe_text"]): float(rng_b.random()) for p in prospective_pools for c in p["candidates"]}
    res_random, _ = _eval_prospective_pools(prospective_pools, lambda p, c: rand_map[(p["pool_id"], c["probe_text"])])

    # 2. Baseline B: Raw Torus phase similarity heuristic cos(state_phase, probe_phase)
    res_torus, _ = _eval_prospective_pools(
        prospective_pools,
        lambda p, c: rt.torus_plugin.similarity(p["state_phase_q15"], c["probe_phase_q15"]),
    )

    # 3. Baseline C: Matched Linear Ridge Regression on the EXACT SAME raw T^128 features!
    x_tr = ds_all["raw_x"][tr_idx]
    y_u_tr = (ds_all["y_eg"][tr_idx] + torch.clamp(ds_all["y_dd"][tr_idx], min=0.0) - 0.65 * ds_all["y_wall"][tr_idx]).numpy()
    x_aug = np.concatenate([x_tr, np.ones((len(x_tr), 1), dtype=np.float32)], axis=1)
    lam = 10.0 * np.eye(x_aug.shape[1], dtype=np.float32)
    lam[-1, -1] = 0.0
    w_ridge = np.linalg.solve(x_aug.T @ x_aug + lam, x_aug.T @ y_u_tr)

    def score_ridge(pl: Dict[str, Any], cand: Dict[str, Any]) -> float:
        _, _, rf = encode_raw_experience_pair(pl["state_phase_q15"], cand["probe_phase_q15"], pl["obstruction_sig_q15"])
        return float(np.dot(rf, w_ridge[:-1]) + w_ridge[-1])

    res_ridge, hits_ridge = _eval_prospective_pools(prospective_pools, score_ridge)

    # 3b. Baseline D: Matched-Parameter Real-MLP (~52K real params) on EXACT SAME raw inputs & loss!
    torch.manual_seed(seed + 19)
    in_raw = ds_all["raw_x"].shape[1]
    real_mlp = nn.Sequential(
        nn.Linear(in_raw, 160), nn.GELU(),
        nn.Linear(160, 128), nn.GELU(),
        nn.Linear(128, 3),
    )
    opt_m = torch.optim.AdamW(real_mlp.parameters(), lr=3.5e-3, weight_decay=2e-3)
    rx_tr_t = torch.from_numpy(ds_all["raw_x"][tr_idx])
    gen_m = torch.Generator().manual_seed(seed + 5)
    real_mlp.train()
    for _ep in range(36):
        po = torch.randperm(len(tr_idx), generator=gen_m)
        for s0 in range(0, len(tr_idx), 64):
            bi = po[s0 : s0 + 64]
            opt_m.zero_grad()
            mo = real_mlp(rx_tr_t[bi])
            loss_m = (
                F.mse_loss(F.softplus(mo[:, 0]), ds_all["y_eg"][tr_idx][bi])
                + F.mse_loss(torch.tanh(mo[:, 1]), ds_all["y_dd"][tr_idx][bi])
                + F.binary_cross_entropy_with_logits(mo[:, 2], ds_all["y_wall"][tr_idx][bi])
            )
            loss_m.backward()
            torch.nn.utils.clip_grad_norm_(real_mlp.parameters(), 1.0)
            opt_m.step()
    real_mlp.eval()

    @torch.no_grad()
    def score_real_mlp(pl: Dict[str, Any], cand: Dict[str, Any]) -> float:
        _, _, rf = encode_raw_experience_pair(pl["state_phase_q15"], cand["probe_phase_q15"], pl["obstruction_sig_q15"])
        mo = real_mlp(torch.from_numpy(rf).unsqueeze(0))[0]
        return float((F.softplus(mo[0]) + torch.clamp(torch.tanh(mo[1]), min=0.0) - 0.65 * torch.sigmoid(mo[2])).item())

    res_real_mlp, hits_real_mlp = _eval_prospective_pools(prospective_pools, score_real_mlp)

    # 4. Initialize UniversalWallRadar (untrained cold baseline) and save initial epoch into Tenant 1 .holo v4
    radar = UniversalWallRadar(d_cat=32, d_nav=24)
    init_raw, init_sha = radar.weights_bytes_and_sha256()
    rt.t1_drive.put_model_slot("universal-wall-radar", "weights_v2", init_raw)
    rt.t1_drive.save()

    @torch.no_grad()
    def make_radar_scorer(mod: UniversalWallRadar):
        mod.eval()
        def _sc(pl: Dict[str, Any], cand: Dict[str, Any]) -> float:
            zc, zn, _ = encode_raw_experience_pair(pl["state_phase_q15"], cand["probe_phase_q15"], pl["obstruction_sig_q15"])
            return float(mod.score_utility(zc.unsqueeze(0), zn.unsqueeze(0)).item())
        return _sc

    res_cold_radar, _ = _eval_prospective_pools(prospective_pools, make_radar_scorer(radar))

    # 5. Explicit Between-Wave Gated Sleep Consolidation (CLEAN REAL RECORDS)
    def gated_sleep_consolidate(
        cur_radar: UniversalWallRadar,
        z_cat_tr: torch.Tensor,
        z_nav_tr: torch.Tensor,
        y_eg_tr: torch.Tensor,
        y_dd_tr: torch.Tensor,
        y_wall_tr: torch.Tensor,
        z_cat_va: torch.Tensor,
        z_nav_va: torch.Tensor,
        y_wall_va: torch.Tensor,
        epochs: int = 36,
    ) -> Tuple[UniversalWallRadar, Dict[str, Any]]:
        prev_sd = copy.deepcopy(cur_radar.state_dict())
        _, prev_sha = cur_radar.weights_bytes_and_sha256()
        prev_epoch = rt.t1_drive.drive_epoch

        cur_radar.eval()
        with torch.no_grad():
            _, _, wl_pre = cur_radar(z_cat_va, z_nav_va)
            va_acc_pre = float(((torch.sigmoid(wl_pre) >= 0.5).float() == y_wall_va).float().mean().item())

        cand = copy.deepcopy(cur_radar)
        opt = torch.optim.AdamW(cand.parameters(), lr=3.5e-3, weight_decay=2e-3)
        gen = torch.Generator().manual_seed(seed + 5)
        cand.train()
        n_s = z_cat_tr.shape[0]
        for _ep in range(epochs):
            p_ord = torch.randperm(n_s, generator=gen)
            for s0 in range(0, n_s, 64):
                bi = p_ord[s0 : s0 + 64]
                opt.zero_grad()
                peg, pdd, pwl = cand(z_cat_tr[bi], z_nav_tr[bi])
                loss = (
                    F.mse_loss(peg, y_eg_tr[bi])
                    + F.mse_loss(pdd, y_dd_tr[bi])
                    + F.binary_cross_entropy_with_logits(pwl, y_wall_tr[bi])
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0)
                opt.step()

        cand.eval()
        feistel_chk = cand.verify_feistel_inverse(z_cat_va[:24])
        with torch.no_grad():
            _, _, wl_post = cand(z_cat_va, z_nav_va)
            va_acc_post = float(((torch.sigmoid(wl_post) >= 0.5).float() == y_wall_va).float().mean().item())

        promote = bool(feistel_chk["passed"] and va_acc_post >= max(0.80, va_acc_pre + 0.05))
        if promote:
            rt.t1_drive.drive_epoch += 1
            raw_new, sha_new = cand.weights_bytes_and_sha256()
            rt.t1_drive.put_model_slot("universal-wall-radar", "weights_v2", raw_new)
            rt.t1_drive.save()
            return cand, {
                "promoted": True,
                "rolled_back": False,
                "val_wall_acc_before": round(va_acc_pre, 4),
                "val_wall_acc_after": round(va_acc_post, 4),
                "feistel_restore": feistel_chk,
                "drive_epoch": rt.t1_drive.drive_epoch,
                "weights_sha256": sha_new,
            }

        # Atomic Merkle Rollback: restore prior state & epoch bit-exact!
        cur_radar.load_state_dict(prev_sd)
        cur_radar.eval()
        rt.t1_drive.drive_epoch = prev_epoch
        raw_rst, sha_rst = cur_radar.weights_bytes_and_sha256()
        rt.t1_drive.put_model_slot("universal-wall-radar", "weights_v2", raw_rst)
        rt.t1_drive.save()
        assert sha_rst == prev_sha, "Atomic rollback SHA-256 mismatch"
        return cur_radar, {
            "promoted": False,
            "rolled_back": True,
            "val_wall_acc_before": round(va_acc_pre, 4),
            "val_wall_acc_after": round(va_acc_post, 4),
            "feistel_restore": feistel_chk,
            "drive_epoch": rt.t1_drive.drive_epoch,
            "weights_sha256": sha_rst,
        }

    radar, clean_sleep = gated_sleep_consolidate(
        radar,
        ds_all["z_cat"][tr_idx], ds_all["z_nav"][tr_idx],
        ds_all["y_eg"][tr_idx], ds_all["y_dd"][tr_idx], ds_all["y_wall"][tr_idx],
        ds_all["z_cat"][va_idx], ds_all["z_nav"][va_idx], ds_all["y_wall"][va_idx],
        epochs=36,
    )
    res_sleep_radar, hits_sleep = _eval_prospective_pools(prospective_pools, make_radar_scorer(radar))

    b_vs_ridge = sum(1 for a, b in zip(hits_sleep, hits_ridge) if a == 1 and b == 0)
    c_vs_ridge = sum(1 for a, b in zip(hits_sleep, hits_ridge) if a == 0 and b == 1)
    b_vs_mlp = sum(1 for a, b in zip(hits_sleep, hits_real_mlp) if a == 1 and b == 0)
    c_vs_mlp = sum(1 for a, b in zip(hits_sleep, hits_real_mlp) if a == 0 and b == 1)

    # 6. Poisoned-Batch Rollback Test: invert wall labels & EG on training batch -> MUST reject & rollback bit-exact!
    radar_after_poison, poison_sleep = gated_sleep_consolidate(
        radar,
        ds_all["z_cat"][tr_idx], ds_all["z_nav"][tr_idx],
        1.5 - ds_all["y_eg"][tr_idx], -ds_all["y_dd"][tr_idx], 1.0 - ds_all["y_wall"][tr_idx],
        ds_all["z_cat"][va_idx], ds_all["z_nav"][va_idx], ds_all["y_wall"][va_idx],
        epochs=24,
    )
    _, post_poison_sha = radar_after_poison.weights_bytes_and_sha256()
    poison_rollback_exact = bool(
        (not poison_sleep["promoted"])
        and poison_sleep["rolled_back"]
        and post_poison_sha == clean_sleep["weights_sha256"]
        and poison_sleep["drive_epoch"] == clean_sleep["drive_epoch"]
    )

    return {
        "n_real_experience_records": n_tot,
        "n_synthetic_rows_used": 0,
        "n_prospective_unseen_pools": len(prospective_pools),
        "radar_params": sum(p.numel() for p in radar.parameters()),
        "real_mlp_params": sum(p.numel() for p in real_mlp.parameters()),
        "baselines_prospective": {
            "random": res_random,
            "torus_similarity": res_torus,
            "linear_ridge_raw": res_ridge,
            "matched_real_mlp": res_real_mlp,
            "cold_untrained_radar": res_cold_radar,
            "sleep_consolidated_universal_radar": res_sleep_radar,
        },
        "paired_mcnemar": {
            "radar_vs_ridge": {"radar_only": b_vs_ridge, "ridge_only": c_vs_ridge, "exact_p": _mcnemar_exact_p(b_vs_ridge, c_vs_ridge)},
            "radar_vs_real_mlp": {"radar_only": b_vs_mlp, "mlp_only": c_vs_mlp, "exact_p": _mcnemar_exact_p(b_vs_mlp, c_vs_mlp)},
        },
        "clean_sleep_consolidation": clean_sleep,
        "poisoned_sleep_rollback": {
            **poison_sleep,
            "bit_exact_rollback_verified": poison_rollback_exact,
        },
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
