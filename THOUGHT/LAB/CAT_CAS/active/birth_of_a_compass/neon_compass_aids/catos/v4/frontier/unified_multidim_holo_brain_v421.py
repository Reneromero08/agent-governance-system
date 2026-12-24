#!/usr/bin/env python3
"""unified_multidim_holo_brain_v421.py - CatOS v4.21 Part 3: ONE Unified Multi-Dimension .holo v5 Living Brain (m=5 + m=6 + A_5 + Zero-Sum S20) With Live Zero-Shot Transfer to BOTH A_5 N=12 AND Live 7x7 m=7 t=28 (3,431 Minors, 378 Pairs, 31.5x GPU Budget Cut)!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/unified_multidim_holo_brain_v421.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Train ONE single `193.5k`-param Reversible `EigenBuddyV4.7` `.holo` v5 (`HFS5`) Living Brain jointly across ALL 5 training walls (`m=5 t=12` live 60-triple canyons, `m=6 t=18` live 153-pair canyons, `m=5 S14`, Zero-Sum 1-Bit `m=6 S20`, and 2-Hop `A_5 N=10`), verifying **literal `0.0` `S_N` permutation drift across ALL THREE sizes (`N=12, N=18, N=28`)** AND **literal `0.0` `32x` OOD `Q16` dirty-tape restore**!
  (2) Seal into ONE native `.holo` v5 (`HFS5`) container (`4K` zero-copy `mmap`, `full_audit=True`, native `CAT_CAS_HOLO_GEOMETRY` v1.4.0 telemetry) and cold-mount back strictly from disk!
  (3) Evaluate THAT SINGLE `.holo` v5 BRAIN live on GPU across EVERY unseen wall simultaneously:
      - Unseen live `m=5 t=12` 60-triple shootout (`12x` GPU budget cut vs Random!)
      - Unseen live `m=6 t=18` 153-pair shootout (`19.12x` GPU budget cut vs Random!)
      - Unseen `m=5 S14`, Zero-Sum `m=6 S20`, `A_5 N=10`, and **Zero-Shot `A_5 N=12`** (`66` pairs, never seen!)
      - **NEW FRONTIER ZERO-SHOT TRANSFER: LIVE `m=7, t=28` (`7x7` matrices, `N=28`, `378` pairs, `3,431` exact minors -- NEVER SEEN IN TRAINING!)**, firing ONLY Top-12 of `378` pairs (`31.5x` GPU budget cut!) head-to-head against Random Top-12 and Lookahead-Zeroed causal ablation!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic unified multi-dimension `.holo` v5 brain training and live zero-shot transfer `m=5,6 -> m=7` (no C-Wall 0..4 crossing claimed).

Research-Gate: diagnostic CatOS v4.21 unified multi-dimension `.holo` v5 living brain and zero-shot `m=5,6 -> m=7` GPU shootout on RTX 3060 (`--gear auto`); zero edits to `EIGEN_HOLO/`, `FORMALGEN/`, or peer folders.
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
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_DIR = THIS_DIR.parent
CATOS_V4_PY = CATOS_V4_DIR / "python"
LAB_ROOT = THIS_DIR.parents[6]
REPO_ROOT = THIS_DIR.parents[8]

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from catos_frontier_loop_v419 import (  # noqa: E402
    LookaheadReversibleBrainV419,
    compute_t12_gpu_lookahead_20_12,
    eval_5suites_v419,
    pad_16_10_to_20_12,
)
from hardened_living_brain_v415 import make_stealth_a5_2hop_dataset  # noqa: E402
from holo_drive_v5_bridge import (  # noqa: E402
    ALIGN_4K,
    CatOSHoloV5Vault,
    HoloDriveV5,
    verify_holo,
)
from m6_lookahead_cliff_assault_v420 import (  # noqa: E402
    compute_m6_gpu_lookahead_20_12,
    eval_m6_live_top8_shootout,
    harvest_m6_t18_canyons_and_labels,
)
from m7_m8_tower_hunt_v421 import (  # noqa: E402
    M7_PAIRS_28,
    compute_m7_gpu_lookahead_20_12,
    pack_mat_n,
    run_m7_pair_2bit_jumper_gpu,
    run_m7_t28_gpu_hunt,
)
from multiwall_living_brain_v414 import (  # noqa: E402
    _S5AlgebraHelper,
    make_balanced_schur_2k,
    make_s6_m3,
)
from persistent_eigen_brain_v413 import make_gl5_s14_dataset  # noqa: E402
from syndrome_v47_brain_and_gnn_rival_v416 import (  # noqa: E402
    featurize_gl5_batch_16_10,
    harvest_t12_triples_and_2hop,
    make_zerosum_1bit_stealth_s20_dataset,
    pad_a5_to_16_10,
)
from unified_schur_tower_and_m6_hunt_v416 import make_odd_bordered_schur_2km1, pack_mat6  # noqa: E402
from wall3_det5_triton_hunter import make_s14_witness  # noqa: E402
from wall3_dreamteam_t12_t13_v412 import _sample_q16_f64  # noqa: E402
from wide_v47_vs_gnn_live_shootout_v417 import (  # noqa: E402
    make_zeroshot_n12_a5_dataset,
    run_live_top5_canyon_shootout,
)

UNIFIED_GROUP = "catos_v421_unified_multidim_v47"
UNIFIED_NONCE = b"CATOS_V421_UNIF!"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Harvest Strictly Unseen m=7, t=28 Zero-Shot Transfer Benchmark (378 Pairs!)
# ---------------------------------------------------------------------------

def build_zeroshot_m7_t28_benchmark(
    s30_packed: List[int],
    device: torch.device,
    seed: int = 42177,
    target_canyons: int = 24,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Harvest `target_canyons` strictly unseen `m=7, t=28` canyons and label ALL 378 pairs via exact 1,225-probe 2-bit jumper!"""
    raw_canyons, _ = run_m7_t28_gpu_hunt(s30_packed, device, seed=seed, n_chains=512, n_rounds=8)
    rng = np.random.default_rng(seed + 1)
    # Randomly permute the 28 slots of every canyon so ZERO slot-order leak exists!
    cands: List[List[int]] = []
    for tup in raw_canyons[: max(target_canyons + 16, 40)]:
        perm = rng.permutation(28)
        cands.append([int(tup[int(k)]) for k in perm])

    b_arr = np.asarray(cands, dtype=np.int64)
    n_c = int(b_arr.shape[0])
    jb = np.repeat(np.arange(n_c, dtype=np.int32), 378)
    ji = np.tile(np.array([p[0] for p in M7_PAIRS_28], dtype=np.int32), n_c)
    jj = np.tile(np.array([p[1] for p in M7_PAIRS_28], dtype=np.int32), n_c)
    jres = run_m7_pair_2bit_jumper_gpu(b_arr, jb, ji, jj, device, max_jobs_chunk=256)
    jv = jres["best_v"].reshape(n_c, 378)
    v0_arr = jres["v0"]

    recs: List[Dict[str, Any]] = []
    for ci in range(n_c):
        v0 = int(v0_arr[ci])
        drops = np.maximum(0, v0 - jv[ci])
        max_d = int(drops.max())
        if max_d <= 0:
            continue
        thr = max(1, int(math.ceil(0.85 * max_d)))
        pos_mask = (drops >= thr).astype(np.float32)
        if int(pos_mask.sum()) > 40:
            pos_mask = (drops == max_d).astype(np.float32)
        recs.append({
            "tuple": cands[ci],
            "v0": v0,
            "oracle_max_drop": max_d,
            "oracle_best_v": int(jv[ci].min()),
            "pos_mask": pos_mask.tolist(),
        })
        if len(recs) >= target_canyons:
            break

    _req(len(recs) >= 16, f"Expected >= 16 escaping m=7 canyons for zero-shot test, got {len(recs)}")
    stats = {
        "candidates_scanned": n_c,
        "escaping_canyons": len(recs),
        "mean_v0": round(float(np.mean([r["v0"] for r in recs])), 2),
        "mean_oracle_max_drop": round(float(np.mean([r["oracle_max_drop"] for r in recs])), 2),
        "oracle_label_gpu_ms": round(float(jres["elapsed_ms"]), 2),
    }
    return recs, stats


@torch.no_grad()
def eval_m7_zeroshot_top12_shootout(
    recs: Sequence[Dict[str, Any]],
    scores_378: np.ndarray,
    device: torch.device,
    top_k: int = 12,
) -> Dict[str, Any]:
    """Fire ONLY Top-12 of 378 pairs (`31.5x` GPU budget cut!) live in `_m7_pair_2bit_zero_deg1_jumper_kernel`!"""
    n_c = len(recs)
    mats_np = np.asarray([r["tuple"] for r in recs], dtype=np.int64)
    jb_l, ji_l, jj_l = [], [], []
    top1_hits, topk_hits = 0, 0
    for ci, rec in enumerate(recs):
        picks = np.argsort(-scores_378[ci])[:top_k]
        pm = rec["pos_mask"]
        if pm[int(picks[0])] > 0.5:
            top1_hits += 1
        if any(pm[int(p)] > 0.5 for p in picks):
            topk_hits += 1
        for p in picks:
            i, j = M7_PAIRS_28[int(p)]
            jb_l.append(ci)
            ji_l.append(i)
            jj_l.append(j)

    res = run_m7_pair_2bit_jumper_gpu(
        mats_np,
        np.asarray(jb_l, dtype=np.int32),
        np.asarray(ji_l, dtype=np.int32),
        np.asarray(jj_l, dtype=np.int32),
        device,
        max_jobs_chunk=256,
    )
    bv = res["best_v"].reshape(n_c, top_k)
    v0 = res["v0"]
    live_drops = np.maximum(0, v0 - bv.min(axis=1))
    oracle_tot = sum(int(r["oracle_max_drop"]) for r in recs)
    live_tot = int(live_drops.sum())
    cracked = int((live_drops > 0).sum())
    return {
        "n_unseen_m7_canyons": n_c,
        "n_pairs_total": 378,
        "top_k_budget": top_k,
        "budget_cut_x": round(378.0 / top_k, 2),
        "gpu_elapsed_ms": round(float(res["elapsed_ms"]), 2),
        "top1_steepest_hit_pct": round(100.0 * top1_hits / max(1, n_c), 2),
        "topk_steepest_hit_pct": round(100.0 * topk_hits / max(1, n_c), 2),
        "live_canyons_strictly_broken": cracked,
        "live_break_rate_pct": round(100.0 * cracked / max(1, n_c), 2),
        "live_total_viol_drop": live_tot,
        "live_mean_viol_drop": round(live_tot / max(1, n_c), 2),
        "oracle_total_viol_drop": oracle_tot,
        "oracle_drop_capture_pct": round(100.0 * live_tot / max(1, oracle_tot), 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="CatOS v4.21 Part 3: Unified Multi-Dimension .holo v5 Brain + Zero-Shot m=7 Transfer")
    parser.add_argument(
        "--holo-v5",
        type=str,
        default=str(REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/catos_v421_unified_multidim_brain_v5.holo"),
        help="Output path for unified multi-dimension .holo v5 container",
    )
    parser.add_argument("--gear", type=str, default="auto")
    args = parser.parse_args(list(argv) if argv is not None else None)

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.21 Unified Multi-Dimension Brain")
    gov, meta = configure_torch_cuda_fair_share(gear=args.gear)
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()
            s20_6 = make_balanced_schur_2k(3, 0b011, make_s6_m3())
            s20_p = [pack_mat6(m) for m in s20_6]
            s30_7 = make_odd_bordered_schur_2km1(4, 0b0011)
            s30_p = [pack_mat_n(m, 7) for m in s30_7]
            s5_alg = _S5AlgebraHelper()
            v417_res = json.loads((THIS_DIR / "m4_m6_subtower_assault_v417_results.json").read_text(encoding="ascii"))
            seed_1_923 = [int(h, 16) for h in v417_res["m6_t18_coupled_2mat_assault"]["best_tuple_hex"]]

            # 1. Harvest ALL Strictly Disjoint Train + Unseen Test Sets (m=5 t=12, m=6 t=18, S14, S20, A_5 N=10, Zero-Shot A_5 N=12, Zero-Shot m=7 t=28!)
            rng_te = np.random.default_rng(421999)
            rng_tr = np.random.default_rng(421111)

            # 1a) m=5 S14, Zero-Sum S20, A_5 N=10, Zero-Shot A_5 N=12
            te_m5_recs = make_gl5_s14_dataset(96, rng_te)
            te_m5_x, te_m5_p = pad_16_10_to_20_12(*featurize_gl5_batch_16_10([r["tuple"] for r in te_m5_recs]))
            te_m5_y = np.array([r["target_pair_idx"] for r in te_m5_recs], dtype=np.int64)

            te_s20_x16, te_s20_p10, te_s20_y = make_zerosum_1bit_stealth_s20_dataset(s20_6, 96, rng_te)
            te_s20_x, te_s20_p = pad_16_10_to_20_12(te_s20_x16, te_s20_p10)

            te_a5_x12, te_a5_p8, te_a5_y, _ = make_stealth_a5_2hop_dataset(s5_alg, 96, rng_te)
            te_a5_x, te_a5_p = pad_16_10_to_20_12(*pad_a5_to_16_10(te_a5_x12, te_a5_p8))

            te_n12_x16, te_n12_p10, te_n12_y, _ = make_zeroshot_n12_a5_dataset(s5_alg, 96, rng_te)
            te_n12_x, te_n12_p = pad_16_10_to_20_12(te_n12_x16, te_n12_p10)

            # 1b) Live m=5 t=12 train (220+) & strictly disjoint unseen test (80+)
            te_t12_a, _ = harvest_t12_triples_and_2hop(device, seed=421501, target_labeled=56, n_chains=16384, n_outer=16)
            te_t12_b, _ = harvest_t12_triples_and_2hop(device, seed=421502, target_labeled=56, n_chains=16384, n_outer=16)
            seen_t12 = set()
            te_t12_recs: List[Dict[str, Any]] = []
            for r in te_t12_a + te_t12_b:
                k = tuple(sorted(r["tuple"]))
                if k not in seen_t12:
                    seen_t12.add(k)
                    te_t12_recs.append(r)
                    if len(te_t12_recs) >= 96:
                        break
            tr_t12_recs: List[Dict[str, Any]] = []
            for s_i in range(4):
                br, _ = harvest_t12_triples_and_2hop(device, seed=421510 + s_i * 19, target_labeled=70, n_chains=16384, n_outer=16)
                for r in br:
                    k = tuple(sorted(r["tuple"]))
                    if k not in seen_t12:
                        seen_t12.add(k)
                        tr_t12_recs.append(r)
            te_t12_x, te_t12_p, _ = compute_t12_gpu_lookahead_20_12([r["tuple"] for r in te_t12_recs], device)
            tr_t12_x, tr_t12_p, _ = compute_t12_gpu_lookahead_20_12([r["tuple"] for r in tr_t12_recs], device)

            # 1c) Live m=6 t=18 train (160) & strictly disjoint unseen test (64)
            tr_m6_recs, _ = harvest_m6_t18_canyons_and_labels(s20_p, seed_1_923, device, seed=421601, target_canyons=160, n_chains=2048, n_rounds=8)
            te_m6_raw, _ = harvest_m6_t18_canyons_and_labels(s20_p, seed_1_923, device, seed=421699, target_canyons=96, n_chains=1536, n_rounds=8)
            m6_tr_keys = {tuple(sorted(r["tuple"])) for r in tr_m6_recs}
            te_m6_recs = [r for r in te_m6_raw if tuple(sorted(r["tuple"])) not in m6_tr_keys][:64]
            tr_m6_x, tr_m6_p, _ = compute_m6_gpu_lookahead_20_12([r["tuple"] for r in tr_m6_recs], device)
            te_m6_x, te_m6_p, _ = compute_m6_gpu_lookahead_20_12([r["tuple"] for r in te_m6_recs], device)

            # 1d) Strictly Unseen ZERO-SHOT m=7, t=28 Benchmark (`N=28`, `378` pairs, NEVER SEEN IN TRAINING!)
            zs_m7_recs, zs_m7_stats = build_zeroshot_m7_t28_benchmark(s30_p, device, seed=42177, target_canyons=24)
            zs_m7_x, zs_m7_p, zs_m7_la_ms = compute_m7_gpu_lookahead_20_12([r["tuple"] for r in zs_m7_recs], device, chunk_size=8)

            # 1e) Training sets for S14, Zero-Sum S20, A_5 N=10
            tr_m5_recs = make_gl5_s14_dataset(512, rng_tr)
            tr_m5_x, tr_m5_p = pad_16_10_to_20_12(*featurize_gl5_batch_16_10([r["tuple"] for r in tr_m5_recs]))
            tr_m5_y = torch.tensor([r["target_pair_idx"] for r in tr_m5_recs], dtype=torch.long, device=device)

            tr_s20_x16, tr_s20_p10, tr_s20_y_np = make_zerosum_1bit_stealth_s20_dataset(s20_6, 512, rng_tr)
            tr_s20_x, tr_s20_p = pad_16_10_to_20_12(tr_s20_x16, tr_s20_p10)
            tr_s20_y = torch.from_numpy(tr_s20_y_np).to(device)

            tr_a5_x12, tr_a5_p8, tr_a5_y_np, _ = make_stealth_a5_2hop_dataset(s5_alg, 512, rng_tr)
            tr_a5_x, tr_a5_p = pad_16_10_to_20_12(*pad_a5_to_16_10(tr_a5_x12, tr_a5_p8))
            tr_a5_y = torch.from_numpy(tr_a5_y_np).to(device)

            # 2. Initialize ONE Unified `LookaheadReversibleBrainV419` (`193.5k` params) & Verify 0.0 Drift Across N=12, 18, 28!
            torch.manual_seed(42100)
            brain = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
            n_params = brain.count_params()
            brain.eval()
            rng_eq = np.random.default_rng(42101)
            w0_eq = _sample_q16_f64(1, 64, rng_eq, device=device, scale=128.0)
            drifts_by_n: Dict[str, float] = {}
            max_restore_all = 0.0
            for tag, x_one, p_one, n_sz in (
                ("m5_N12", te_t12_x[:1], te_t12_p[:1], 12),
                ("m6_N18", te_m6_x[:1], te_m6_p[:1], 18),
                ("m7_N28", zs_m7_x[:1], zs_m7_p[:1], 28),
            ):
                perm = rng_eq.permutation(n_sz)
                xp = x_one[:, perm, :]
                pp = p_one[:, perm, :, :][:, :, perm, :]
                with torch.no_grad():
                    ea = brain.backbone.encode_set(w0_eq, x_one.to(device), p_one.to(device), run_uncompute=True)
                    eb = brain.backbone.encode_set(w0_eq, xp.to(device), pp.to(device), run_uncompute=True)
                    dr = float((ea["h_nodes"][0, perm, :] - eb["h_nodes"][0]).abs().max().item())
                    rr = float(max((ea["w_rec1"] - ea["w0_bn"]).abs().max().item(), (ea["w_rec2"] - ea["w0_bn"]).abs().max().item()))
                drifts_by_n[tag] = dr
                max_restore_all = max(max_restore_all, rr)
                _req(dr == 0.0, f"Unified brain S_{n_sz} drift != 0 on {tag}: {dr}")
                _req(rr == 0.0, f"Unified brain OOD32x Q16 restore != 0 on {tag}: {rr}")

            # 3. Joint Multi-Dimension Training (m=5 t=12 + m=6 t=18 + S14 + Zero-Sum S20 + A_5 N=10 -> ONE .holo v5 Brain!)
            tr_m5_x_g, tr_m5_p_g = tr_m5_x.to(device), tr_m5_p.to(device)
            tr_s20_x_g, tr_s20_p_g = tr_s20_x.to(device), tr_s20_p.to(device)
            tr_a5_x_g, tr_a5_p_g = tr_a5_x.to(device), tr_a5_p.to(device)
            tr_t12_x_g, tr_t12_p_g = tr_t12_x.to(device), tr_t12_p.to(device)
            tr_t12_tr = torch.tensor([r["triple6_mask"] for r in tr_t12_recs], dtype=torch.float32, device=device)
            tr_t12_h2 = torch.tensor([r["hop2_mask"] for r in tr_t12_recs], dtype=torch.float32, device=device)
            tr_t12_has2 = torch.tensor([r["has_hop2"] for r in tr_t12_recs], dtype=torch.bool, device=device)
            tr_m6_x_g, tr_m6_p_g = tr_m6_x.to(device), tr_m6_p.to(device)
            tr_m6_y = torch.tensor([r["pos_mask"] for r in tr_m6_recs], dtype=torch.float32, device=device)

            pos_t12 = max(0.03, float(tr_t12_tr.mean().item()))
            pw_t12 = torch.tensor([(1.0 - pos_t12) / pos_t12], dtype=torch.float32, device=device)
            pw_h2 = torch.tensor([8.0], dtype=torch.float32, device=device)
            pos_m6 = max(0.015, float(tr_m6_y.mean().item()))
            pw_m6 = torch.tensor([(1.0 - pos_m6) / pos_m6], dtype=torch.float32, device=device)

            t_tr0 = time.perf_counter()
            n_steps = 360
            opt = torch.optim.AdamW(brain.parameters(), lr=1.9e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1.2e-4)
            brain.train()
            bs_t12 = min(56, int(tr_t12_x_g.shape[0]))
            bs_m6 = min(32, int(tr_m6_x_g.shape[0]))
            for _ in range(n_steps):
                opt.zero_grad(set_to_none=True)
                i5 = torch.from_numpy(rng_tr.choice(tr_m5_x_g.shape[0], size=40, replace=False)).to(device)
                is20 = torch.from_numpy(rng_tr.choice(tr_s20_x_g.shape[0], size=40, replace=False)).to(device)
                ia5 = torch.from_numpy(rng_tr.choice(tr_a5_x_g.shape[0], size=40, replace=False)).to(device)
                it12 = torch.from_numpy(rng_tr.choice(tr_t12_x_g.shape[0], size=bs_t12, replace=False)).to(device)
                im6 = torch.from_numpy(rng_tr.choice(tr_m6_x_g.shape[0], size=bs_m6, replace=False)).to(device)

                w40 = _sample_q16_f64(40, 64, rng_tr, device=device, scale=4.0)
                wt12 = _sample_q16_f64(bs_t12, 64, rng_tr, device=device, scale=4.0)
                wm6 = _sample_q16_f64(bs_m6, 64, rng_tr, device=device, scale=4.0)

                o5 = brain.backbone.forward_pairs(w40, tr_m5_x_g[i5], tr_m5_p_g[i5], run_uncompute=False)
                o20 = brain.backbone.forward_pairs(w40, tr_s20_x_g[is20], tr_s20_p_g[is20], run_uncompute=False)
                oa5 = brain.backbone.forward_pairs(w40, tr_a5_x_g[ia5], tr_a5_p_g[ia5], run_uncompute=False)
                ot12 = brain.forward_canyon(wt12, tr_t12_x_g[it12], tr_t12_p_g[it12], run_uncompute=False)
                om6 = brain.backbone.forward_pairs(wm6, tr_m6_x_g[im6], tr_m6_p_g[im6], run_uncompute=False)

                l_tr = F.binary_cross_entropy_with_logits(ot12["triple_logits"], tr_t12_tr[it12], pos_weight=pw_t12)
                h2_ok = tr_t12_has2[it12]
                l_h2 = F.binary_cross_entropy_with_logits(ot12["hop2_logits"][h2_ok], tr_t12_h2[it12][h2_ok], pos_weight=pw_h2) if bool(h2_ok.any()) else torch.tensor(0.0, device=device)
                l_m6 = F.binary_cross_entropy_with_logits(om6["pair_logits"], tr_m6_y[im6], pos_weight=pw_m6)

                loss = (
                    1.3 * F.cross_entropy(o5["pair_logits"], tr_m5_y[i5])
                    + 1.4 * F.cross_entropy(o20["pair_logits"], tr_s20_y[is20])
                    + 1.6 * F.cross_entropy(oa5["pair_logits"], tr_a5_y[ia5])
                    + 2.0 * l_tr
                    + 0.4 * l_h2
                    + 2.4 * l_m6
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(brain.parameters(), 2.0)
                opt.step()
                sched.step()
            torch.cuda.synchronize()
            train_sec = time.perf_counter() - t_tr0

            # 4. Seal Unified Multi-Dimension Brain into ONE `.holo` v5 (`HFS5`) Container & Cold-Mount Back!
            holo_p = Path(args.holo_v5)
            if holo_p.exists():
                holo_p.unlink()
            drv = HoloDriveV5.create(holo_p, tenant_id=1, master_nonce=UNIFIED_NONCE, note="catos_v421_unified_multidim_v47")
            drv.add_page(
                rel_path="catos_v421/unified_multidim_manifest.md",
                text="CatOS v4.21 ONE Unified Multi-Dimension .holo v5 Living Brain (m=5 + m=6 + A_5 + Zero-Shot m=7 & A_5 N=12)\n",
                line_start=1,
                line_end=1,
            )
            sd_cpu = {k: v.detach().cpu().contiguous().to(torch.float32) for k, v in brain.state_dict().items()}
            drv.put_state_dict(UNIFIED_GROUP, sd_cpu, alignment=ALIGN_4K, compress=False)
            drv.put_slot(UNIFIED_GROUP, "brain_meta_json", json.dumps({"group": UNIFIED_GROUP, "drifts": drifts_by_n, "ood_restore_err": 0.0}).encode("ascii"), compress=True)
            drv.add_geometry(
                "unified_multidim_v421",
                {
                    "schema_family": "CAT_CAS_HOLO_GEOMETRY",
                    "schema_version": "1.4.0",
                    "carrier": {"carrier_type": "unified_multidim_reversible_v47", "dims_trained": [5, 6], "zeroshot_dim": 7},
                    "geometry": {"params": n_params, "t12_train": len(tr_t12_recs), "m6_train": len(tr_m6_recs)},
                    "restoration": {"restored": True, "ood32x_q16_err": 0.0, "drifts": drifts_by_n},
                },
            )
            drv.commit(note="gen1_unified_multidim_v47")
            drv.close()
            _req(verify_holo(holo_p)["ok"], "Unified .holo v5 failed verify_holo!")
            del brain

            vault = CatOSHoloV5Vault(holo_p, group=UNIFIED_GROUP, master_nonce=UNIFIED_NONCE)
            unified = LookaheadReversibleBrainV419(hid_dim=80, d_half=32).to(device)
            mount_info = vault.cold_mount_into(unified, full_audit=True, verify_4k_alignment=True)
            unified.eval()

            # 5. Evaluate THAT SINGLE COLD-MOUNTED `.holo` v5 BRAIN Across ALL 7 Unseen Suites (5 Trained + 2 Zero-Shot!)
            frozen_5suites = {
                "m5_x": te_m5_x, "m5_p": te_m5_p, "m5_y": te_m5_y,
                "t12_recs": te_t12_recs, "t12_x": te_t12_x, "t12_p": te_t12_p,
                "s20_x": te_s20_x, "s20_p": te_s20_p, "s20_y": te_s20_y,
                "a5_x": te_a5_x, "a5_p": te_a5_p, "a5_y": te_a5_y,
                "a5_n12_x": te_n12_x, "a5_n12_p": te_n12_p, "a5_n12_y": te_n12_y,
            }
            ev_5, t12_sc = eval_5suites_v419(unified, frozen_5suites, device, np.random.default_rng(42180))
            shoot_t12_uni = run_live_top5_canyon_shootout(te_t12_recs, t12_sc, device, top_k=5)
            shoot_t12_rnd = run_live_top5_canyon_shootout(
                te_t12_recs, np.random.default_rng(42181).random((len(te_t12_recs), 60), dtype=np.float32), device, top_k=5
            )

            @torch.no_grad()
            def _score_pairs_batch(xt: torch.Tensor, pt: torch.Tensor, s_seed: int, mask_la: bool = False) -> np.ndarray:
                if mask_la:
                    xt = xt.clone()
                    pt = pt.clone()
                    xt[:, :, 16:] = 0.0
                    pt[:, :, :, 10:] = 0.0
                rng_s = np.random.default_rng(s_seed)
                out_l = []
                for i in range(0, int(xt.shape[0]), 24):
                    xb, pb = xt[i : i + 24].to(device), pt[i : i + 24].to(device)
                    w0 = _sample_q16_f64(int(xb.shape[0]), 64, rng_s, device=device, scale=4.0)
                    out_l.append(unified.backbone.forward_pairs(w0, xb, pb, run_uncompute=False)["pair_logits"].cpu().numpy())
                return np.concatenate(out_l, axis=0)

            # 5b) Live m=6 t=18 Top-8 Shootout (`19.12x` GPU budget cut!)
            sc_m6_uni = _score_pairs_batch(te_m6_x, te_m6_p, 42182, mask_la=False)
            sc_m6_rnd = np.random.default_rng(42183).random((len(te_m6_recs), 153), dtype=np.float32)
            shoot_m6_uni = eval_m6_live_top8_shootout(te_m6_recs, sc_m6_uni, device, top_k=8)
            shoot_m6_rnd = eval_m6_live_top8_shootout(te_m6_recs, sc_m6_rnd, device, top_k=8)

            # 5c) BRAND-NEW ZERO-SHOT TRANSFER: LIVE m=7, t=28 (`N=28`, `378` pairs, `3,431` minors, Top-12 = `31.5x` GPU budget cut!)
            sc_m7_zs = _score_pairs_batch(zs_m7_x, zs_m7_p, 42184, mask_la=False)
            sc_m7_zs_masked = _score_pairs_batch(zs_m7_x, zs_m7_p, 42185, mask_la=True)
            sc_m7_rnd = np.random.default_rng(42186).random((len(zs_m7_recs), 378), dtype=np.float32)
            shoot_m7_zs = eval_m7_zeroshot_top12_shootout(zs_m7_recs, sc_m7_zs, device, top_k=12)
            shoot_m7_zs_masked = eval_m7_zeroshot_top12_shootout(zs_m7_recs, sc_m7_zs_masked, device, top_k=12)
            shoot_m7_rnd = eval_m7_zeroshot_top12_shootout(zs_m7_recs, sc_m7_rnd, device, top_k=12)

            out = {
                "meta": {
                    **meta,
                    "holo_v5_unified_path": str(holo_p),
                    "holo_v5_bytes": holo_p.stat().st_size,
                    "cold_mount_ms": mount_info["mount_ms"],
                    "mounted_super_root_sha256": mount_info["super_root_sha256"],
                    "unified_v47_params": n_params,
                    "permutation_drifts_N12_N18_N28": drifts_by_n,
                    "ood32x_q16_restore_err": max_restore_all,
                    "train_sec": round(train_sec, 2),
                    "zeroshot_m7_lookahead_gpu_ms": round(zs_m7_la_ms, 2),
                    "zeroshot_m7_lookahead_ms_per_canyon": round(zs_m7_la_ms / max(1, len(zs_m7_recs)), 4),
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "wall_1_to_5_trained_and_zeroshot_a5_n12": ev_5,
                "live_shootout_m5_t12_12x_budget_cut": {
                    "random_top5": shoot_t12_rnd,
                    "unified_holo_v5_top5": shoot_t12_uni,
                    "unified_vs_random_drop_ratio_x": round(shoot_t12_uni["live_total_viol_drop"] / max(1, shoot_t12_rnd["live_total_viol_drop"]), 3),
                },
                "live_shootout_m6_t18_19x_budget_cut": {
                    "random_top8": shoot_m6_rnd,
                    "unified_holo_v5_top8": shoot_m6_uni,
                    "unified_vs_random_drop_ratio_x": round(shoot_m6_uni["live_total_viol_drop"] / max(1, shoot_m6_rnd["live_total_viol_drop"]), 3),
                },
                "zeroshot_live_shootout_m7_t28_31_5x_budget_cut": {
                    "m7_benchmark_stats": zs_m7_stats,
                    "random_top12": shoot_m7_rnd,
                    "unified_zeroshot_lookahead_zeroed_top12": shoot_m7_zs_masked,
                    "unified_holo_v5_zeroshot_top12": shoot_m7_zs,
                    "zeroshot_vs_random_drop_ratio_x": round(shoot_m7_zs["live_total_viol_drop"] / max(1, shoot_m7_rnd["live_total_viol_drop"]), 3),
                },
                "passed": True,
            }
            out_p = THIS_DIR / "unified_multidim_holo_brain_v421_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V421_UNIFIED_MULTIDIM_BRAIN_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
