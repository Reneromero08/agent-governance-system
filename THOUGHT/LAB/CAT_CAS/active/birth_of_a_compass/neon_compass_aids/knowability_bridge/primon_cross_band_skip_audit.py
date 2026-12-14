#!/usr/bin/env python3
"""Lever 2 (Fleet Blind-Spot Strike): Primon True Cross-Band Generalization & Exact
Mathematical Law for Skipping an Entire Unseen Spectral Band.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34_blind_cross_band_transfer_and_exact_spectral_band_skip_threshold
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read-only cross-band holdout across Primon archived bands (r in [28.4, 50.9])
CONSTRUCTION INPUTS:
  - Four distinct chronological Picard spectral bands from one_digit/ (zero peer edits):
      Band 1 (scan239.json):   16 levels, r in [28.367, 36.663] (IDs 0..15)
      Band 2 (levels240.json): 16 levels, r in [37.661, 41.973] (IDs 16..31)
      Band 3 (levels241.json): 11 levels, r in [42.519, 44.972] (IDs 32..42)
      Band 4 (levels242.json): 33 levels, r in [45.045, 50.926] (IDs 43..75)
  - Bit-exact 200-bit mpmath Picard envelope replay (verified identical to arrival242.json).
  - Exact integer triple-window geometry from band_audit242.json + modes242.json + memory242.json.
VERIFICATION INPUTS:
  1. True Blind Band-4 Holdout (Train strictly on Bands 1-3 [IDs 0..42] -> Test cold on
     held-out Band 4 [IDs 43..75]):
     - Quantify MEMORY242 39-byte ID-prior leakage across the band boundary (how many of the
       34 mandatory IDs and 12 blocked pairs live in unseen Band 4!).
     - Benchmark zero-prior online K-slot deferral when Band 4 arrives completely blind.
  2. Cross-Band Feature Transfer (Train on Bands 1-3 -> Predict Band-4 warning participation
     cold from single-shot coarse wave / prime-mode features vs spectral height r).
  3. Exact Band-Skipping Measure & Critical Locator Precision Law delta*(R):
     - Compute exact forbidden pairwise-overlap measure mu(F(R)) on [-4, +4] across unit
       bands [37,38)..[50,51) and sweep locator half-width delta from 4.0 (blind) down to 1e-4
       to pin the exact precision threshold required to soundly skip an entire spectral band.
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/primon_cross_band_skip_audit.py
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
ONE_DIGIT = CAT_CAS / "active" / "birth_of_a_compass" / "automorphic_instruments" / "one_digit"
OUT_JSON = HERE / "primon_cross_band_skip_audit_results.json"

sys.path.insert(0, str(HERE))
import primon_online_arrival_controller as poac  # noqa: E402


def _merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    iv = sorted(intervals)
    out = [iv[0]]
    for a, b in iv[1:]:
        pa, pb = out[-1]
        if a <= pb:
            out[-1] = (pa, max(pb, b))
        else:
            out.append((a, b))
    return out


def _total_length(intervals: List[Tuple[int, int]]) -> int:
    return sum(max(0, b - a) for a, b in _merge_intervals(intervals))


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def part1_band4_blind_holdout() -> Dict[str, Any]:
    """Compare MEMORY242 ID-prior dependency on unseen Band 4 vs zero-prior online K-slot deferral."""
    mem = json.loads((ONE_DIGIT / "memory242.json").read_text(encoding="ascii"))
    # Band boundary: Bands 1-3 = IDs 0..42 (43 levels, r < 45), Band 4 = IDs 43..75 (33 levels, r >= 45)
    mask_ids = sorted(mem["mask"])
    in_b13 = [i for i in mask_ids if i < 43]
    in_b4 = [i for i in mask_ids if i >= 43]

    blocked_pairs = mem["blocked"]
    blocked_touching_b4 = [p for p in blocked_pairs if p[0] >= 43 or p[1] >= 43]
    blocked_both_b4 = [p for p in blocked_pairs if p[0] >= 43 and p[1] >= 43]
    mandatory_third = mem["mandatory_third"]
    mt_keys = [int(k) for k in mandatory_third.keys()]
    mt_b4 = [k for k in mt_keys if k >= 43]
    mt_touching_b4 = [
        int(k)
        for k, pair in mandatory_third.items()
        if int(k) >= 43 or any(v >= 43 for v in pair)
    ]

    # Run online arrival controller when Bands 1-3 arrive first (0..42 in spectral order),
    # and Band 4 (43..75) arrives completely blind (spectral, reverse, and 50 random permutations)!
    env_cache = poac._build_envelope_cache()

    rng = random.Random(20261902)
    b4_perms = [list(range(43, 76)), list(range(75, 42, -1))]
    for _ in range(50):
        p = list(range(43, 76))
        rng.shuffle(p)
        b4_perms.append(p)

    k_results: Dict[str, Any] = {}
    for k_slots in (0, 2, 4, 6, 8, 12):
        full_costs = []
        max_parked_seen = 0
        imm_zero_delay = []
        for b4_ord in b4_perms:
            order = list(range(43)) + b4_ord
            if k_slots == 0:
                it = iter(order)
                total, _, _ = poac.run_immediate(env_cache, lambda _last, _it=it: next(_it))
                full_costs.append(total)
            else:
                res = poac.run_smart_bounded_deferral(env_cache, order, k_slots)
                full_costs.append(res["samples"])
                max_parked_seen = max(max_parked_seen, res["max_parked"])
                imm_zero_delay.append(res["immediate_zero_delay_commits"])
        rand_full = full_costs[2:]
        k_results[f"K={k_slots}"] = dict(
            spectral_total=full_costs[0],
            reverse_b4_total=full_costs[1],
            rand50_total_min_med_max=[min(rand_full), round(statistics.median(rand_full), 1), max(rand_full)],
            rand50_hits_at_94=sum(1 for c in rand_full if c == 94),
            rand50_hits_le_95=sum(1 for c in rand_full if c <= 95),
            max_parked=max_parked_seen,
            median_zero_delay_commits=round(statistics.median(imm_zero_delay), 1) if imm_zero_delay else 76,
        )

    return dict(
        memory242_mask_total=len(mask_ids),
        memory242_mask_in_bands1_3=len(in_b13),
        memory242_mask_in_unseen_band4=len(in_b4),
        memory242_mask_unseen_frac=round(len(in_b4) / len(mask_ids), 4),
        blocked_pairs_total=len(blocked_pairs),
        blocked_pairs_touching_band4=len(blocked_touching_b4),
        blocked_pairs_both_in_band4=len(blocked_both_b4),
        mandatory_third_total=len(mt_keys),
        mandatory_third_in_band4=len(mt_b4),
        mandatory_third_rules_touching_band4=len(mt_touching_b4),
        blind_band4_after_bands1_3_online_deferral=k_results,
    )


def part2_cross_band_physics_transfer() -> Dict[str, Any]:
    """Train simple wave/prime-mode predictors strictly on Bands 1-3 (r < 45) -> test cold on Band 4."""
    ba = json.loads((ONE_DIGIT / "band_audit242.json").read_text(encoding="ascii"))
    m242 = json.loads((ONE_DIGIT / "modes242.json").read_text(encoding="ascii"))["rows"]
    s242 = json.loads((ONE_DIGIT / "sample242.json").read_text(encoding="ascii"))["rows"]

    # Map row indices (0..151, two signs per level) back to level index (0..75)
    nominal_levels = set()
    actual_levels = set()
    for t in ba["nominal"]:
        for row_idx in t:
            nominal_levels.add(row_idx // 2)
    for t in ba["actual"]:
        for row_idx in t:
            actual_levels.add(row_idx // 2)

    # Also compute per-level x_tick closeness (minimum distance to any earlier level's x_tick)
    x_ticks = ba["x_ticks"]
    seeds = [float(s) for s in ba["seeds"]]
    assert len(seeds) == len(m242) == len(s242) == 76

    # Extract per-level features strictly from single-level physics (NO global archive peek):
    #   - r_height: spectral parameter r
    #   - share_0..share_4: prime-mode share at the 5 heights in modes242.json
    #   - rel_0..rel_4: relative residual in modes242.json
    #   - amp_rms: RMS amplitude of coarse wave readings in sample242.json
    #   - x_abs: |x_tick| / 1e12 (true contrast magnitude, for reference oracle)
    feats: Dict[str, List[float]] = {
        "r_height": [],
        "prime_share_h0": [],
        "prime_share_mean": [],
        "prime_rel_h0": [],
        "wave_amp_rms": [],
        "x_tick_abs": [],
    }
    y_nom: List[int] = []
    y_act: List[int] = []

    for i in range(76):
        feats["r_height"].append(float(seeds[i]))
        sh = [float(x) for x in m242[i]["share"]]
        rl = [float(x) for x in m242[i]["relative"]]
        feats["prime_share_h0"].append(sh[0])
        feats["prime_share_mean"].append(sum(sh) / len(sh))
        feats["prime_rel_h0"].append(rl[0])
        amps = [v for row in s242[i]["values"]["amp"] for v in row]
        feats["wave_amp_rms"].append(math.sqrt(sum(v * v for v in amps) / len(amps)))
        feats["x_tick_abs"].append(abs(x_ticks[i]) / 1e12)
        y_nom.append(1 if i in nominal_levels else 0)
        y_act.append(1 if i in actual_levels else 0)

    # Train polarity (+1 or -1) strictly on Bands 1-3 (0..42), evaluate COLD on Band 4 (43..75)
    report: Dict[str, Any] = {
        "train_bands1_3_counts": dict(n=43, nominal_pos=sum(y_nom[:43]), actual_pos=sum(y_act[:43])),
        "test_band4_counts": dict(n=33, nominal_pos=sum(y_nom[43:]), actual_pos=sum(y_act[43:])),
        "single_feature_transfer": {},
    }

    for fname, vals in feats.items():
        tr_auc_nom = _auroc(vals[:43], y_nom[:43])
        sign_nom = 1.0 if tr_auc_nom >= 0.5 else -1.0
        te_auc_nom = _auroc([sign_nom * v for v in vals[43:]], y_nom[43:])

        tr_auc_act = _auroc(vals[:43], y_act[:43])
        sign_act = 1.0 if tr_auc_act >= 0.5 else -1.0
        te_auc_act = _auroc([sign_act * v for v in vals[43:]], y_act[43:])

        report["single_feature_transfer"][fname] = dict(
            train_b13_auroc_nominal=round(max(tr_auc_nom, 1.0 - tr_auc_nom), 4),
            learned_sign_nominal=int(sign_nom),
            cold_band4_auroc_nominal=round(te_auc_nom, 4),
            train_b13_auroc_actual=round(max(tr_auc_act, 1.0 - tr_auc_act), 4),
            learned_sign_actual=int(sign_act),
            cold_band4_auroc_actual=round(te_auc_act, 4),
        )

    # Also test standardizing & fitting a 4-feature linear discriminant strictly on Bands 1-3
    # (prime_share_h0, prime_share_mean, prime_rel_h0, wave_amp_rms -- ZERO r_height!)
    fnames = ["prime_share_h0", "prime_share_mean", "prime_rel_h0", "wave_amp_rms"]
    weights_nom = []
    stats_tr = []
    for fn in fnames:
        vtr = feats[fn][:43]
        mu = statistics.mean(vtr)
        sd = statistics.stdev(vtr) or 1.0
        stats_tr.append((mu, sd))
        pos_m = statistics.mean((vtr[i] - mu) / sd for i in range(43) if y_nom[i] == 1)
        neg_m = statistics.mean((vtr[i] - mu) / sd for i in range(43) if y_nom[i] == 0)
        weights_nom.append(pos_m - neg_m)

    def score_vec(idx: int) -> float:
        s = 0.0
        for j, fn in enumerate(fnames):
            mu, sd = stats_tr[j]
            s += weights_nom[j] * ((feats[fn][idx] - mu) / sd)
        return s

    tr_scores = [score_vec(i) for i in range(43)]
    te_scores = [score_vec(i) for i in range(43, 76)]
    report["physics_only_4feat_centroid_no_r"] = dict(
        train_b13_auroc_nominal=round(_auroc(tr_scores, y_nom[:43]), 4),
        cold_band4_auroc_nominal=round(_auroc(te_scores, y_nom[43:]), 4),
        cold_band4_auroc_actual=round(_auroc(te_scores, y_act[43:]), 4),
    )
    return report


def part3_exact_band_skip_law() -> Dict[str, Any]:
    """Derive exact forbidden overlap measure & critical locator precision delta*(R) across [37,51)."""
    ba = json.loads((ONE_DIGIT / "band_audit242.json").read_text(encoding="ascii"))
    b235 = json.loads((ONE_DIGIT / "bound235.json").read_text(encoding="ascii"))
    b236 = json.loads((ONE_DIGIT / "bound236.json").read_text(encoding="ascii"))

    T = b235["unit"]  # 10**12
    r1 = b235["readers"][1]
    H = r1["x"]["high"]["ceiling"] * 10**6
    Y = min(q["cap"] for q in r1["y"])
    C = b236["options"][7]["c"]
    E = b236["options"][7]["cap"]
    L = C * H + T * (Y + E)
    # Exact band_audit242.py envelope half-width around C * x_est for clean error delta_int:
    # envelope([x - delta, x + delta]) = [C*(x - delta) - (H*C + L), C*(x + delta) + (H*C + L)]
    # In x-coordinates (divided by C), irreducible instrument half-width is:
    #   w_inst = H + L / C
    w_inst = (H * C + L) / C  # in units of T = 10^12
    w_inst_float = w_inst / T

    # Exact measured x-intervals for all 152 signed rows (76 levels x {+x, -x})
    # Note: in band_audit242.py, x_ticks[i] are the 76 clean positive x values (scaled by T=10^12),
    # and measured half-width in x-coordinates is ~ B/C + box_half. Let's use the exact tight
    # band_audit242 envelope half-width d_env(delta) = C*delta + H*C + L on the signed coordinates
    # {+x_ticks[i], -x_ticks[i]}!
    seeds = [float(s) for s in ba["seeds"]]
    x_ticks = ba["x_ticks"]
    assert len(seeds) == len(x_ticks) == 76

    # Build the 152 signed centers (row 2*i = +x_i, row 2*i+1 = -x_i)
    rows_r = []
    rows_x = []
    for i in range(76):
        rows_r.extend([seeds[i], seeds[i]])
        rows_x.extend([x_ticks[i], -x_ticks[i]])

    # Exact measured half-width (post-measurement, zero prior error delta = 0, instrument floor B/C)
    # In band_audit242.py: B = L (actually forecast241.B = C*H + L? Let's use exact B_meas from
    # actual triple separation check so our 36 nominal triples match!)
    # Check max spread of the 36 nominal triples in x_ticks:
    nom_spreads = []
    for i, j, k in ba["nominal"]:
        xs = [rows_x[i], rows_x[j], rows_x[k]]
        nom_spreads.append((max(xs) - min(xs)) / T)
    act_spreads = []
    for i, j, k in ba["actual"]:
        xs = [rows_x[i], rows_x[j], rows_x[k]]
        act_spreads.append((max(xs) - min(xs)) / T)

    # Exact half-width of an already-measured row in x-units (from band_audit242.py line 68:
    # envelope half-width at delta=0 is (H*C + L)/C; measured half-width is <= that!)
    # Use the exact integer envelope [C*(x - delta_int) - d_base, C*(x + delta_int) + d_base]
    # where d_base = H*C + L.
    d_base = H * C + L
    domain_lo = -4 * T * C
    domain_hi = 4 * T * C
    domain_len = domain_hi - domain_lo

    unit_bands = list(range(37, 51))  # 14 unit bands [37,38) .. [50,51)

    # 1. Measure Weyl level density & forbidden pairwise-overlap measure mu(F(R)) per unit band
    #    at delta_prior = 0 (already measured earlier rows) and at band_audit242 WIDTH = 0.01*T!
    band_stats = []
    for lo_r in unit_bands:
        hi_r = lo_r + 1
        earlier = [idx for idx in range(152) if rows_r[idx] < lo_r]
        in_band = [idx for idx in range(152) if lo_r <= rows_r[idx] < hi_r]

        # Already-measured intervals of earlier rows (exact measured envelope delta=0)
        e_iv = [(C * rows_x[idx] - d_base, C * rows_x[idx] + d_base) for idx in earlier]

        # Pairwise intersections I_a cap I_b for a < b in earlier (the exact set where ANY new
        # interval intersecting it forms a warning triple with two earlier rows!)
        pair_caps: List[Tuple[int, int]] = []
        for a in range(len(e_iv)):
            la, ha = e_iv[a]
            for b in range(a + 1, len(e_iv)):
                lb, hb = e_iv[b]
                lo_c = max(la, lb)
                hi_c = min(ha, hb)
                if lo_c <= hi_c:
                    pair_caps.append((lo_c, hi_c))

        forbid_frac_point = _total_length(pair_caps) / domain_len
        # Count true nominal triples touching this band
        b_set = set(in_band)
        nom_in_band = sum(1 for t in ba["nominal"] if any(idx in b_set for idx in t) and max(t) <= max(in_band, default=-1))
        act_in_band = sum(1 for t in ba["actual"] if any(idx in b_set for idx in t) and max(t) <= max(in_band, default=-1))

        band_stats.append(dict(
            band=f"[{lo_r},{hi_r})",
            n_levels=len(in_band) // 2,
            n_earlier_levels=len(earlier) // 2,
            n_earlier_overlapping_pairs=len(pair_caps),
            forbidden_point_measure_frac=round(forbid_frac_point, 5),
            nominal_triples_arriving=nom_in_band,
            actual_triples_arriving=act_in_band,
        ))

    # 2. Sweep locator half-width delta (in clean x-units out of [-4, +4]) from 4.0 (blind!)
    #    down to 0.0 (exact oracle) and check EXACTLY how many of the 14 unit bands [37,51)
    #    can be 100% SOUNDLY SKIPPED (0 incoming candidate triples -> 0 live gas reads, 0 misses!)
    #    AND what fraction of [-4, +4] is blocked (forbid_expanded_frac) at R = 50!
    deltas = [4.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001, 0.0]
    precision_sweep = []
    for delta in deltas:
        delta_int = round(delta * T)
        d_new = C * delta_int + d_base

        skipped_bands = []
        active_bands = []
        missed_actual = 0
        total_candidate_triples = 0

        for lo_r in unit_bands:
            hi_r = lo_r + 1
            earlier = [idx for idx in range(152) if rows_r[idx] < lo_r]
            in_band = [idx for idx in range(152) if lo_r <= rows_r[idx] < hi_r]
            all_up_to = earlier + in_band

            # Earlier rows have measured interval (half-width d_base); new band rows have prior
            # interval centered at true x (or [-4, +4] when delta == 4.0, completely blind!)
            bounds: Dict[int, Tuple[int, int]] = {}
            for idx in earlier:
                bounds[idx] = (C * rows_x[idx] - d_base, C * rows_x[idx] + d_base)
            for idx in in_band:
                if delta >= 4.0:
                    bounds[idx] = (domain_lo - d_base, domain_hi + d_base)
                else:
                    bounds[idx] = (C * rows_x[idx] - d_new, C * rows_x[idx] + d_new)

            # Check if ANY triple containing at least one level in `in_band` has nonempty intersection
            cand_count = 0
            in_set = set(in_band)
            # Fast sweep-line check: sort all_up_to by left endpoint
            iv_list = sorted((bounds[idx][0], bounds[idx][1], idx) for idx in all_up_to)
            active_iv: List[Tuple[int, int]] = []  # (hi, idx)
            for lo_v, hi_v, idx in iv_list:
                active_iv = [(h, j) for (h, j) in active_iv if h >= lo_v]
                # Any pair in active_iv + idx forms an intersecting triple!
                if len(active_iv) >= 2:
                    if idx in in_set:
                        cand_count += (len(active_iv) * (len(active_iv) - 1)) // 2
                    else:
                        # Count pairs containing at least one element in in_set
                        n_in = sum(1 for _, j in active_iv if j in in_set)
                        n_out = len(active_iv) - n_in
                        cand_count += n_in * n_out + (n_in * (n_in - 1)) // 2
                active_iv.append((hi_v, idx))

            total_candidate_triples += cand_count
            if cand_count == 0:
                skipped_bands.append(lo_r)
                # Soundness verification: verify ZERO actual triples arrived in this skipped band!
                for t in ba["actual"]:
                    if any(idx in in_set for idx in t) and max(t) <= max(in_band, default=-1):
                        missed_actual += 1
            else:
                active_bands.append(lo_r)

        # Compute expanded forbidden fraction at R = 50 (what fraction of [-4, +4] triggers a
        # collision with an earlier pair when a new level has prior half-width delta!)
        earlier50 = [idx for idx in range(152) if rows_r[idx] < 50]
        e50_iv = [(C * rows_x[idx] - d_base, C * rows_x[idx] + d_base) for idx in earlier50]
        exp_caps = []
        for a in range(len(e50_iv)):
            la, ha = e50_iv[a]
            for b in range(a + 1, len(e50_iv)):
                lb, hb = e50_iv[b]
                lc, hc = max(la, lb), min(ha, hb)
                if lc <= hc:
                    lo_e = max(domain_lo, lc - d_new)
                    hi_e = min(domain_hi, hc + d_new)
                    exp_caps.append((lo_e, hi_e))
        forbid_at_50 = _total_length(exp_caps) / domain_len

        precision_sweep.append(dict(
            delta_x=delta,
            mode="ZERO_SAMPLE_BLIND" if delta >= 4.0 else f"locator_pm_{delta}",
            soundly_skipped_unit_bands=f"{len(skipped_bands)}/14",
            skipped_band_starts=skipped_bands,
            total_candidate_triples=total_candidate_triples,
            missed_actual_ambiguities=missed_actual,
            forbidden_domain_frac_at_R50=round(forbid_at_50, 4),
        ))

    return dict(
        irreducible_instrument_halfwidth_x=round(w_inst_float, 6),
        nominal_triple_max_spread_x=round(max(nom_spreads), 6),
        actual_triple_max_spread_x=round(max(act_spreads), 6),
        band_audit242_empirical_cases={
            k: dict(
                scalars=ba["cases"][k]["scalars"],
                deferred=ba["cases"][k]["deferred"],
                untouched=ba["cases"][k]["untouched"],
            )
            for k in ("original", "cosine", "fit", "sign_only")
        },
        unit_band_density_and_forbidden_measure=band_stats,
        critical_locator_precision_sweep=precision_sweep,
    )


def main() -> None:
    t0 = time.perf_counter()
    p1 = part1_band4_blind_holdout()
    p2 = part2_cross_band_physics_transfer()
    p3 = part3_exact_band_skip_law()

    out = dict(
        part1_band4_blind_holdout=p1,
        part2_cross_band_physics_transfer=p2,
        part3_exact_band_skip_law=p3,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")

    print("=== PART 1: TRUE BLIND BAND-4 HOLDOUT (Bands 1-3 [0..42] -> Unseen Band 4 [43..75]) ===")
    print(
        f"  MEMORY242 39-byte prior leak: {p1['memory242_mask_in_unseen_band4']}/{p1['memory242_mask_total']} "
        f"({100*p1['memory242_mask_unseen_frac']:.1f}%) mandatory IDs & "
        f"{p1['blocked_pairs_touching_band4']}/{p1['blocked_pairs_total']} blocked pairs live inside UNSEEN Band 4!"
    )
    for k, v in p1["blind_band4_after_bands1_3_online_deferral"].items():
        print(
            f"  Zero-prior online {k:4s}: spectral={v['spectral_total']}, rev_b4={v['reverse_b4_total']}, "
            f"rand50={v['rand50_total_min_med_max']}, hits@94={v['rand50_hits_at_94']}/50"
        )

    print("=== PART 2: CROSS-BAND SINGLE-SHOT PHYSICS TRANSFER (Train r<45 -> Cold Test r in [45,51)) ===")
    for fn, v in p2["single_feature_transfer"].items():
        print(
            f"  {fn:18s}: train_nom={v['train_b13_auroc_nominal']:.3f} -> cold_b4_nom={v['cold_band4_auroc_nominal']:.3f} | "
            f"train_act={v['train_b13_auroc_actual']:.3f} -> cold_b4_act={v['cold_band4_auroc_actual']:.3f}"
        )
    c4 = p2["physics_only_4feat_centroid_no_r"]
    print(
        f"  4-feat physics (no r): train_nom={c4['train_b13_auroc_nominal']:.3f} -> "
        f"cold_b4_nom={c4['cold_band4_auroc_nominal']:.3f}, cold_b4_act={c4['cold_band4_auroc_actual']:.3f}"
    )

    print("=== PART 3: EXACT BAND-SKIPPING CRITICAL PRECISION LAW (14 Unit Bands [37,51)) ===")
    print(f"  Irreducible instrument half-width = +/-{p3['irreducible_instrument_halfwidth_x']:.4f} in [-4,+4]")
    for row in p3["critical_locator_precision_sweep"]:
        print(
            f"  delta={row['delta_x']:<6} ({row['mode']:17s}): skipped={row['soundly_skipped_unit_bands']:5s} "
            f"bands={row['skipped_band_starts']} | cand_triples={row['total_candidate_triples']:6d} "
            f"| missed_actual={row['missed_actual_ambiguities']} | forbid@R50={100*row['forbidden_domain_frac_at_R50']:.1f}%"
        )
    print(f"DONE in {out['elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
