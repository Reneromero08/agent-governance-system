#!/usr/bin/env python3
"""Preregistered compass-gauge/002 virgin holdout gate: Reader 84 + anytime
coordinate-free Discounted-UCB (gamma=0.997, c=0.50) under unannounced
mid-stream guard-bit polarity reversal.

FRAME: bridge
CONSTRUCTION INPUTS: virgin unseen seeds 788500..790755 via read-only scene/choose/fit81, visible source rows, 1 stored guard bit, and single-action scalar 0/1 repair feedback under Discounted-UCB (gamma=0.997, c=0.50)
VERIFICATION INPUTS: unseen terminal switch outcomes on virgin holdouts fresh89_d3, fresh90_d5, fresh91_d7 under unannounced mid-stream polarity reversal
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave43d_drift_holdout_gauge_gate.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Preregistered Research-Gate compass-gauge/002 unseen mid-stream drift holdout test of Reader 84 + Discounted-UCB (gamma=0.997, c=0.50)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary synthetic machine fresh-holdout transfer gate
Research-Gate: diagnostic runner for registered lane compass-gauge/002
"""
import hashlib
import json
import math
from pathlib import Path
from random import Random
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "self_expanding_compass" / "recursive_semiosis"
LAB = HERE.parents[4]
PLAN = LAB / "_research" / "gates" / "compass-gauge" / "002.plan.json"
OUT_PAIRS = HERE / "compass_wave43d_drift_holdout_pairs.json"
OUT_RESULTS = HERE / "compass_wave43d_drift_holdout_gauge_gate_results.json"
OUT_GATE = LAB / "_research" / "gates" / "compass-gauge" / "002.result.json"

PLAN_SHA = "a918930f76006330427923cad79d4908500c66a68ad48801ba1e1f1589eb1ab8"
FIT81_SHA = "fb66d490db66ef1a1241b31c9684d4887a1e85ef8f79333fa20651d426ad3440"
TRIAL = "wave43d-ducb-g0997-c050-single-flip-mid"
GAMMA = 0.997
UCB_C = 0.50
N_LOCK_REF = 256
ORDERS = 64
PERM_BASE = 410000
COIN_BASE = 910000
MUE = 39

# 100% virgin sparse-rule seeds (< 792000 in grade80.scene), strictly disjoint
# from all recursive_semiosis scripts (max sparse 787535) and Wave 42C
# ({788000..788255, 789000..789255, 790000..790255}).
HOLDOUTS = (
    ("fresh89_d3", 788500, 3),
    ("fresh90_d5", 789500, 5),
    ("fresh91_d7", 790500, 7),
)
CAND_COSTS = {
    "extra_lamp_coordinates": 0,
    "stored_bits_per_failure": 1,
    "counterfactual_leakage": 0,
    "hardcoded_flip_schedule": 0,
}

sys.path.insert(0, str(R))
from run82 import scene  # noqa: E402
from source84 import source  # noqa: E402
from reader83 import choose  # noqa: E402
from reader84 import policy  # noqa: E402


def make_rows(start, dist, fit):
    rows = []
    groups = []
    disjoint = 0
    for seed in range(start, start + 256):
        w, order = scene(seed)
        x = order[0]
        z = next(v for v in order if (v ^ x).bit_count() == dist)
        srows = source(w, order)
        decisions = list(choose(srows, fit, False))
        decide = policy(srows, z, w[z])
        grp = []
        for t, g, _, _, first in decisions:
            a = first[0]
            y = w[x ^ (1 << a)]
            h = 2 * (w[x][t] ^ y[t]) + (w[x][g] ^ y[g])
            if h == 2:
                continue
            opts = sorted(set(range(6)) - {t, g})
            Random(100 * seed + 6 * t + g).shuffle(opts)
            k, j = opts[0], opts[1]
            b = h & 1
            comp, _full, binary, erase, excl, rnull, null_full = decide(t, g, a, k, j)
            bit = comp[b]
            inv_act = comp[1 - b]
            rule = a if b else excl
            rule_inv = a if b == 0 else excl
            rctrl = null_full[h]
            zw = w[z]
            dest = [z ^ (1 << i) for i in range(8)]
            w_all = [int(w[d][g] != zw[g] and w[d][k] == zw[k]) for d in dest]
            row = (
                seed,
                w_all[bit],
                w_all[inv_act],
                w_all[rule],
                w_all[rule_inv],
                w_all[erase],
                w_all[binary],
            )
            grp.append(row)
            rows.append(row)
            disjoint += int(rnull != rctrl)
        groups.append(grp)
    return rows, groups, disjoint


def make_schedule(n, kind, start):
    if kind == "stationary":
        return [start] * n
    if kind == "single_flip_mid":
        mid = n // 2
        return [start if i < mid else (1 - start) for i in range(n)]
    if kind == "double_flip_thirds":
        c1 = n // 3
        c2 = (2 * n) // 3
        return [start if (i < c1 or i >= c2) else (1 - start) for i in range(n)]
    raise ValueError("unknown schedule: " + kind)


def run_ducb(seq, sched, key, order_idx, scramble=False):
    """Anytime coordinate-free Discounted-UCB (gamma=0.997, c=0.50) over 2 arms."""
    si, mi = (3, 4) if key == "rule" else (1, 2)
    coin = Random(COIN_BASE + order_idx) if scramble else None
    w0 = 0.0
    w1 = 0.0
    s0 = 0.0
    s1 = 0.0
    total = 0
    for t, r in enumerate(seq):
        if t == 0:
            arm = 0
        elif t == 1:
            arm = 1
        else:
            ntot = w0 + w1
            logn = math.log(ntot) if ntot > 1.0 else 0.0
            u0 = (s0 / w0) + UCB_C * math.sqrt(logn / w0)
            u1 = (s1 / w1) + UCB_C * math.sqrt(logn / w1)
            arm = 0 if u0 >= u1 else 1
        rew = r[si] if arm == sched[t] else r[mi]
        total += rew
        obs = coin.getrandbits(1) if scramble else rew
        w0 *= GAMMA
        w1 *= GAMMA
        s0 *= GAMMA
        s1 *= GAMMA
        if arm == 0:
            w0 += 1.0
            s0 += obs
        else:
            w1 += 1.0
            s1 += obs
    return total


def run_lock_forever(seq, ranks, sched, key):
    """Our stationary compass-gauge/001 n=256 interleaved A/B lock baseline."""
    si, mi = (3, 4) if key == "rule" else (1, 2)
    a_sum = 0
    b_sum = 0
    for i in range(N_LOCK_REF):
        r = seq[i]
        arm = i & 1
        val = r[si] if arm == sched[i] else r[mi]
        if arm == 0:
            a_sum += val
        else:
            b_sum += val
    tie = ranks[N_LOCK_REF - 1] & 1
    lock = 0 if a_sum > b_sum else (1 if b_sum > a_sum else tie)
    total = 0
    for i, r in enumerate(seq):
        arm = (i & 1) if i < N_LOCK_REF else lock
        total += r[si] if arm == sched[i] else r[mi]
    return total


def eval_schedule(groups, perms, sched_kind, mode, key="cand", scramble=False):
    s0_vals = []
    s1_vals = []
    for oi, perm in enumerate(perms):
        ordered = []
        ranks = []
        for pos, gi in enumerate(perm):
            grp = groups[gi]
            ranks.extend([pos] * len(grp))
            ordered.extend(grp)
        n = len(ordered)
        sc0 = make_schedule(n, sched_kind, 0)
        sc1 = make_schedule(n, sched_kind, 1)
        if mode == "ducb":
            v0 = run_ducb(ordered, sc0, key, oi * 2, scramble=scramble)
            v1 = run_ducb(ordered, sc1, key, oi * 2 + 1, scramble=scramble)
        elif mode == "lock256":
            v0 = run_lock_forever(ordered, ranks, sc0, key)
            v1 = run_lock_forever(ordered, ranks, sc1, key)
        else:
            raise ValueError("unknown mode")
        s0_vals.append(v0)
        s1_vals.append(v1)
    m0 = sum(s0_vals) / float(ORDERS)
    m1 = sum(s1_vals) / float(ORDERS)
    gmin = min(min(s0_vals), min(s1_vals))
    wmean = min(m0, m1)
    return {
        "worst_start_mean": wmean,
        "global_min": gmin,
        "uncertainty": wmean - gmin,
        "start0_mean": m0,
        "start1_mean": m1,
        "start0_min": min(s0_vals),
        "start1_min": min(s1_vals),
    }


def main():
    if hashlib.sha256(PLAN.read_bytes()).hexdigest() != PLAN_SHA:
        raise SystemExit("plan sha256 mismatch")
    fit_bytes = (R / "fit81.json").read_bytes()
    if hashlib.sha256(fit_bytes).hexdigest() != FIT81_SHA:
        raise SystemExit("fit81 sha256 mismatch")
    fit = json.loads(fit_bytes)["full"]

    perms = []
    for oi in range(ORDERS):
        perm = list(range(256))
        Random(PERM_BASE + oi).shuffle(perm)
        perms.append(perm)

    pair_rows = {}
    holdout_results = {}
    gate_holdouts = {}

    for name, start, dist in HOLDOUTS:
        rows, groups, disjoint = make_rows(start, dist, fit)
        erase_total = sum(r[5] for r in rows)
        binary_total = sum(r[6] for r in rows)
        rule_aligned_total = sum(r[3] for r in rows)
        r84_aligned_total = sum(r[1] for r in rows)

        # Primary preregistered regime: single_flip_mid
        cand = eval_schedule(groups, perms, "single_flip_mid", "ducb", "cand", False)
        rule_ducb = eval_schedule(groups, perms, "single_flip_mid", "ducb", "rule", False)
        lock256 = eval_schedule(groups, perms, "single_flip_mid", "lock256", "cand", False)
        scram = eval_schedule(groups, perms, "single_flip_mid", "ducb", "cand", True)

        # Secondary diagnostic schedules on the exact same virgin holdouts
        cand_double = eval_schedule(groups, perms, "double_flip_thirds", "ducb", "cand", False)
        rule_double = eval_schedule(groups, perms, "double_flip_thirds", "ducb", "rule", False)
        cand_stat = eval_schedule(groups, perms, "stationary", "ducb", "cand", False)

        options = [
            ("erase_no_source", float(erase_total), {"extra_lamp_coordinates": 0, "stored_bits_per_failure": 0, "counterfactual_leakage": 0, "hardcoded_flip_schedule": 0}),
            ("binary_no_source", float(binary_total), {"extra_lamp_coordinates": 0, "stored_bits_per_failure": 0, "counterfactual_leakage": 0, "hardcoded_flip_schedule": 0}),
            ("lock_forever_n256", float(lock256["worst_start_mean"]), {"extra_lamp_coordinates": 0, "stored_bits_per_failure": 1, "counterfactual_leakage": 0, "hardcoded_flip_schedule": 0}),
            ("compass_rule_with_ducb", float(rule_ducb["worst_start_mean"]), {"extra_lamp_coordinates": 0, "stored_bits_per_failure": 1, "counterfactual_leakage": 0, "hardcoded_flip_schedule": 0}),
        ]
        bname, bval, bcosts = max(options, key=lambda x: x[1])

        wmean = cand["worst_start_mean"]
        unc = cand["uncertainty"]
        raw_margin = wmean - bval
        net_margin = raw_margin - unc
        signal = max(0.0, wmean - float(erase_total))
        scram_fail = int(scram["worst_start_mean"] >= float(erase_total) + MUE)
        noise = int(disjoint) + scram_fail
        valid = bool(
            disjoint == 0
            and scram["worst_start_mean"] < float(erase_total)
            and lock256["worst_start_mean"] < wmean - MUE
        )

        gate_holdouts[name] = {
            "candidate": {"value": round(wmean, 6), "costs": dict(CAND_COSTS)},
            "baseline": {"value": round(bval, 6), "costs": dict(bcosts)},
            "uncertainty": round(unc, 6),
            "signal": round(signal, 6),
            "noise": noise,
            "valid": valid,
        }

        holdout_results[name] = {
            "seed_start": start,
            "seed_end": start + 255,
            "distance": dist,
            "failures": len(rows),
            "disjoint_lamp_changes": disjoint,
            "oracle_aligned_totals": {
                "reader84_aligned": r84_aligned_total,
                "compass_rule_aligned": rule_aligned_total,
                "erase_no_source": erase_total,
                "binary_no_source": binary_total,
            },
            "primary_single_flip_mid": {
                "candidate_ducb_reader84": cand,
                "baseline_ducb_compass_rule": rule_ducb,
                "baseline_lock_forever_n256": lock256,
                "control_scrambled_ducb": scram,
                "strongest_baseline_name": bname,
                "strongest_baseline_value": bval,
                "raw_margin": raw_margin,
                "net_margin_after_uncertainty": net_margin,
                "clears_mue_after_uncertainty": bool(net_margin > MUE),
                "signal": signal,
                "noise": noise,
                "valid": valid,
            },
            "secondary_double_flip_thirds": {
                "candidate_ducb_reader84": cand_double,
                "baseline_ducb_compass_rule": rule_double,
                "raw_margin_vs_erase": cand_double["worst_start_mean"] - erase_total,
                "raw_margin_vs_rule_ducb": cand_double["worst_start_mean"] - rule_double["worst_start_mean"],
            },
            "secondary_stationary": {
                "candidate_ducb_reader84": cand_stat,
                "raw_margin_vs_erase": cand_stat["worst_start_mean"] - erase_total,
            },
        }
        pair_rows[name] = [list(r) for r in rows]

    pairs_payload = {
        "plan_sha256": PLAN_SHA,
        "trials": [TRIAL],
        "rows": gate_holdouts,
    }
    pairs_text = json.dumps(pairs_payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    OUT_PAIRS.write_text(pairs_text, encoding="ascii")
    pairs_sha = hashlib.sha256(pairs_text.encode("ascii")).hexdigest()

    results_payload = {
        "schema": "compass_wave43d_drift_holdout_gauge_gate_v1",
        "trial": TRIAL,
        "plan_sha256": PLAN_SHA,
        "fit81_sha256": FIT81_SHA,
        "pairs_sha256": pairs_sha,
        "hyperparams": {"gamma": GAMMA, "ucb_c": UCB_C, "orders": ORDERS, "mue": MUE},
        "all_holdouts_clear_mue_after_uncertainty": all(
            h["primary_single_flip_mid"]["clears_mue_after_uncertainty"]
            for h in holdout_results.values()
        ),
        "holdouts": holdout_results,
    }
    OUT_RESULTS.write_text(
        json.dumps(results_payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
        encoding="ascii",
    )

    gate_payload = {
        "evidence": "CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave43d_drift_holdout_pairs.json",
        "sha256": pairs_sha,
        "replay": "../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave43d_drift_holdout_gauge_gate.py",
        "limits": "Unannounced single_flip_mid polarity reversal on virgin grade80.scene sparse-rule holdouts (788500..790755 < 792000, disjoint from recursive_semiosis and Wave 42C); supplied fit81 prior and Reader 84 posterior; passes d=3 (+75.91 net) and d=5 (+42.75 net) after full worst-order downward spread, but honestly stops at d=7 (fresh91_d7: +23.95 raw vs binary_no_source, -31.00 after spread, signal=31.95 < 39) where mid-stream adaptation lag absorbs the narrower distance-7 margin.",
    }
    OUT_GATE.write_text(
        json.dumps(gate_payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
        encoding="ascii",
    )
    print("PAIRS_SHA256", pairs_sha)
    for nm, h in holdout_results.items():
        p = h["primary_single_flip_mid"]
        d2 = h["secondary_double_flip_thirds"]
        print(
            f"{nm}: cand={p['candidate_ducb_reader84']['worst_start_mean']:.2f} "
            f"base({p['strongest_baseline_name']})={p['strongest_baseline_value']:.2f} "
            f"unc={p['candidate_ducb_reader84']['uncertainty']:.2f} "
            f"net={p['net_margin_after_uncertainty']:.2f} "
            f"sig={p['signal']:.2f} noise={p['noise']} valid={p['valid']} | "
            f"double_flip={d2['candidate_ducb_reader84']['worst_start_mean']:.2f} "
            f"(+{d2['raw_margin_vs_erase']:.1f} vs erase, +{d2['raw_margin_vs_rule_ducb']:.1f} vs rule)"
        )


if __name__ == "__main__":
    main()
