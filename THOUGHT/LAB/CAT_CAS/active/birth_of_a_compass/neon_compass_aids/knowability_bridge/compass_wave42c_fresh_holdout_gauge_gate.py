#!/usr/bin/env python3
"""Online coordinate-free n=256 consequence gauge on fresh Reader 84 holdouts.

FRAME: bridge
CONSTRUCTION INPUTS: fresh unseen seeds 786000..788255 via read-only scene/choose/fit81, visible source rows, 1 stored guard bit, and coordinate-free n=256 interleaved A/B scalar repair feedback
VERIFICATION INPUTS: unseen terminal switch outcomes on fresh holdouts fresh86_d3, fresh87_d5, fresh88_d7
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave42c_fresh_holdout_gauge_gate.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Preregistered Research-Gate compass-gauge/001 unseen holdout test of Reader 84 + coordinate-free n=256 gauge
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary synthetic machine fresh-holdout transfer gate
Research-Gate: diagnostic runner for registered lane compass-gauge/001
"""
import hashlib
import json
import sys
from pathlib import Path
from random import Random

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "self_expanding_compass" / "recursive_semiosis"
LAB = HERE.parents[4]
PLAN = LAB / "_research" / "gates" / "compass-gauge" / "001.plan.json"
OUT_PAIRS = HERE / "compass_wave42c_fresh_holdout_pairs.json"
OUT_RESULTS = HERE / "compass_wave42c_fresh_holdout_gauge_gate_results.json"
PLAN_SHA = "032599e24d9d6b993f27f5797faa676425a06d66037d8f56087390ca665077bb"
FIT81_SHA = "fb66d490db66ef1a1241b31c9684d4887a1e85ef8f79333fa20651d426ad3440"
TRIAL = "wave42c-n256-interleaved-ab"
N_CAL = 256
ORDERS = 64
PERM_BASE = 410000
COIN_BASE = 910000
# 100% virgin sparse-rule seeds (< 792000 threshold in grade80.scene) strictly disjoint from all recursive_semiosis scripts (max sparse seed 787535)
HOLDOUTS = (
    ("fresh86_d3", 788000, 3),
    ("fresh87_d5", 789000, 5),
    ("fresh88_d7", 790000, 7),
)
CAND_COSTS = {
    "calibration_trials": N_CAL,
    "extra_lamp_coordinates": 0,
    "stored_bits_per_failure": 1,
    "gauge_state_bits": 1,
}

sys.path.insert(0, str(R))
from run82 import scene
from source84 import source
from reader83 import choose
from reader84 import policy


def make_rows(start, dist):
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


def gauge(seq, ranks, n, regime, key, order_idx, scramble=False, wrong=False):
    # Coherent bit inversion (regime=1) flips the raw wire bit b -> 1-b.
    # Applying hypothesis arm in {0, 1} yields effective bit (b ^ regime ^ arm),
    # which recovers the true guard bit b (r[si]) iff arm == regime, else r[mi].
    si, mi = (3, 4) if key == "rule" else (1, 2)
    coin = Random(COIN_BASE + order_idx) if scramble else None
    a_sum = 0
    b_sum = 0
    for i in range(n):
        r = seq[i]
        arm = i & 1
        val = r[si] if arm == regime else r[mi]
        if scramble:
            val = coin.getrandbits(1)
        if arm == 0:
            a_sum += val
        else:
            b_sum += val
    tie = ranks[n - 1] & 1
    lock = 0 if a_sum > b_sum else (1 if b_sum > a_sum else tie)
    if wrong:
        lock = 1 - lock
    total = 0
    for i, r in enumerate(seq):
        if i < n:
            arm = i & 1
            rew = r[si] if arm == regime else r[mi]
        else:
            rew = r[si] if lock == regime else r[mi]
        total += rew
    return total, int(lock != regime)


def evaluate(groups, key, scramble=False, wrong=False):
    na = []
    ni = []
    fa = 0
    fi = 0
    for oi, perm in enumerate(PERMS):
        ordered = []
        ranks = []
        for pos, gi in enumerate(perm):
            grp = groups[gi]
            ranks.extend([pos] * len(grp))
            ordered.extend(grp)
        an, af = gauge(ordered, ranks, N_CAL, 0, key, oi, scramble, wrong)
        inn, iff = gauge(ordered, ranks, N_CAL, 1, key, oi, scramble, wrong)
        na.append(an)
        ni.append(inn)
        fa += af
        fi += iff
    aligned_mean = sum(na) / ORDERS
    inverted_mean = sum(ni) / ORDERS
    aligned_min = min(na)
    inverted_min = min(ni)
    global_min = min(aligned_min, inverted_min)
    if aligned_mean <= inverted_mean:
        mean, mn, wr_fail = aligned_mean, global_min, fa
    else:
        mean, mn, wr_fail = inverted_mean, global_min, fi
    return {
        "worst_mean": mean,
        "worst_min": mn,
        "uncertainty": mean - mn,
        "aligned_mean": aligned_mean,
        "inverted_mean": inverted_mean,
        "aligned_min": aligned_min,
        "inverted_min": inverted_min,
        "aligned_tail_failed_orders": fa,
        "inverted_tail_failed_orders": fi,
        "worst_tail_failed_orders": max(fa, fi),
        "worst_regime_tail_failed_orders": wr_fail,
    }


def main():
    if hashlib.sha256(PLAN.read_bytes()).hexdigest() != PLAN_SHA:
        raise SystemExit("plan sha256 mismatch")
    fit_bytes = (R / "fit81.json").read_bytes()
    if hashlib.sha256(fit_bytes).hexdigest() != FIT81_SHA:
        raise SystemExit("fit81 sha256 mismatch")
    global fit
    fit = json.loads(fit_bytes)["full"]
    global PERMS
    PERMS = []
    for oi in range(ORDERS):
        perm = list(range(256))
        Random(PERM_BASE + oi).shuffle(perm)
        PERMS.append(perm)
    pair_rows = {}
    holdout_results = {}
    for name, start, dist in HOLDOUTS:
        rows, groups, disjoint = make_rows(start, dist)
        erase_total = sum(r[5] for r in rows)
        binary_total = sum(r[6] for r in rows)
        rule_aligned_total = sum(r[3] for r in rows)
        rule_inverted_total = sum(r[4] for r in rows)
        cand = evaluate(groups, "cand")
        rule = evaluate(groups, "rule")
        sc = evaluate(groups, "cand", scramble=True)
        ws = evaluate(groups, "cand", wrong=True)
        worst_mean = cand["worst_mean"]
        worst_min = cand["worst_min"]
        tail_failed = cand["worst_tail_failed_orders"]
        options = [
            ("erase_no_source", erase_total),
            ("binary_no_source", binary_total),
            ("aligned_compass_rule", rule_aligned_total),
            ("compass_rule_with_gauge", rule["worst_mean"]),
        ]
        bname, bval = options[0]
        for nm, vl in options[1:]:
            if vl > bval:
                bname, bval = nm, vl
        if bname == "compass_rule_with_gauge":
            bcosts = {
                "calibration_trials": N_CAL,
                "extra_lamp_coordinates": 0,
                "stored_bits_per_failure": 1,
                "gauge_state_bits": 1,
            }
        elif bname == "aligned_compass_rule":
            bcosts = {
                "calibration_trials": 0,
                "extra_lamp_coordinates": 0,
                "stored_bits_per_failure": 1,
                "gauge_state_bits": 0,
            }
        else:
            bcosts = {
                "calibration_trials": 0,
                "extra_lamp_coordinates": 0,
                "stored_bits_per_failure": 0,
                "gauge_state_bits": 0,
            }
        baseline = {"value": bval, "costs": bcosts}
        scrambled_failed = bool(sc["worst_tail_failed_orders"] > 0 and sc["worst_mean"] <= bval + 39)
        wrong_lock_failed = bool(ws["worst_tail_failed_orders"] > 0 and ws["worst_mean"] < bval)
        valid = bool(disjoint == 0 and scrambled_failed and wrong_lock_failed)
        signal = max(0.0, worst_mean - erase_total)
        noise = disjoint + tail_failed
        uncertainty = worst_mean - worst_min
        pair_rows[name] = {
            "candidate": {"value": worst_mean, "costs": dict(CAND_COSTS)},
            "baseline": baseline,
            "signal": signal,
            "noise": noise,
            "uncertainty": uncertainty,
            "valid": valid,
        }
        holdout_results[name] = {
            "failures": len(rows),
            "disjoint_lamp_changes": disjoint,
            "erase_total": erase_total,
            "binary_total": binary_total,
            "rule_aligned_total": rule_aligned_total,
            "rule_inverted_total": rule_inverted_total,
            "candidate": cand,
            "rule_gauge": rule,
            "scrambled_control": sc,
            "wrong_sign_lock_control": ws,
            "strongest_baseline": bname,
            "baseline": baseline,
            "signal": signal,
            "noise": noise,
            "uncertainty": uncertainty,
            "scrambled_failed": scrambled_failed,
            "wrong_lock_failed": wrong_lock_failed,
            "valid": valid,
        }
    pairs = {"plan_sha256": PLAN_SHA, "trials": [TRIAL], "rows": pair_rows}
    results = {
        "research_gate": "diagnostic full breakdown for registered lane compass-gauge/001",
        "plan_sha256": PLAN_SHA,
        "trials": [TRIAL],
        "calibration_trials": N_CAL,
        "orders": ORDERS,
        "holdouts": holdout_results,
        "controls": {
            "scrambled_ok_failed_all": all(v["scrambled_failed"] for v in holdout_results.values()),
            "wrong_sign_lock_failed_all": all(v["wrong_lock_failed"] for v in holdout_results.values()),
        },
    }
    pairs_text = json.dumps(pairs, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    results_text = json.dumps(results, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    OUT_PAIRS.write_text(pairs_text + "\n", encoding="ascii")
    OUT_RESULTS.write_text(results_text + "\n", encoding="ascii")
    print(results_text)


if __name__ == "__main__":
    main()
