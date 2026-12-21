"""compass_wave45c_kbqa_hierarchy_catalytic_bridge.py
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B compass_wave45c_kbqa_hierarchy_catalytic_bridge.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: C-Wall 0 resource-transfer and C-Wall 3 catalytic dirty-tape parity bridge to KBQA hierarchy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software tape-native diagnostic and exact analytical audit, no quantum hardware claim.
"""
import hashlib, json, math
from fractions import Fraction
from itertools import product
from math import comb, factorial
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = (HERE / "../../../riemann_holtz_2612/observer_minimum").resolve()
OUT = HERE / "compass_wave45c_kbqa_catalytic_bridge.json"
DELTA, TRIALS, SHOTS, NEG_SHOTS = 0.01, 64, 4096, 512
TWO32 = 4294967296.0

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def exact_fraction(value):
    return value if isinstance(value, Fraction) else Fraction(str(value))

def harmonic(m):
    return sum((Fraction(1, a) for a in range(1, m + 1)), Fraction(0))

def kbqa_c(m, normalized=False):
    if m == 0:
        return Fraction(1, 3)
    if normalized:
        h = harmonic(m)
        gs = [Fraction(1, a) / (2 * h) for a in range(1, m + 1)]
    else:
        gs = [Fraction(1, 2 * a) for a in range(1, m + 1)]
    prod_g = Fraction(1, 1)
    for g in gs:
        prod_g *= g
    val = Fraction(factorial(m), 3) * prod_g * (Fraction(m + 1, 1) + sum(gs, Fraction(0)))
    return -val if ((m + 1) // 2) % 2 else val

def kbqa_budget(t, eps):
    tf, ef = exact_fraction(t), exact_fraction(eps)
    x = Fraction(3, 4) * tf
    p = 0
    while True:
        tail = x ** (p + 1) / factorial(p + 1)
        if tail <= ef / 2:
            break
        p += 1
    scale = sum((x ** j / factorial(j) for j in range(p + 1)), Fraction(0))
    step = float(ef) / (math.sqrt(2.0) * float(scale))
    return {"degree": p, "order": p + 2, "step": step, "tail": float(tail), "eps": float(ef)}

def hoeffding_shots(gap, delta=DELTA):
    if gap is None:
        return None
    g = abs(float(gap))
    if g == 0.0:
        return None
    value = 2.0 * math.log(2.0 / delta) / (g * g)
    return int(math.ceil(value)) if math.isfinite(value) else None

WITNESS_PROJ_SQ = {
    0: Fraction(12, 1),
    1: Fraction(24, 1),
    2: Fraction(30, 1),
    3: Fraction(40, 1),
    4: Fraction(140, 3),
    5: Fraction(56, 1),
    6: Fraction(63, 1),
}

def classify_gap(value, c_raw, m):
    if value is None:
        return "missing", None, False, None
    x = float(value)
    cr = float(c_raw)
    if cr == 0.0:
        return "zero_c_raw", None, False, None
    ratio = x / cr
    ratio_sq = ratio * ratio
    exp_sq = WITNESS_PROJ_SQ.get(m)
    if exp_sq is not None:
        exp_val = cr * math.sqrt(float(exp_sq))
        err = abs(x - exp_val)
        if err <= 1e-8 and (x >= 0.0) == (cr >= 0.0):
            return "c_raw*sqrt(%s)" % exp_sq, err, True, ratio_sq
    return "unmatched(ratio=%.12g)" % ratio, abs(x - cr), False, ratio_sq

def audit_hierarchy(hierarchy):
    rows, matched = [], 0
    for idx, w in enumerate(hierarchy.get("witnesses", [])):
        m = int(w.get("m"))
        raw, norm = kbqa_c(m, False), kbqa_c(m, True)
        dg = w.get("derivative_gap")
        rel, err, ok, rsq = classify_gap(dg, raw, m)
        matched += int(ok)
        rows.append({"index": idx, "m": m, "n": w.get("n"), "order": w.get("order"),
                     "derivative_gap": dg, "relation_to_exact_c_m": rel,
                     "empirical_ratio_sq": round(rsq, 9) if rsq is not None else None,
                     "abs_error": err, "matched_witness_projection": ok,
                     "peak_signed_gap": w.get("peak_signed_gap"),
                     "peak_magnitude_gap": w.get("peak_magnitude_gap"),
                     "c_raw_float": float(raw), "c_norm_float": float(norm)})
    return {"matched_witness_projection": matched, "total": len(rows), "rows": rows}

def close_rel(a, b):
    if a is None:
        return False
    try:
        af, bf = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(af - bf) <= max(1e-12, 1e-9 * abs(bf))

def int_match(a, b):
    if a is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-12
    except (TypeError, ValueError):
        return False

def verify_budgets(resolution):
    acts = resolution.get("budgets", [])
    horizons = [float(t) for t in resolution.get("horizons", [])]
    errs = [float(e) for e in resolution.get("errors", [])]
    matched, total, sample = 0, 0, []
    for hi, t in enumerate(horizons):
        row = acts[hi] if hi < len(acts) else []
        for ei, e in enumerate(errs):
            act = row[ei] if isinstance(row, list) and ei < len(row) else {}
            exp = kbqa_budget(t, e)
            ok = (int_match(act.get("degree"), exp["degree"]) and
                  int_match(act.get("order"), exp["order"]) and
                  close_rel(act.get("step"), exp["step"]) and
                  close_rel(act.get("tail"), exp["tail"]))
            matched += int(ok)
            total += 1
            sample.append({"t": t, "eps": e, "degree": exp["degree"], "order": exp["order"],
                           "step": exp["step"], "tail": exp["tail"], "matched": ok})
    return {"actual_count": total, "verified_all": total > 0 and matched == total,
            "matched": matched, "cells": sample}

def build_part1(hierarchy, resolution):
    cm = []
    for m in range(7):
        raw, norm = kbqa_c(m, False), kbqa_c(m, True)
        cm.append({"m": m, "raw_fraction": str(raw), "raw_float": float(raw),
                   "normalized_fraction": str(norm), "normalized_float": float(norm)})
    h_audit = audit_hierarchy(hierarchy)
    b_audit = verify_budgets(resolution)
    res_h, hier_h = [], []
    horizons = resolution.get("horizons", [])
    for entry in resolution.get("normalized", []):
        for idx, h in enumerate(entry.get("by_horizon", [])):
            gap = h.get("peak_pair_gap")
            res_h.append({"m": entry.get("m"),
                          "horizon": horizons[idx] if idx < len(horizons) else idx,
                          "peak_pair_gap": gap, "shots": hoeffding_shots(gap)})
    for idx, w in enumerate(hierarchy.get("witnesses", [])):
        row = {"index": idx, "m": w.get("m"), "n": w.get("n"), "order": w.get("order")}
        for fld in ("derivative_gap", "peak_signed_gap", "peak_magnitude_gap"):
            row[fld] = w.get(fld)
            row["shots_" + fld] = hoeffding_shots(w.get(fld))
        hier_h.append(row)
    suppress = []
    for m in range(1, 11):
        c = kbqa_c(m, True)
        ratio = abs(c) / factorial(m + 1)
        suppress.append({"m": m, "abs_c_normalized": float(abs(c)),
                         "ratio_fraction": str(ratio), "ratio_float": float(ratio)})
    return {"exact_c_m": cm, "hierarchy_verification": h_audit,
            "budget_verification": b_audit,
            "hoeffding": {"delta": DELTA, "resolution_W1": res_h,
                          "hierarchy_unnormalized": hier_h},
            "super_exponential_suppression_W1": suppress,
            "hierarchy_meta": {"times_in_pi_over_four": hierarchy.get("times_in_pi_over_four"),
                               "fixed": hierarchy.get("fixed")}}

def llr_decide(ones, total, p_a, p_b):
    llr = ones * math.log(p_a / p_b) + (total - ones) * math.log((1.0 - p_a) / (1.0 - p_b))
    return 0 if llr >= 0.0 else 1

def llr_threshold_count(total, p_a, p_b):
    num = math.log((1.0 - p_b) / (1.0 - p_a))
    den = math.log((p_a * (1.0 - p_b)) / (p_b * (1.0 - p_a)))
    return total * num / den

def tape_phase_shot(tape, orig_b, pin, word, k, slot):
    """Borrow one persistent dirty-tape byte, fold k site bits via XOR (0 <-> pi),
    extract parity strictly FROM the disturbed dirty byte, uncompute in reverse,
    and verify full 32-byte SHA-256 restoration."""
    saved_lsb = tape[slot] & 1
    for i in range(k):
        tape[slot] ^= (word >> i) & 1
    extracted_phase = (tape[slot] & 1) ^ saved_lsb
    for i in range(k - 1, -1, -1):
        tape[slot] ^= (word >> i) & 1
    restored = (bytes(tape) == orig_b) and (hashlib.sha256(tape).digest() == pin)
    return extracted_phase, restored

def unrestored_dirty_shot(neg_tape, orig_b, pin, word, k, slot):
    """Negative control: fold k site bits into persistent dirty tape WITHOUT
    uncomputation or saved_lsb cancellation, accumulating uncalibrated drift."""
    for i in range(k):
        neg_tape[slot] ^= (word >> i) & 1
    raw_out = neg_tape[slot] & 1
    corrupt = (bytes(neg_tape) != orig_b)
    pin_bad = (hashlib.sha256(neg_tape).digest() != pin)
    return raw_out, corrupt, pin_bad

class ObliviousMarginalObserver:
    def __init__(self, k):
        self.k = k
        self.masks = list(range(1, (1 << k) - 1))
        self.counters = [0] * len(self.masks)
        self.clean_bytes = 4 * len(self.masks)
        self._ones = [[x for x in range(1 << k) if ((x & m).bit_count() & 1)]
                      for m in self.masks]
    def load_histogram(self, hist):
        self.counters = [sum(hist[x] for x in xs) for xs in self._ones]
        return self.counters

def exact_subset_separation(k, p_a, p_b):
    pa, pb = Fraction(str(p_a)), Fraction(str(p_b))
    low_prob, full = Fraction(1, 1 << (k - 1)), 1 << k
    max_proper, full_gap = Fraction(0), Fraction(0)
    for mask in range(1, full):
        diff = Fraction(0)
        for low in range(1 << (k - 1)):
            for y in (0, 1):
                word = low | ((y ^ (low.bit_count() & 1)) << (k - 1))
                if (word & mask).bit_count() & 1:
                    diff += low_prob * ((pa if y else 1 - pa) - (pb if y else 1 - pb))
        if mask == full - 1:
            full_gap = abs(diff)
        elif abs(diff) > max_proper:
            max_proper = abs(diff)
    return float(max_proper), float(full_gap)

def run_parity_bridge():
    results = []
    for k in (4, 6, 8):
        c_raw, c_norm = kbqa_c(k, False), kbqa_c(k, True)
        if k == 8:
            p_a, p_b = 0.5797, 0.5035
        else:
            bias = abs(float(c_raw))
            p_a, p_b = 0.5 + bias, 0.5 - bias
        obs = ObliviousMarginalObserver(k)
        weights = [1 if (hashlib.sha256(("W:%d:%d" % (k, m)).encode()).digest()[0] & 1) else -1
                   for m in obs.masks]
        pos_pair = obs_pair = neg_pair = 0
        pos_lab = obs_lab = neg_lab = 0
        restored = tape_total = phase_match = 0
        neg_total = neg_corrupt = neg_pin_bad = 0
        sum_ones, sum_neg, max_low_bias = [0, 0], [0, 0], 0.0
        thr_a, thr_b = int(p_a * TWO32), int(p_b * TWO32)
        for trial in range(TRIALS):
            hist = [[0] * (1 << k) for _ in range(2)]
            ones, neg_ones = [0, 0], [0, 0]
            orig_b = hashlib.sha256(("PERSIST:%d:%d" % (k, trial)).encode("ascii")).digest()
            pin = hashlib.sha256(orig_b).digest()
            cat_tapes = [bytearray(orig_b), bytearray(orig_b)]
            neg_tapes = [bytearray(orig_b), bytearray(orig_b)]
            for shot in range(SHOTS):
                digest = hashlib.sha256(("S:%d:%d:%d" % (k, trial, shot)).encode()).digest()
                low = int.from_bytes(digest[0:4], "big") & ((1 << (k - 1)) - 1)
                slot = (trial * 5 + shot * 7) % 32
                for witness, thr in ((0, thr_a), (1, thr_b)):
                    u = int.from_bytes(digest[4 + 4 * witness:8 + 4 * witness], "big")
                    y = 1 if u < thr else 0
                    word = low | ((y ^ (low.bit_count() & 1)) << (k - 1))
                    hist[witness][word] += 1
                    out, ok = tape_phase_shot(cat_tapes[witness], orig_b, pin, word, k, slot)
                    ones[witness] += out
                    phase_match += int(out == (word.bit_count() & 1))
                    tape_total += 1
                    restored += int(ok)
                    if shot < NEG_SHOTS:
                        nout, corrupt, pin_bad = unrestored_dirty_shot(
                            neg_tapes[witness], orig_b, pin, word, k, slot
                        )
                        neg_ones[witness] += nout
                        neg_total += 1
                        neg_corrupt += int(corrupt)
                        neg_pin_bad += int(pin_bad)
            for w in (0, 1):
                sum_ones[w] += ones[w]
                sum_neg[w] += neg_ones[w]
            dec_a, dec_b = llr_decide(ones[0], SHOTS, p_a, p_b), llr_decide(ones[1], SHOTS, p_a, p_b)
            pos_lab += int(dec_a == 0) + int(dec_b == 1)
            pos_pair += int(dec_a == 0 and dec_b == 1)
            ca, cb = obs.load_histogram(hist[0]), obs.load_histogram(hist[1])
            for c in ca + cb:
                max_low_bias = max(max_low_bias, abs(2.0 * c - SHOTS) / float(SHOTS))
            sa = sum(w * (2.0 * c - SHOTS) for w, c in zip(weights, ca)) / float(SHOTS)
            sb = sum(w * (2.0 * c - SHOTS) for w, c in zip(weights, cb)) / float(SHOTS)
            oa, ob = (0 if sa >= 0.0 else 1), (0 if sb >= 0.0 else 1)
            obs_lab += int(oa == 0) + int(ob == 1)
            obs_pair += int(oa == 0 and ob == 1)
            nd_a = llr_decide(neg_ones[0], NEG_SHOTS, p_a, p_b)
            nd_b = llr_decide(neg_ones[1], NEG_SHOTS, p_a, p_b)
            neg_lab += int(nd_a == 0) + int(nd_b == 1)
            neg_pair += int(nd_a == 0 and nd_b == 1)
        mean_a = sum_ones[0] / float(TRIALS * SHOTS)
        mean_b = sum_ones[1] / float(TRIALS * SHOTS)
        neg_a = sum_neg[0] / float(TRIALS * NEG_SHOTS)
        neg_b = sum_neg[1] / float(TRIALS * NEG_SHOTS)
        proper_sep, full_sep = exact_subset_separation(k, p_a, p_b)
        cal = {"k": k, "c_k_raw_float": float(c_raw), "c_k_norm_float": float(c_norm),
               "witness_a_parity_prob": p_a, "witness_b_parity_prob": p_b,
               "parity_bias_gap": p_a - p_b}
        if k == 8:
            cal["kbqa_16_mode_witness"] = {"values": [0.5797, 0.5035],
                                           "exact_parity_cosine_gap_pm": 2.0 * math.sqrt(4.0 / 63.0)}
        results.append({
            "calibration": cal,
            "oblivious_marginal_observer": {
                "subsets_counted": comb(k, 1) if False else sum(comb(k, r) for r in range(1, k)),
                "theoretical_lower_order_separation": proper_sep,
                "theoretical_full_parity_separation": full_sep,
                "empirical_max_abs_lower_order_parity_bias": max_low_bias,
                "clean_ram_bytes": 4 * (2 ** k - 2),
                "clean_ram_bytes_from_binomial_sum": 4 * sum(comb(k, r) for r in range(1, k)),
                "label_accuracy": obs_lab / float(2 * TRIALS),
                "paired_both_correct": obs_pair, "paired_total": TRIALS},
            "catalytic_phase_folder": {
                "borrowed_dirty_tape_bytes": 32, "active_dirty_byte": 1,
                "clean_accumulator_bytes": 4, "clean_ram_constant_in_k": True,
                "bayes_threshold_ones": llr_threshold_count(SHOTS, p_a, p_b),
                "observed_mean_A": mean_a, "observed_mean_B": mean_b,
                "observed_gap": mean_a - mean_b,
                "phase_closure_matches": phase_match, "phase_closure_total": tape_total,
                "tape_restored_shots": restored, "tape_total_shots": tape_total,
                "tape_restored_rate": restored / float(tape_total),
                "paired_both_correct": pos_pair, "paired_total": TRIALS,
                "label_accuracy": pos_lab / float(2 * TRIALS)},
            "negative_noisy_unrestored": {
                "shots_per_trial": NEG_SHOTS, "tape_corrupted": neg_corrupt,
                "tape_total_shots": neg_total, "tape_corrupted_rate": neg_corrupt / float(neg_total),
                "sha_pin_mismatch": neg_pin_bad, "sha_pin_mismatch_rate": neg_pin_bad / float(neg_total),
                "observed_mean_A": neg_a, "observed_mean_B": neg_b,
                "observed_gap": neg_a - neg_b,
                "paired_both_correct": neg_pair, "paired_total": TRIALS,
                "label_accuracy": neg_lab / float(2 * TRIALS)}})
    return {"trials_per_k": TRIALS, "shots_per_trial": SHOTS,
            "negative_shots_per_trial": NEG_SHOTS, "results": results}

def main():
    hierarchy = load_json(LEDGER / "hierarchy.json")
    resolution = load_json(LEDGER / "resolution.json")
    part1 = build_part1(hierarchy, resolution)
    part2 = run_parity_bridge()
    checks = {
        "all_catalytic_paired_64_of_64": all(r["catalytic_phase_folder"]["paired_both_correct"] == TRIALS
                                             for r in part2["results"]),
        "all_tape_restored_100pct": all(r["catalytic_phase_folder"]["tape_restored_rate"] == 1.0
                                        for r in part2["results"]),
        "all_phase_closure_matched": all(r["catalytic_phase_folder"]["phase_closure_matches"] ==
                                         r["catalytic_phase_folder"]["phase_closure_total"]
                                         for r in part2["results"]),
        "negative_tape_corruption_demonstrated": all(r["negative_noisy_unrestored"]["tape_corrupted_rate"] > 0.90
                                                     for r in part2["results"])}
    report = {"schema": "compass_wave45c_kbqa_catalytic_bridge_v1",
              "part1_resource_transfer": part1, "part2_catalytic_phase_folding": part2,
              "checks": checks}
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="ascii")
    ha, bv = part1["hierarchy_verification"], part1["budget_verification"]
    print("KBQA hierarchy witness-projection matches: %d/%d" % (ha["matched_witness_projection"], ha["total"]))
    print("KBQA budgets matched: %d/%d verified_all=%s" %
          (bv.get("matched", 0), bv.get("actual_count", 0), bv.get("verified_all", False)))
    print("W=1 Taylor suppression m=10 ratio=%.3e" %
          part1["super_exponential_suppression_W1"][-1]["ratio_float"])
    for r in part2["results"]:
        c, o, n = r["catalytic_phase_folder"], r["oblivious_marginal_observer"], r["negative_noisy_unrestored"]
        print("k=%d oblivious_acc=%.3f RAM=%dB catalytic=%d/%d restored=%.4f neg_corrupt=%.3f neg_acc=%.3f" %
              (r["calibration"]["k"], o["label_accuracy"], o["clean_ram_bytes"],
               c["paired_both_correct"], c["paired_total"], c["tape_restored_rate"],
               n["tape_corrupted_rate"], n["label_accuracy"]))
    print("wrote %s" % OUT.name)

if __name__ == "__main__":
    main()
