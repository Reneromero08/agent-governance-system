"""Rebuild polynomial degrees, product lower bounds and validation scores by enumeration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_repair.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 diagnosing and repairing a failed coordinate from fresh comparisons
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter
from fractions import Fraction
import json
from math import comb

from repair import HERE, RECORDS, PRIOR_RECORDS, RESULT, digest, encode, require


EXTRA = HERE / "audit.json"
CUBE = range(64)
HOLD = [i for i in CUBE if i.bit_count() >= 3]
LOW = [i for i in CUBE if i.bit_count() <= 1]
CORNERS = [i for i in CUBE if i.bit_count() == 2]
COHORT = ("original", "clean", "affine", "double")


def degree(values):
    # Coefficients via explicit subset sums, including all higher orders.
    active = [z for z in CUBE if sum(values[y] for y in CUBE if y & z == y) % 2]
    return max((i.bit_count() for i in active), default=0)


def derivative_count(values):
    # Distinct second-difference rows of the complete correction on H.
    return len({bytes(values[0] ^ values[x] ^ values[y] ^ values[x ^ y] for y in CUBE)
                for x in CUBE})


def residual(table, old, chart):
    return [((table ^ old) >> x) & 1 for x in chart]


def formula(log, z):
    def linear(mask):
        return sum((mask >> j & 1)*(z >> j & 1) for j in range(6)) % 2
    return (log["constant"] + linear(log["linear"]) +
            sum(linear(u)*linear(v) for u, v in log["products"])) % 2


def probability(odd, trials):
    # Post-run sensitivity under independent flips. A pilot tie keeps
    # the affine estimate. Condition on correct anchor decisions.
    p = (1 + Fraction(23, 25)**8 * Fraction(7, 8))/2

    def cdf(n, k):
        a, b = p.numerator, p.denominator-p.numerator
        return float(Fraction(sum(comb(n, i)*a**i*b**(n-i) for i in range(k+1)),
                              p.denominator**n))

    false, missed = cdf(64, 31), cdf(64, 32)
    return dict(repeat=float(p), wrong_on_zero=false, wrong_on_one=missed, odd=odd,
                even=trials-odd, expected_errors=odd*missed+(trials-odd)*false,
                all_pilots_right=(1-false)**(trials-odd)*(1-missed)**odd,
                correct_point_below_cut=cdf(128, 71), anchor_below_cut=cdf(512, 317))


def audit_proposals(arm, records, chart, old, target, stats):
    # All policies see exactly the same reserved successor packets.
    neutral = records["stop"]["hits"]
    require(len(neutral) == 42 and all(0 <= h <= 128 for h in neutral), "Bad holdout")
    for policy, log in records.items():
        samples = sum(len(arr)*(64 if k == "pilot" else 512) for k, arr in log["votes"].items())
        require(log["paid"] == samples, "Unpriced observation")
        if "table" not in log:
            require(not log["passed"] and "hits" not in log, "Checked an absent proposal")
            continue
        table = int(log["table"], 16)
        rule = [formula(log, z) for z in CUBE]
        require(table ^ old == sum(rule[z] << chart[z] for z in CUBE), "Formula disagrees")
        hits = [128-h if rule[z] else h for z, h in zip(HOLD, neutral, strict=True)]
        require(hits == log["hits"] and (min(hits) >= 72 and sum(hits) >= 3584) == log["passed"],
                "Verification mismatch")
        stats["point_checks"] += len(hits)
        if target is not None:
            wrong = [z for z in CUBE if rule[z] != target[z]]
            require(log["errors"] == len(wrong) and log["holdout_errors"] ==
                    len(set(wrong) & set(HOLD)), "Recorded errors disagree")
        if arm in COHORT:
            require(("transfer" in log) == log["passed"], "Decision leaked past gate")
        else:
            require("transfer" not in log, "Negative control in transfer")
        if policy == "selective" and arm in COHORT:
            stats["verified"] += int(log["passed"] and rule == target)
            stats["minimum"] += int(4**len(log["products"]) == derivative_count(rule))
            stats["held_entries"] += len(HOLD)
            stats["correct_entries"] += sum(target[z] == rule[z] for z in HOLD)


def spectrum():
    """Post-run census of all 2^22 differences, restricted to the reserved points."""
    def half(terms):
        patterns = [0]
        for term in terms:
            values = sum(1 << j for j, z in enumerate(HOLD) if z & term == term)
            patterns += [p ^ values for p in patterns]
        return patterns

    terms = LOW + CORNERS
    left, right = half(terms[:11]), half(terms[11:])
    weights = Counter((a ^ b).bit_count() for a in left for b in right)
    require(sum(weights.values()) == 2**22 and weights[0] == 1, "Undetectable difference")
    minimum = min(w for w in weights if w)
    witness = [z for z in HOLD if z & 3 == 0]
    require(len(witness) == minimum, "Sharpness witness failed")
    return dict(minimum=minimum, multiplicity=weights[minimum],
                example=witness, histogram=dict(weights))


def analyze(write=False):
    data = json.loads(RESULT.read_bytes())
    require(data["records_sha256"] == digest(RECORDS), "Stale journal")
    rows = list(map(json.loads, RECORDS.read_bytes().splitlines()))
    priors = list(map(json.loads, PRIOR_RECORDS.read_bytes().splitlines()))
    stats, forecasts, joint, profiles = Counter(), Counter(), Counter(), []
    for index, (row, prior) in enumerate(zip(rows, priors, strict=True)):
        old, chart = int(row["old"], 16), row["chart"]
        require(row["index"] == prior["index"] == index and
                old == int(prior["devices"]["stress"]["table"], 16), "Prior mismatch")
        require(len(chart) == len(set(chart)) == 64 and
                sum(1 << x for x in chart) == int(prior["hidden"], 16), "Bad chart")
        require(all(chart[x] ^ chart[y] ^ chart[0] == chart[x ^ y] for x in CUBE for y in CUBE),
                "Not an affine chart")
        require([prior["k"] ^ 5, 1+(prior["delay"]+136) % 384] == row["task"], "Task drift")
        arms = row["arms"]
        profile = {}
        for arm, panel in arms.items():
            logs = panel["policies"]
            selected = logs["selective"]
            values = None
            if panel["truth"] is not None:
                truth = int(panel["truth"], 16)
                require(not (truth ^ old) & int(prior["full"]["support"], 16), "Familiar leak")
                values = residual(truth, old, chart)
                d = degree(values)
                if arm in COHORT:
                    n = derivative_count(values)
                    profile[arm] = [d, n]
                    odd = [z for z in CORNERS if sum(values[u] for u in CUBE if u & z == u) % 2]
                    stats["odd"] += len(odd)
                    stats["faces"] += len(CORNERS)
                    stats["diagnosed"] += int(selected["odd"] == odd)
                    if "transfer" in selected:
                        joint[arm] += int(selected["transfer"]["choice"] == row["task"])
                    if "forecast" in selected:
                        f = selected["forecast"]
                        require(f["pairs"] == 128, "Incomplete forecast")
                        forecasts["devices"] += 1
                        forecasts.update(f)
                else:
                    require(d > 2, "Deceptive target inside hypothesis family")
                    profile[arm] = [d]
            audit_proposals(arm, logs, chart, old, values, stats)
        a, b = arms["original"], arms["deceptive"]
        delta = residual(int(a["truth"], 16), int(b["truth"], 16), chart)
        require(sum(delta) == 8 and not any(delta[z] for z in LOW+CORNERS), "Twin drift")
        for name, log in a["policies"].items():
            twin = b["policies"][name]
            require(log["votes"] == twin["votes"] and log.get("table") == twin.get("table"),
                    "Distinguished matched twins during construction")
        stats["twins"] += 1
        profiles.append(profile)
    require(forecasts == data["prediction"]["stable"]["all"] and
            all(data["results"][k]["selective"]["right"] == joint[k] for k in COHORT),
            "Forecast or decision counts disagree")
    stats["joint"] = sum(joint.values())
    out = dict(sha256=digest(HERE / "audit_repair.py"), journal=digest(RECORDS),
               totals=stats, profiles=profiles, spectrum=spectrum(),
               pilot=probability(stats["odd"], stats["faces"]))
    if write:
        EXTRA.write_bytes(encode(out))
    require(encode(out) == EXTRA.read_bytes(), "Independent audit differs")
    print("Reconstruction", dict(stats), out["pilot"], flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    analyze(parser.parse_args().write)
