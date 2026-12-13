"""Score hidden weights, matches and fourths separately, keeping every observation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
from decimal import Decimal as D

import numpy as np

from base37 import BANDS, KNOWN, NEW, check, finish, options, pins, require
from direct37 import OFFSETS
from fit37 import ARMS, SITES
from nodes37 import WAVE_INPUTS, decide, waves
from strict_match import signature_ok

RECORDS = ("fits", "matches", "forecasts", "answers", "direct", "endpoints",
           "endpoint_matches", "endpoint_fourths")


def stats(errors):
    values = np.abs(errors)
    return dict(mean=float(values.mean()), median=float(np.median(values)), maximum=float(max(values)))


def weight_report(ids, x, truth):
    misses = [i for i, a, b in zip(ids, x, truth, strict=True)
              if abs(D(str(a))-D(str(b))) > D(".01")]
    return dict(**stats(x-truth), within_01=len(x)-len(misses), missed=misses,
                signs=int(sum(x*truth > 0)), clipped=int(sum(np.abs(x) == 2)))


def grade(wave, assigned, predicted, targets, inaccurate):
    require(assigned == decide([w["first_three"] for w in wave], [z[:3] for z in predicted]),
            "Match replay changed")
    labels = {j: wave[i]["index"] for i, j in assigned["pairs"]}
    correct, fourth, joint, triple = set(), set(), set(), set()
    errors, failures = [], []
    for j, (z, case) in enumerate(zip(predicted, targets, strict=True)):
        idx = case["index"]
        if labels.get(j) == idx:
            correct.add(idx)
        gap = abs(D(str(z[3]))-D(case["fourth"])) if signature_ok(z, 4) else None
        if gap is not None:
            errors.append(gap)
            if gap <= D(".03"):
                fourth.add(idx)
        if idx in correct and idx in fourth:
            joint.add(idx)
            if idx not in inaccurate:
                triple.add(idx)
        else:
            failures.append(dict(index=idx, assigned=labels.get(j), error=str(gap) if gap is not None else None))
    return dict(correct=len(correct), wrong=len(labels)-len(correct), abstain=len(targets)-len(labels),
                fourth=len(fourth), both=len(joint), all_three=len(triple),
                fourth_max=str(max(errors, default=None)), failures=failures)


def diagnostic(estimates, direct, targets):
    report = {}
    for arm in OFFSETS:
        error = estimates[arm]-np.array([t["x37"] for t in targets])
        effects = [np.array([q[arm][f"from{p}"]*t[f"x{p}"]
                            for q, t in zip(direct, targets, strict=True)]) for p in (41, 43)]
        bias, tail = effects
        report[arm] = dict(contribution_41=stats(bias), residual_41=stats(error-bias),
                           residual_both=stats(error-bias-tail),
                           correlation_41=float(np.corrcoef(error, bias)[0, 1]))
    return report


def assess(key, data):
    fits, matching, forecasts, answers, direct, changed, revised, updated = [
        data[name]["panels"][key] for name in RECORDS]
    targets, wave = answers["rows"], waves(key)
    ids = [t["index"] for t in targets]
    n = len(ids)
    require(len(set(ids)) == n == len(fits) == len(forecasts) == len(direct) == len(wave), "Coverage")
    require(all(set(row["triples"]) == set(ARMS) and row["receipt"]["before"] ==
                row["receipt"]["after"] for row in fits), "Corrupt readings")
    flags = {str(j) for j, f in enumerate(fits) if max(f["training"], f["held"]) > 1e-6}
    require(flags == changed.keys() == updated.keys(), "Wrong endpoint trigger")
    truth = np.array([t["x37"] for t in targets])
    estimates = {arm: np.array([row["locations"][arm]["value"] for row in fits]) for arm in SITES}
    correction = [changed.get(str(j), f) for j, f in enumerate(fits)]
    estimates["endpoint"] = np.array([f["locations"]["p37"]["value"] for f in correction])
    estimates["zero"] = np.zeros(n)
    comparison = {arm: weight_report(ids, x, truth) for arm, x in estimates.items()}
    primary = comparison["p37"]
    statuses = {arm: grade(wave, matching[arm], [z[arm] for z in forecasts],
                           targets, comparison[arm]["missed"]) for arm in ARMS}
    statuses["measured"] = grade(wave, answers["measured"], [t["measured"] for t in targets],
                                  targets, [])
    after = [updated.get(str(j), z["p37"]) for j, z in enumerate(forecasts)]
    statuses["endpoint"] = grade(wave, revised, after, targets, comparison["endpoint"]["missed"])
    notes = []
    for j in sorted(map(int, flags)):
        notes.append(dict(stream=j, index=ids[j], actual_r=targets[j]["r"], r=fits[j]["r"],
                          refined_r=correction[j]["r"], true=truth[j], original=estimates["p37"][j],
                          refined=estimates["endpoint"][j], held=correction[j]["held"]))
    health = answers["checks"]
    coefficient_pass = (20*primary["within_01"] >= 19*n and all(
        primary["mean"] < comparison[k]["mean"] for k in ("p31", "fixed", "p41")))
    return dict(n=n, weights=comparison, nodes=statuses, endpoint_changes=notes,
                diagnostics=diagnostic(estimates, direct, targets), checks=health,
                coefficient_pass=coefficient_pass, every_node=statuses["p37"]["both"] == n,
                passed=not health["failures"] and coefficient_pass and statuses["p37"]["both"] == n)


def score(write):
    frozen = pins("score.py", "nodes37.py", "direct37.py", "fit37.py",
                  "../hardening/strict_match.py", *WAVE_INPUTS, *(name+".json" for name in RECORDS))
    data = {name: check(name+".json") for name in RECORDS}
    panels = {k: assess(k, data) for k in BANDS}
    for key, panel in panels.items():
        print(key, panel["n"], "controls", panel["checks"], "primary pass", panel["passed"])
        for name, row in panel["weights"].items():
            print(name, row["within_01"], row["signs"], row["clipped"],
                  row["mean"], row["median"], row["maximum"])
        for name, row in panel["nodes"].items():
            print(name, {k: v for k, v in row.items() if k != "failures"})
        if panel["endpoint_changes"]:
            print(panel["endpoint_changes"])
    finish("results.json", frozen, write, panels=panels, published_pass=all(
        panels[k]["passed"] for k in KNOWN), numerical_pass=panels[NEW]["passed"])


if __name__ == "__main__":
    args = options(__doc__)
    score(args.write)
