"""Join frozen decisions to answers and report each predeclared criterion.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from decimal import Decimal as D

import numpy as np

from base41 import BANDS, KNOWN, NEW, P, check, finish, folder, load, options, pins, require
from nodes41 import ARMS, WAVE_INPUTS, decide, waves
from strict_match import signature_ok

RECORDS = ("fits", "matches", "forecasts", "prefixes")
ANSWERS = tuple(folder(b)+name+".json" for b in BANDS
                for name in ("reference_inputs" if b in KNOWN else "candidates", "references"))


def source(key, name):
    filename = folder(key)+name+".json"
    return (check(filename) if key == NEW else load(filename))["forms"]


def truth(key, short):
    if key not in KNOWN:
        table = source(key, "candidates")
        by_prefix = {tuple(format(row["first"][p-1], ".6f") for p in P):
                     (row["index"], row["second_r"], row["second"]) for row in table}
    else:
        table = source(key, "reference_inputs")
        by_prefix = {tuple(row["coefficients"][p-1] for p in P):
                     (row["index"], row["r"], row["coefficients"]) for row in table}
    require(len(set(map(tuple, short))) == len(short) == len(table) == len(by_prefix)
            and len(short) == KNOWN.get(key, len(short)), "Nonunique labels")
    out = []
    for stream in short:
        idx, r, a = by_prefix[tuple(stream)]
        out.append(dict(index=idx, r=float(r), x41=float(a[40]), x43=float(a[42])))
    return out


def controls(key, wave, labels):
    refs = source(key, "references")
    require(len(refs) == len(labels) == len(wave) == len(set(labels))
            and set(labels) == {w["index"] for w in wave} == {m["index"] for m in refs}, "Coverage")
    zeros, gaps, deviations, failed = {}, [], [], []
    for row in refs:
        i = row["index"]
        coarse, fine = row["searches"]
        a, b = [list(map(D, mesh["zeros"])) for mesh in (coarse, fine)]
        require(all(signature_ok(z, 4) for z in (a, b)), "Reference order")
        zeros[i] = fine["zeros"]
        gap = max(abs(x-y) for x, y in zip(a, b, strict=True))
        gaps.append(gap)
        if gap > D(".000001"):
            failed.append([i, "mesh"])
    for row in wave:
        i, triple = row["index"], row["first_three"]
        require(row["receipt"]["before"] == row["receipt"]["after"], "Wave tape")
        if not signature_ok(triple, 3):
            failed.append([i, "incomplete"])
            continue
        error = max(abs(D(str(x))-D(y)) for x, y in zip(triple, zeros[i][:3], strict=True))
        deviations.append(error)
        if error >= D(".001"):
            failed.append([i, "wave"])
    return zeros, dict(mesh_max=str(max(gaps)), wave_max=str(max(deviations)), failures=failed)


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
                fourth=len(fourth), both=len(joint), with_41=len(triple),
                fourth_max=str(max(errors, default=None)), failures=failures)


def decimal(v):
    return D(str(v))


def stats(errors):
    values = [float(x) for x in errors]
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                maximum=max(values)) if values else dict(mean=None, median=None, maximum=None)


def weights(arm, fits, targets):
    estimates = [s["estimates"][arm] for s in fits]
    report, missed = {}, set()
    for j, key in enumerate(("x41", "x43")):
        failures, gaps, ratios, outside, degenerate = [], [], [], [], []
        clipped, signs = 0, 0
        for f, t in zip(estimates, targets, strict=True):
            index, value = t["index"], decimal(t[key])
            if f["raw"] is None:
                failures.append(index)
                degenerate.append(index)
                continue
            raw = decimal(f["raw"][j])
            point = max(D(-2), min(D(2), raw))
            gaps.append(abs(point-value))
            clipped += point != raw
            signs += point*value > 0
            if gaps[-1] > D(".01"):
                failures.append(index)
            if "radii" in f:
                ratios.append(abs(raw-value)/decimal(f["radii"][j]))
                if ratios[-1] > 1:
                    outside.append(index)
        missed.update(failures)
        results = dict(**stats(gaps), within_01=len(fits)-len(failures), missed=failures,
                       signs=signs, clipped=clipped, degenerate=degenerate)
        if ratios:
            results.update(covered=len(ratios)-len(outside), outside=outside,
                           normalized=stats(ratios))
        report[key] = results
    report["both"] = len(fits)-len(missed)
    return report


def budgets(fits, targets):
    ratios, bad, flags, dr = [], [], [], []
    for row, t in zip(fits, targets, strict=True):
        if max(row["training"], row["held"]) > 1e-6:
            flags.append(t["index"])
        dr.append(abs(decimal(row["r"])-decimal(t["r"])))
        for j, site in enumerate(row["sites"]):
            a, b, h, y = map(decimal, site[1:5])
            error = abs(y-a*decimal(t["x41"])-b*decimal(t["x43"]))
            ratios.append(error/h)
            if error > h:
                bad.append([t["index"], j, float(error/h)])
    return dict(fit_flags=flags, r=stats(dr), r_outside=sum(v > D(".000005") for v in dr),
                site_count=len(ratios), exceeded=bad, normalized=stats(ratios))


def assess(key, data):
    fits, matches, forecasts, inputs = [data[name]["panels"][key] for name in RECORDS]
    targets, wave = truth(key, inputs), waves(key)
    refs, health = controls(key, wave, [t["index"] for t in targets])
    for t in targets:
        t["fourth"] = refs[t["index"]][3]
    n = len(targets)
    require(n == len(fits) == len(forecasts) and all(len(r["sites"]) == 17 and
            r["receipt"]["before"] == r["receipt"]["after"] for r in fits), "Coverage")
    require(all(z[a][:3] == f["triples"][a] for a in ARMS for
                f, z in zip(fits, forecasts, strict=True)), "Forecast drift")
    comparison = {arm: weights(arm, fits, targets) for arm in fits[0]["estimates"]}
    nodes = {arm: grade(wave, matches[arm], [z[arm] for z in forecasts],
                        targets, comparison[arm]["x41"]["missed"]) for arm in ARMS}
    primary = comparison["primary"]["x41"]
    passed = dict(accuracy=(20*primary["within_01"] >= 19*n and not primary["degenerate"] and
                            all(not comparison[k]["x41"]["degenerate"] and
                                primary["mean"] < comparison[k]["x41"]["mean"]
                                for k in ("inward", "fixed", "maxdet"))),
                  joint=10*comparison["joint"]["both"] >= 9*n,
                  coverage=20*primary.get("covered", 0) >= 19*n,
                  nodes=nodes["primary"]["both"] == n)
    return dict(n=n, weights=comparison, nodes=nodes, checks=health, budgets=budgets(fits, targets),
                criteria=passed, passed=not health["failures"] and all(passed.values()))


def score(write):
    frozen = pins("score.py", "nodes41.py", "fit41.py", "design.py", "../hardening/strict_match.py",
                  *WAVE_INPUTS, *ANSWERS, *(name+".json" for name in RECORDS))
    data = {name: check(name+".json") for name in RECORDS}
    panels = {k: assess(k, data) for k in BANDS}
    for k, panel in panels.items():
        print(k, panel["n"], panel["criteria"], "control failures", len(panel["checks"]["failures"]),
              "budget violations", len(panel["budgets"]["exceeded"]))
    for name, row in panels[NEW]["weights"].items():
        print(name, row["x41"]["within_01"], row["x43"]["within_01"], row["both"],
              row["x41"]["mean"], row["x43"]["mean"])
    finish("results.json", frozen, write, panels=panels, prospective=panels[NEW]["passed"])


if __name__ == "__main__":
    score(options(__doc__).write)
