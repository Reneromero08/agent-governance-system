"""Measure local sensitivity to the estimated weight on four spectral bands.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import numpy as np

from band170 import HERE, PRIMES, load, pins, record, require
from complete170 import COMPLETED, a, c, components, infer
from observe170 import Locked
from guess170 import pair
from strict_match import signature_ok

BANDS = {"140_150": 112, "150_160": 122, "160_170": 126, "170_178": 109}
PATHS = {k: "../spectral_"+k+"/" if k != "170_178" else "" for k in BANDS}
EXTRAPOLATED = HERE/"backtest.json"
SUMMARY = HERE/"sensitivity.json"


def sensitivity(job):
    j, prefix, existing = job
    row = existing if existing else infer((j, prefix))
    r, x = row["fitted_r"], row["value"]
    spectrum, _ = components(prefix, j)

    def profiles(t):
        factors = np.exp(a.gamma_log(a.LINE, t)-a.gamma_log(2.5, t).real)
        base, slope = ((spectrum*factors)@c.SMALL).real
        return base+x*slope, slope

    def even(v):
        return v+v[::-1]

    profile, slope = profiles(r)
    grad = even(slope)
    shift = even(profiles(r+1e-5)[0]-profiles(r-1e-5)[0])/(2e-5)
    if shift@shift:
        grad -= (shift@grad)/(shift@shift)*shift
    gain = float(np.linalg.norm(grad)/np.linalg.norm(profile))
    return dict(gain=gain, **row)


def fit(workers):
    names = ["sensitivity.py", "SENSITIVITY.md", "completion.json",
             *(d+"streams.json" for d in PATHS.values())]
    frozen = pins(*names)
    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, folder in PATHS.items():
            packet = load(HERE/(folder+"streams.json"))
            require(packet["primes"] == list(PRIMES) and len(packet["streams"]) == BANDS[key],
                    "Historical inputs")
            cached = load(COMPLETED)["rows"] if not folder else [None]*BANDS[key]
            jobs = [(j, s[:10], cached[j]) for j, s in enumerate(packet["streams"])]
            rows[key] = list(pool.map(sensitivity, jobs))
            print("Fitted", key, len(rows[key]), flush=True)
    require(frozen == pins(*names), "Drift")
    return dict(sources=frozen, panels=rows)


def panel(key, rows):
    base = HERE/PATHS[key]
    streams = load(base/"streams.json")["streams"]
    waves = load(base/"waves.json")["forms"]
    answer = load(base/"reference_inputs.json")["forms"]
    ref = load(base/"references.json")["forms"]
    labels = {tuple(r["coefficients"][p-1] for p in PRIMES): r for r in answer}
    roots = {r["index"]: r["searches"][-1]["zeros"] for r in ref}
    truth = [labels[tuple(s)] for s in streams]
    require(len(truth) == len(labels) == len(roots) == BANDS[key] == len(rows), "Coverage")
    triples = [w["first_three"] for w in waves]
    assignment = pair(triples, [r["eight"] for r in rows])
    matches = {j: waves[i]["index"] for i, j in assignment["pairs"]}
    records = []
    for j, (s, form, row) in enumerate(zip(streams, truth, rows, strict=True)):
        idx = form["index"]
        x, y = row["value"], float(s[10])
        prediction = Locked([*s[:10], x], row["fitted_r"], [538089, j]).roots(8, 4)
        require(prediction[:3] == row["eight"], "Triple drift")
        delta = abs(Decimal(str(prediction[3]))-Decimal(roots[idx][3])) if signature_ok(
            prediction, 4) else None
        passed = delta is not None and delta <= Decimal(".03")
        records.append(dict(index=idx, r=float(form["r"]), radius_error=abs(
            row["fitted_r"]-float(form["r"])), reported=x, true=y, error=abs(x-y),
            gain=row["gain"], correct=matches.get(j) == idx, matched=j in matches,
            fourth_ok=passed, fourth_error=float(delta) if delta is not None else None,
            checked=not row["ask"]))

    def array(field):
        return np.array([r[field] for r in records])
    err, gain, radius = map(array, ("error", "gain", "radius_error"))
    correct, passed, checked = map(array, ("correct", "fourth_ok", "checked"))
    ok = correct & passed
    return dict(count=len(rows), matched=int(sum(array("matched"))), correct=int(sum(correct)),
                fourth=int(sum(passed)), end_to_end=int(sum(ok)), checked=int(sum(checked)),
                median_gain=float(np.median(gain)), median_abs=float(np.median(err)),
                mean_abs=float(err.mean()), max_abs=float(err.max()),
                median_radius_error=float(np.median(radius)), max_radius_error=float(max(radius)),
                clipped=int(sum(abs(array("reported")) == 2)),
                signs=int(sum(array("reported")*array("true") > 0)), within_01=int(sum(err <= .01)),
                checked_and_passed_but_large=int(sum(checked & ok & (err > .1))),
                records=records)


def score():
    require((HERE/"decisions.json").is_file(), "Seal all decisions first")
    out = load(EXTRAPOLATED)
    require(out["sources"] == pins(*out["sources"]), "Estimates changed")
    data = pins("backtest.json", "decisions.json", *(d+name for d in PATHS.values() for name in
                ("waves.json", "reference_inputs.json", "references.json")))
    panels = {k: panel(k, out["panels"][k]) for k in BANDS}
    for k, p in panels.items():
        print(k, {f: v for f, v in p.items() if f != "records"}, flush=True)
    return dict(sources=data, panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "score"))
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.mode == "fit":
        record(EXTRAPOLATED, fit(args.workers), args.write)
    else:
        record(SUMMARY, score(), args.write)
