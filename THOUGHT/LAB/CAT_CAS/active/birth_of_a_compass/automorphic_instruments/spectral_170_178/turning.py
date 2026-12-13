"""Move one symmetric pair to test which hidden prime can influence the fit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B turning.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from math import log, pi

import numpy as np

from band170 import HERE, load, pins, record, require
from complete170 import Profile, a, components
from observe170 import Locked
from sensitivity import BANDS, EXTRAPOLATED, PATHS, SUMMARY
from guess170 import pair
from strict_match import signature_ok

OUTPUT = HERE/"turning.json"


def sample(job):
    j, prefix, r = job
    spectrum, _ = components(prefix, j)
    out = {}
    for key, u in (("fixed", .08), ("p31", log(2*pi*31/r)), ("p37", log(2*pi*37/r))):
        sites = np.array([-u, -.06, -.04, -.02, 0., .02, .04, .06, u])
        kernel = np.exp(-(a.LINE[:, None]-.5)*sites)
        loss, value = Profile(kernel, a.LINE, spectrum).project(r)
        out[key] = dict(value=value, location=u, defect=loss)
    # All predictions for this job use the same r and ten measured weights.
    model = Locked([*prefix, out["p31"]["value"]], r, [538096, j])
    out["prediction"] = model.roots(8, 4)
    return out


def evaluate(workers):
    inputs = pins("TURNING_POINT.md", "turning.py", "sensitivity.json", "backtest.json",
                  "complete170.py", "observe170.py")
    results = {}
    fits = load(EXTRAPOLATED)
    require(fits["sources"] == pins(*fits["sources"]), "Fit inputs")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, folder in PATHS.items():
            streams = load(HERE/(folder+"streams.json"))["streams"]
            jobs = [(j, s[:10], row["fitted_r"]) for j, (s, row) in
                    enumerate(zip(streams, fits["panels"][key], strict=True))]
            results[key] = list(pool.map(sample, jobs))
            print("Predicted", key, len(jobs), flush=True)

    # Scores and true weights enter only after every intervention.
    original = load(SUMMARY)
    require(original["sources"] == pins(*original["sources"]), "Score inputs")
    panels = {}
    for key, rows in results.items():
        old = original["panels"][key]["records"]
        require(len(old) == len(rows) == BANDS[key] and
                all(abs(x["fixed"]["value"]-z["reported"]) < 1e-9
                    for x, z in zip(rows, old, strict=True)), "Frozen point changed")
        folder = HERE/PATHS[key]
        waves = load(folder/"waves.json")["forms"]
        zeros = {w["index"]: Decimal(w["searches"][-1]["zeros"][3])
                 for w in load(folder/"references.json")["forms"]}
        matching = pair([w["first_three"] for w in waves], [r["prediction"][:3] for r in rows])
        named = {j: waves[i]["index"] for i, j in matching["pairs"]}
        stats = {}
        truth = np.array([z["true"] for z in old])
        for test in ("fixed", "p31", "p37"):
            values = np.array([r[test]["value"] for r in rows])
            err = abs(truth-values)
            stats[test] = dict(mean_abs=float(err.mean()), median_abs=float(np.median(err)),
                               max_abs=float(err.max()), signs=int(sum(values*truth > 0)),
                               within_01=int(sum(err <= .01)), clipped=int(sum(abs(values) == 2)))
        ok, fourth, worst = set(), set(), Decimal(0)
        for j, (r, z) in enumerate(zip(rows, old, strict=True)):
            idx = z["index"]
            if named.get(j) == idx:
                ok.add(idx)
            pred = r["prediction"]
            if signature_ok(pred, 4):
                gap = abs(Decimal(str(pred[3]))-zeros[idx])
                worst = max(worst, gap)
                if gap <= Decimal(".03"):
                    fourth.add(idx)
        report = dict(stats=stats, n=len(rows), correct=len(ok), wrong=len(named)-len(ok),
                      fourth=len(fourth), end_to_end=len(ok & fourth), maximum_fourth=str(worst),
                      missed=sorted(set(zeros)-(ok & fourth)))
        print(key, report, flush=True)
        panels[key] = dict(**report, rows=rows)
    require(inputs == pins(*inputs), "Source drift")
    return dict(sources=inputs, panels=panels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = p.parse_args()
    record(OUTPUT, evaluate(args.workers), args.write)
