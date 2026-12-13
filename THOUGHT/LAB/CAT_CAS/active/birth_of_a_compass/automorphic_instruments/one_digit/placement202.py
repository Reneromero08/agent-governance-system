"""Hold the number of reflection pairs fixed or select a single added height using the design.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B placement202.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from math import fsum
from unittest.mock import patch

import numpy as np

from band202 import check, finish, options, path, pins, require
from choose188 import blind_map
from design import STEPS, kernel
import forecast200
import monitor202
from predict53 import SIX, SOURCE, extended, fit, prepare
from score198 import align

SRC = ("placement202.py", "PLACEMENT202.md", "forecasts53.json", *SOURCE)


def dense(u, r):
    return kernel(np.r_[u, u[:17]+.005], r)


def candidates(u, r):
    new = np.log(2*np.pi*47/r)+np.array(STEPS)/100
    return kernel(np.r_[u, u[:17]+.005, new], r)


def plan(job):
    point, y, m, n = monitor202.system(*job)
    require(len(y) == 63, "Missing candidates")
    design = np.column_stack((m, n[:, 11]))
    shared = np.column_stack((n[:, :11], n[:, 12:20]))
    floor = np.diag(n[:, 20:])
    scales, estimators = [], []
    for i in range(29, 63):
        ids = np.r_[0:29, i]
        noise = np.column_stack((shared[ids], np.diag(floor[ids])))
        a, _ = monitor202.inverse(design[ids], noise)
        scales.append(float(np.linalg.norm(a[-1]@noise)))
        estimators.append((ids, a[-1]))
    # Decide before any new fit. The same expansion point was used for all candidates.
    selected = int(np.argmin(scales))
    raw = [float(row@y[ids]) for ids, row in estimators]
    return dict(scales=scales, selected=selected, raw=raw)


def forecast(args):
    src = pins(*SRC)
    with patch.object(forecast200, "path", path):
        packets = forecast200.observations()
    bank = check("predictions.json")["details"]
    jobs = blind_map(prepare, list(zip(packets, bank, strict=True)), args)
    with patch.object(monitor202, "TARGETS", SIX):
        baseline = blind_map(fit, jobs, args)
        with patch.object(monitor202, "kernel", extended):
            more = blind_map(fit, jobs, args)
        with patch.object(monitor202, "kernel", dense):
            close = blind_map(fit, jobs, args)
        with patch.object(monitor202, "kernel", candidates):
            single = blind_map(plan, jobs, args)
    out = []
    for b, e, d, s, frozen in zip(baseline, more, close, single, check("forecasts53.json")["rows"],
                                  strict=True):
        require(b == frozen["same"] and e == frozen["extra"], "Original forecasts changed")
        values = dict(original=b["raw"][-1], shifted=e["raw"][-1], dense=d["raw"][-1],
                      fixed_dense=s["raw"][16], fixed_shifted=s["raw"][33], best=s["raw"][s["selected"]])
        out.append(dict(values=values, chosen=s["selected"], single=s, dense=d))
    finish("sites53.json", src, args.write, rows=out,
           pairs=dict(original=29, shifted=46, dense=46, fixed_dense=30, fixed_shifted=30,
                      best_fit=30, best_planning_including_original=63))


def score(write):
    src = pins(*SRC, "sites53.json", "score53.json", "catalogue.json", "reference53.json")
    cases = check("sites53.json")["rows"]
    forms = align(check("catalogue.json")["forms"], check("eleven.json")["packets"], 11)
    truth = {v["index"]: v for v in check("reference53.json")["rows"]}
    require(not check("score53.json")["faults"] and len(cases) == len(forms) == len(truth), "References")
    selected = Counter(v["chosen"] for v in cases)
    out = {}
    for side in ("first", "second"):
        def describe(k):
            vals = [(f["index"], q["values"][k]-truth[f["index"]][side]["value"])
                    for q, f in zip(cases, forms, strict=True)]
            return dict(maximum=max(abs(e) for _, e in vals), mse=fsum(e*e for _, e in vals)/len(vals),
                        misses=[i for i, e in vals if abs(e) > .001])

        stats = {k: describe(k) for k in cases[0]["values"]}
        tests = dict(dense=2*len(stats["dense"]["misses"]) > len(cases),
                     chosen=2*len(stats["best"]["misses"]) <= len(cases),
                     factor=stats["best"]["mse"]*10 <= stats["dense"]["mse"],
                     placement=min(selected) >= 17, fixed=not stats["fixed_shifted"]["misses"])
        print(side, tests, dict(selected), {k: len(v["misses"]) for k, v in stats.items()})
        out[side] = dict(stats=stats, tests=tests)
    finish("site_score53.json", src, write, selected={str(k): v for k, v in selected.items()}, grids=out,
           scope="Known panel. Fixed one-pair results use a subset of the shared 63-pair evaluation.")


if __name__ == "__main__":
    args = options(__doc__, ("predict", "score"))
    if args.stage == "predict":
        forecast(args)
    else:
        score(args.write)
