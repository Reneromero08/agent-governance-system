"""Post-score controls for the radius error and the response of reflection sites.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B diagnose186.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import exp, pi
from statistics import median

import numpy as np

from guardbase import P, check, finish, options, pins, require
from profiles import SOURCE, infer, measure
from diagnosis import response47
from score_guard import old


def prediction(prefix, r):
    return infer(prefix[0], r, measure(prefix, r))["raw"][2]


def diagnostic(row, fit, form, target):
    # The first two controls deliberately use the answer. They give no blind score.
    short = np.asarray(row, float)
    full = np.asarray([form["first"][p-1] for p in P])
    reference = float(target["r"])
    true = float(target["values"][2])
    narrow, wide = fit["narrow"], fit["wide"]
    fixed = prediction(short, reference)
    both = prediction(full, reference)
    r = wide["r"]
    step = 1e-6
    slope = (prediction(short, r+step)-prediction(short, r-step))/(2*step)
    gradient = slope*(narrow["r"]-r)
    delta = narrow["raw"][2]-wide["raw"][2]
    # Same 17 log heights and contour as the actual reader. Convert the
    # column to exp(pi*r/2) scaling. Project out the two nuisance columns.
    sites = measure(short, r)
    known = sites[:, 1:3]
    unit = response47(sites, r, short[0])
    residual = unit-known@np.linalg.lstsq(known, unit, rcond=None)[0]
    factor = exp((pi/2-1.535)*r)
    require(np.all(np.isfinite([fixed, both, slope, delta, gradient, factor])), "Finite")
    return dict(index=target["index"], narrow=narrow["raw"][2]-true, wide=wide["raw"][2]-true,
                fixed_radius=fixed-true, fixed_and_unrounded=both-true,
                derivative=slope, estimated_change=gradient, observed_change=delta,
                linear_error=abs(gradient-delta), best_column=float(factor*max(abs(unit))),
                residual_norm=float(factor*np.linalg.norm(residual)))


def run(write):
    names = ("prefixes", "fits", "candidates", "labels", "results")
    src = pins("diagnose186.py", "score_guard.py", "../hidden_47/score.py", *SOURCE,
               *("t186_"+name+".json" for name in names))
    inputs, fits, catalogue, labels, results = [check("t186_"+s+".json") for s in names]
    packets, forms = inputs["packets"], catalogue["forms"]
    targets = old.align(forms, labels["forms"], packets)
    by_index = {form["index"]: form for form in forms}
    rows = [diagnostic(packet, fit, by_index[t["index"]], t)
            for packet, fit, t in zip(packets, fits["rows"], targets, strict=True)]
    require(len(rows) == results["n"], "Coverage")
    metrics = {}
    for k in ("narrow", "wide", "fixed_radius", "fixed_and_unrounded", "derivative",
              "linear_error", "best_column", "residual_norm"):
        vals = [abs(t[k]) for t in rows]
        metrics[k] = dict(minimum=min(vals), maximum=max(vals), median=median(vals))
        if k in ("narrow", "wide", "fixed_radius", "fixed_and_unrounded"):
            metrics[k].update(at_003=sum(x <= .003 for x in vals), at_01=sum(x <= .01 for x in vals))
        print(k, metrics[k])
    for k in ("narrow", "wide"):
        require(metrics[k]["at_01"] == results["weights"][k]["errors"]["x47"]["within"],
                "Original grades")
    finish("diagnosis186.json", src, write, rows=rows, summary=metrics,
           status="Exploratory oracle controls after scoring. No change to the frozen test.")


if __name__ == "__main__":
    run(options(__doc__).write)
