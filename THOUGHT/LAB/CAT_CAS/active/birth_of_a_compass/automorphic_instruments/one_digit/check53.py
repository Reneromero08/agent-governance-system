"""Check the withheld coefficient on two new collocation grids at the saved spectral parameters.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check53.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from math import fsum, sqrt
from statistics import median

import numpy as np

from band202 import check, finish, options, pins, require
from choose188 import loan
from collocation import Geometry
from band170 import BoundedContour
from predict53 import SIX, SOURCE
from score198 import align

GRIDS = (((.575, .625), 80, 180, .37, 1.532, 224), ((.59, .66), 78, 196, .61, 1.537, 248))
SIDES = ("first", "second")
SOURCES = ("check53.py", *SOURCE, "catalogue.json", "forecasts53.json")


def build(heights, terms, count, shift, theta, density):
    g = Geometry.sample(heights, terms, count, shift)
    t = np.arange(7*density+1)/density
    w = np.ones_like(t)/density
    w[[0, -1]] *= .5
    return g, BoundedContour(theta, t, np.cosh(t), np.sinh(t), w)


def solve(form, side, grid):
    g, contour = grid
    r = form["r" if side == "first" else "second_r"]
    a = g.raw_sine*contour.scaled_k(g.raw_y, r)-g.reduced_sine*contour.scaled_k(g.reduced_y, r)
    scale = np.linalg.norm(a[:, 1:], axis=0)
    b, _, rank, sv = np.linalg.lstsq(a[:, 1:]/scale, -a[:, 0], rcond=1e-13)
    c = np.r_[1., b/scale]
    require(np.isfinite(c).all(), "Nonfinite reference")
    residual = np.linalg.norm(a@c)/np.linalg.norm(a[:, 0])
    gap = np.max(np.abs(c[:47]-form[side]))
    return dict(r=r, terms=len(c), rank=int(rank), condition=float(sv[0]/sv[-1]),
                residual=float(residual), through47=float(gap), value=float(c[52]))


def reference(args):
    src = pins(*SOURCES)
    forms = check("catalogue.json")["forms"]
    grids = list(map(lambda rule: build(*rule), GRIDS))

    def pair(f):
        return dict(index=f["index"], **{s: solve(f, s, g) for s, g in zip(SIDES, grids, strict=True)})

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for q in pool.map(pair, forms if args.write else forms[::-1]):
            rows.append(q)
            if len(rows)%5 == 0:
                print("Coefficient 53", len(rows), flush=True)
    finish("reference53.json", src, args.write, grids=GRIDS, rows=rows if args.write else rows[::-1])


def grade(p, f, result, pred):
    _, receipt = loan([q/1e6 for q in p])
    require(pred["receipt"] == receipt and f["index"] == result["index"], "Wrong packet")
    gap = abs(result["first"]["value"]-result["second"]["value"])
    faults = ["grid"] if gap > 1e-6 else []
    values = {}
    for side in SIDES:
        ref = result[side]
        if ref["rank"] != ref["terms"]-1 or ref["through47"] > 1e-5 or ref["residual"] > 1e-6:
            faults.append(side)
        v, w = ref["value"], f[side][46]
        base = pred["previous"]["full"][3]-w
        s = pred["previous"]["response"]
        values[side] = dict(same=pred["same"]["raw"][-1]-v, extra=pred["extra"]["raw"][-1]-v,
                            contrast=pred["contrast"]-v, assisted=base/s-v,
                            previous47=base, extra47=pred["extra"]["raw"][3]-w, corrected47=base-s*v)
    return dict(index=f["index"], gap=gap, faults=faults, **values)


def summarize(rows, side):
    def metrics(key):
        values = [v[side][key] for v in rows]
        tol = .1 if key in ("contrast", "assisted") else .001
        return dict(maximum=max(map(abs, values)), median=median(map(abs, values)),
                    mse=fsum(x*x for x in values)/len(values), limit=tol,
                    misses=[v["index"] for v in rows if abs(v[side][key]) > tol])

    stats = {k: metrics(k) for k in rows[0][side]}
    factor = {k: stats[k]["mse"]/stats["previous47"]["mse"] for k in ("extra47", "corrected47")}
    factor["extra"] = stats["extra"]["mse"]/stats["same"]["mse"]
    tests = {k: not stats[k]["misses"] for k in ("extra", "contrast", "assisted")}
    tests.update(better53=factor["extra"] <= .1, better47=factor["extra47"] <= .1,
                 residual=factor["corrected47"] <= .05)
    print(side, tests, factor, {k: sqrt(v["mse"]) for k, v in stats.items()})
    return dict(metrics=stats, relative=factor, tests=tests)


def score(write):
    src = pins(*SOURCES, "reference53.json")
    truth = {q["index"]: q for q in check("reference53.json")["rows"]}
    predictions = check("forecasts53.json")
    packets = check("eleven.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets, 11)
    require(tuple(predictions["targets"]) == SIX and len(truth) == len(forms), "Coverage")
    rows = [grade(p, f, truth[f["index"]], d)
            for p, f, d in zip(packets, forms, predictions["rows"], strict=True)]
    summary = {s: summarize(rows, s) for s in SIDES}
    faults = [t["index"] for t in rows if t["faults"]]
    print("Reference faults", faults, "largest gap", max(t["gap"] for t in rows))
    finish("score53.json", src, write, rows=rows, summary=summary, faults=faults,
           passed=not faults and all(all(t["tests"].values()) for t in summary.values()),
           scope="Known states. The contrast uses only estimates. Assisted and corrected47 use answers.")


if __name__ == "__main__":
    args = options(__doc__, ("reference", "score"))
    if args.stage == "reference":
        reference(args)
    else:
        score(args.write)
