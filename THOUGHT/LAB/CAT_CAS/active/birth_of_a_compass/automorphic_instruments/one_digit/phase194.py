"""Predict which pairs will split under grid shifts, then measure the actual residuals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B phase194.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from math import floor, sqrt

import numpy as np
from numpy.polynomial.chebyshev import chebval
from scipy.linalg import null_space

from band194 import LOW, check, finish, options, pins, require
from catalogue194 import LINKS, OFFSET, Physical, SETTINGS, STEP
from discover import HALF

ORIGIN = ("phase194.py", "PHASE194.md", *LINKS, "catalogue.json")
S = 32
GAPS = [4, 11, 13, 17, 26]


def gram(grid, a, b):
    """Fit using only the two root matrices and midpoint nuisance directions."""
    def mat(x):
        return chebval((x-OFFSET-179)/HALF, grid.poly)
    mid = mat((a+b)/2)
    scale = np.linalg.norm(mid, axis=0)
    mid = mid/scale
    left, right = mat(a)/scale, mat(b)/scale

    def state(m):
        x, _, rank, _ = np.linalg.lstsq(m[:, 1:], -m[:, 0], rcond=1e-13)
        require(rank == len(x), "Singular endpoint")
        return np.r_[1., x]

    u, v = state(left), state(right)
    nuisance = mid[:, 1:]@null_space((u[1:]-v[1:])[None, :])
    q, r = np.linalg.qr(nuisance, mode="reduced")
    require(np.min(abs(r.diagonal())) > 1e-11 and q.shape[1] == mid.shape[1]-2, "Nuisance rank")
    slopes = ((right-left)/(b-a))@np.column_stack((u, v))
    w = slopes-q@(q.T@slopes)
    m = w.T@w
    determinant = float(np.linalg.det(m))
    require(m[0, 0] > 0 and determinant > 0, "Independent responses")
    return dict(A=float(m[0, 0]), B=float(m[1, 1]), C=float(m[0, 1]),
                residuals=[float(np.linalg.norm(left@u)), float(np.linalg.norm(right@v))])


def projected(g, x, y):
    aa = x*x*g["A"]
    bb = y*y*g["B"]
    ab = x*y*g["C"]
    return sqrt((aa*bb-ab*ab)/(aa+bb-2*ab))


def layout(a, b, density, shift):
    # One unit in this integer coordinate is 1/32 of a mesh step.
    x, y = (a-LOW)*density, (b-LOW)*density
    left = floor(x-shift/S)-3
    right = floor(y-shift/S)+4
    return x, y, [S*i+shift for i in range(left, right+1)]


def split(xs, ys, a, b):
    require(len(xs) == len(ys) and all(np.isfinite(ys)), "Defect samples")
    pos = [xs[j] for j in range(1, len(xs)-1) if ys[j] < min(ys[j-1], ys[j+1])]

    def covers(limit):
        return any(j-i >= 2*S and abs(i/S-a) <= limit and abs(j/S-b) <= limit
                   for i in pos for j in pos)
    return dict(positions=pos, strict=covers(.5), loose=covers(1.))


def forecast(a, b, density, g):
    out = []
    delta = (b-a)*density
    for j in range(S):
        x, y, ns = layout(a, b, density, j)
        offsets = [(k/S-x, k/S-y) for k in ns]
        distances = [min(abs(s), abs(t)) for s, t in offsets]
        model = [projected(g, s, t) for s, t in offsets]
        base = split(ns, distances, x, y)
        require(base["strict"] == (floor(y-j/S+.5)-floor(x-j/S+.5) >= 2), "Ideal phase law")
        out.append(dict(shift=j, nearest=base, projected=split(ns, model, x, y)))
    rate = min(1., max(0., delta-1))
    total = sum(row["nearest"]["strict"] for row in out)
    require(abs(total-S*rate) < 1.0000001, "Unexpected spacing count")
    return dict(density=density, gap_steps=delta, probability=rate, sweep=out)


def model(grid, j, forms):
    side = "r" if j == 0 else "second_r"
    subset = [i for i in range(1, len(forms)) if forms[i]["r"]-forms[i-1]["r"] < 2*STEP]
    require(subset == GAPS, "Wrong pair set")
    out = []
    for i in subset:
        a, b = forms[i-1][side], forms[i][side]
        g = gram(grid, a, b)
        out.append(dict(first=i, a=a, b=b, gram=g, predictions=[
            forecast(a, b, density, g) for density in (400, 800)]))
    return out


def observe(grid, rows):
    @lru_cache(None)
    def value(tick):
        return grid.fit(LOW-OFFSET+tick/(800*S))[0]
    answers = []
    for row in rows:
        for trial in row["predictions"]:
            d = trial["density"]
            for pred in trial["sweep"]:
                x, y, ns = layout(row["a"], row["b"], d, pred["shift"])
                vals = [value(k*(800//d)) for k in ns]
                answers.append(dict(first=row["first"], density=d, **pred,
                                    actual=split(ns, vals, x, y)))
    return dict(calls=value.cache_info().misses, decisions=answers)


def tallies(seq, mode):
    def count(k):
        return sum(row[k][mode] for row in seq)
    def loss(k):
        return sum(row[k][mode] != row["actual"][mode] for row in seq)
    return dict(n=len(seq), actual=count("actual"), ideal=count("nearest"), model=count("projected"),
                ideal_errors=loss("nearest"), model_errors=loss("projected"))


def report(observations):
    rows = [dict(grid=k, **r) for k, g in enumerate(observations) for r in g["decisions"]]
    require(len(rows) == len({(r["grid"], r["first"], r["density"], r["shift"])
                              for r in rows}) == 640, "Partial sweep")
    summary = {}
    for mode in ("strict", "loose"):
        details = [dict(grid=k, first=i, density=d,
                        **tallies([v for v in rows if (v["grid"], v["first"], v["density"]) == (k, i, d)], mode))
                   for k in (0, 1) for i in GAPS for d in (400, 800)]
        summary[mode] = dict(all=tallies(rows, mode),
                             new=tallies([v for v in rows if v["shift"]], mode), details=details)
    stats = summary["strict"]["all"]
    original = [r for r in rows if r["density"] == 400 and r["grid"] == 0]
    missed = {r["first"] for r in original if r["shift"] == 0 and not r["actual"]["strict"]}
    gained = {r["first"] for r in original if r["shift"] and r["actual"]["strict"]} & missed
    checks = dict(better=stats["model_errors"] < stats["ideal_errors"],
                  accuracy=20*stats["model_errors"] <= stats["n"],
                  half_misses=any(not r["actual"]["strict"] for r in rows if r["density"] == 800),
                  recover=bool(gained))
    print(stats, summary["strict"]["new"], checks)
    return dict(summary=summary, original_missed=sorted(missed), recovered=sorted(gained),
                tests=checks, passed=all(checks.values()))


def run(args):
    predict = args.stage == "predict"
    source = pins(*ORIGIN) if predict else pins(*ORIGIN, "phase_models.json")
    forms = check("catalogue.json")["forms"]
    predictions = None if predict else check("phase_models.json")["grids"]
    out = [None, None]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j in ((0, 1) if args.write else (1, 0)):
            grid = Physical(*SETTINGS[j], pool)
            out[j] = model(grid, j, forms) if predict else observe(grid, predictions[j])
            print("Completed", j, args.stage, flush=True)
    if predict:
        finish("phase_models.json", source, args.write, grids=out)
    else:
        finish("phase_results.json", source, args.write, grids=out, **report(out))


if __name__ == "__main__":
    run(options(__doc__, ("predict", "evaluate")))
