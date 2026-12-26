"""Fit exact centered site costs without giving counterfactual labels to the reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from fractions import Fraction as F
from math import lcm

from branching import HOME, digest, encode, require, rounded, seal
from matched import UNIT, origins

TARGETS = ("blind", "error")
FIXED = ("challenge", "split", "random", "one_before")
DIMS = 5
M = 1000000


def cost(c, goal, j):
    if goal == "blind":
        return F(c["aliases"][j][c["d"]-1].bit_count(), c["n"] or 1)
    return F(sum(loss+extra for loss, extra, _, _ in c["scores"][j]), UNIT)


def center(values):
    total = sum(values)
    return [16*v-total for v in values]


def systems(cells, goal, d):
    # X and y below are 16 times the centered integer data. Restore
    # feature and response scales after solving the normal equations.
    a = [[int(i == j)*(16*256)**2 for j in range(DIMS)]+[0] for i in range(DIMS)]
    for c in cells:
        if d and c["d"] != d:
            continue
        ys = [cost(c, goal, j)*M for j in range(16)]
        y = center([rounded(f.numerator, f.denominator) for f in ys])
        xs = [center(col) for col in zip(*c["x"], strict=True)]
        for row, x in zip(a, xs, strict=True):
            for j, z in enumerate([*xs, y]):
                row[j] += sum(v*w for v, w in zip(x, z, strict=True))
    return a


def solve(system):
    a = [list(map(F, row)) for row in system]
    for i in range(DIMS):
        p = a[i][i]
        require(p > 0, "Ridge matrix is not positive definite")
        a[i] = [x/p for x in a[i]]
        for k in range(DIMS):
            if k != i:
                a[k] = [x-a[k][i]*y for x, y in zip(a[k], a[i], strict=True)]
    raw = [row[-1]/M for row in a]  # predictive cost per 1/256 feature unit
    den = lcm(*(x.denominator for x in raw))
    return dict(numerators=[int(v*den) for v in raw], denominator=den)


def given(view, label):
    if label == "random":
        return view["q"]
    if label == "one_before":
        label = "challenge" if view["d"] == 1 else "split"
    require(label in ("challenge", "split"), "Unknown fixed policy")
    return view[label]


def visible(c):
    return {k: c[k] for k in ("q", "d", "x", "challenge", "split")}


def fit(cells, write=False):
    out = dict(**origins(), evidence=digest(HOME / "train_paths.json"), targets={})
    for g in TARGETS:
        systems_by_d = {str(k): systems(cells, g, k) for k in range(4)}
        weights = {k: solve(a) for k, a in systems_by_d.items()}
        fixed = {p: sum(cost(c, g, given(visible(c), p)) for c in cells)/len(cells) for p in FIXED}
        best = min(FIXED, key=fixed.get)
        out["targets"][g] = dict(weights=weights, systems=systems_by_d, best=best,
                                 fixed={p: float(v) for p, v in fixed.items()})
        print("Best", g, best, out["targets"][g]["fixed"], flush=True)
    seal(HOME / "fit.json", encode(out), write)
    print("Frozen fit", digest(HOME / "fit.json"), flush=True)
    return out


def predict(view, model, goal, mode="learned"):
    d = view["d"]
    index = dict(learned=d, pooled=0, rotated=d%3+1)[mode]
    rule = model["targets"][goal]["weights"][str(index)]
    scores = [sum(a*b for a, b in zip(rule["numerators"], x, strict=True)) for x in view["x"]]
    picked = min(range(16), key=lambda j: (scores[j], (j-view["q"]) % 16))
    return picked, [F(z, 16*rule["denominator"]) for z in center(scores)]
