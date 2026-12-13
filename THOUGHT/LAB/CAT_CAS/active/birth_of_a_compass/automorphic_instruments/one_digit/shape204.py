"""Choose two sites by the geometry of the two remaining columns after fitting six others.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast204.py plan --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations

import numpy as np

from band204 import TARGETS, require
from design import Q as TAIL, kernel
import monitor202 as model

EIGHT = (*TARGETS, "59", "61")
OFFSETS = tuple(range(-4, 19))
CHOICES = tuple(combinations(OFFSETS, 2))
FIXED = (6, 8)
METHODS = ("worst", "area", "independent", "raw", "fixed")


def append(u, r, shifts=OFFSETS):
    require(len(u) == 29, "Original pairs changed")
    extra = np.log(2*np.pi*53/r)+np.array(shifts)/100
    return kernel(np.r_[u, np.log(2*np.pi*47/r)+.06, extra], r)


def two(u, r):
    return append(u, r, FIXED)


def system(job):
    center, y, m, n = model.system(*job)
    require(TAIL[3:6] == (53, 59, 61) and n.shape == (len(y), len(y)+20), "Prime order")
    design = np.column_stack((m, n[:, 11:14]))
    shared = np.column_stack((n[:, :11], n[:, 14:20]))
    return np.r_[center, 0., 0., 0.], y, design, shared, np.diag(n[:, 20:])


def subset(design, shared, floor, pair):
    ids = np.r_[0:30, [30+OFFSETS.index(j) for j in pair]] if len(design) == 53 else np.arange(32)
    require(len(design) == 53 or (len(design) == 32 and pair == FIXED), "Pair mismatch")
    return ids, design[ids], np.column_stack((shared[ids], np.diag(floor[ids])))


def gram(m, noise):
    u, s, _ = np.linalg.svd(noise, full_matrices=False)
    w = (u.T@m)/s[:, None]
    q, r = np.linalg.qr(w[:, :6])
    require(np.min(abs(np.diag(r))) > 0, "Earlier directions dependent")
    residual = w[:, 6:]-q@(q.T@w[:, 6:])
    g = residual.T@residual
    size = np.linalg.norm(m[:, 6:], axis=0).prod()
    return [float(g[0, 0]), float(g[0, 1]), float(g[1, 1]), float(size)]


def criteria(row):
    a, c, b, raw = map(Q, row)
    det = a*b-c*c
    if min(a, b, det) <= 0:
        return None
    return (max(a, b)/det, -det, -a*b, -raw)


def select(rows):
    scores = [(pair, criteria(row)) for pair, row in zip(CHOICES, rows, strict=True)]
    valid = [(pair, score) for pair, score in scores if score is not None]
    require(bool(valid), "No positive Gram determinant")
    selected = {key: min(valid, key=lambda t: t[1][i])[0] for i, key in enumerate(METHODS[:-1])}
    return dict(**selected, fixed=FIXED), len(rows)-len(valid)


def plan(job):
    _, _, m, n, floor = system(job)
    table = [gram(*subset(m, n, floor, pair)[1:]) for pair in CHOICES]
    selected, excluded = select(table)
    return dict(table=table, selected=selected, excluded=excluded)


def solve(data, pair):
    center, y, m, n, floor = data
    ids, design, noise = subset(m, n, floor, pair)
    op, diag = model.inverse(design, noise)
    raw = center+op@y[ids]
    scale = np.linalg.norm(op@noise, axis=1)
    require(np.isfinite(raw).all() and np.isfinite(scale).all(), "Nonfinite result")
    return dict(pair=pair, raw=raw.tolist(), scale=scale.tolist(), **diag)


def forecast(item):
    job, plan = item
    best, excluded = select(plan["table"])
    require(all(tuple(plan["selected"][k]) == best[k] for k in METHODS)
            and excluded == plan["excluded"], "Different design")
    data = system(job)
    answers = {}
    for pair in sorted(set(best.values())):
        require(gram(*subset(*data[2:], pair)[1:]) == plan["table"][CHOICES.index(pair)], "Gram drift")
        answers[pair] = solve(data, pair)
    return {k: answers[pair] for k, pair in best.items()}


def replay(job):
    return solve(system(job), FIXED)
