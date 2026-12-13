"""Cross-check the anonymous interface, lower orders and intervention scores.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
import ast
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product
from math import comb, lcm

import numpy as np

from stride_source import HOME, PANELS, check, read, seal, source_hashes
from score_stride import joined
from private_stride import TYPES, hidden
from translate_stride import new_records

LOCK = {
    "translation.json": "b233b7d9b7d1ac4128f7a2592b4b5278dd2d88733a691dea6e39f2011c29c617",
    "scores.json": "a8ce106a0e493df8fcc804306a47d57d90f5c6832f58f163126dbf3d6d472899",
}
NAMES = range(11)
DEN = lcm(comb(22, 8), 660, 924, 220, 330)


def interface():
    results = {}
    for script in ("operations.py", "relations.py"):
        tree = ast.parse((HOME/script).read_text())
        modules = {x.module for x in ast.walk(tree) if isinstance(x, ast.ImportFrom)}
        modules.update(v.name for x in ast.walk(tree) if isinstance(x, ast.Import) for v in x.names)
        check(modules <= {"numpy", "functools", "itertools", "math"}, "Learner dependency")
        check(not any(isinstance(x, ast.Name) and x.id in {"open", "eval", "exec", "__import__"}
                      for x in ast.walk(tree)), "Unexpected learner input")
        results[script] = sorted(modules)
    return results


def small_probes():
    # Check the two ordered images of any pair under every stride.
    for i, j in permutations(NAMES, 2):
        assignments = {((i*a+b) % 11, (j*a+b) % 11)
                       for a in range(1, 11) for b in NAMES}
        check(assignments == set(permutations(NAMES, 2)), "Stride pair law")
    # Every possible binary word has the same ordered pair frequencies
    # in both orientations at every displacement.
    raw = (np.arange(2048)[:, None] >> np.arange(11)) & 1
    for lag in NAMES:
        first = 2*raw+np.roll(raw, lag, axis=1)
        second = 2*raw+np.roll(raw, -lag, axis=1)
        check(np.array_equal(np.sort(first, axis=1), np.sort(second, axis=1)),
              "Orientation pair law")
    return dict(ordered_pairs=110, binary_words=len(raw), displacements=11)


def normalized(family, p, s):
    if isinstance(family, str):
        return family
    _, left, right = hidden(p, s)
    inv = np.argsort(right)
    a = inv[np.asarray(family)[:, left]]
    return tuple(sorted(map(tuple, a.tolist())))


@cache
def physical(kind):
    if kind == "Free":
        return "independent"
    if kind == "Shuffle":
        return "all"
    # Generate by walking to successive positions.
    out = set()
    steps = {"Turn": [1], "Flip": [1, 10], "Stride": range(1, 11)}
    for step in steps[kind]:
        for initial in NAMES:
            order = [initial]
            for _ in range(10):
                order.append((order[-1]+step) % 11)
            out.add(tuple(order))
    return tuple(sorted(out))


def masks(k):
    return [sum(1 << i for i in s) for s in combinations(NAMES, k)]


@cache
def table(family, k):
    # Full integer probabilities over all latent masks of the second
    # component. Generate independently from the compact score.
    rows = len(masks(k))
    check(2*DEN**2*rows < 2**63, "Squared loss overflow")
    out = np.zeros((rows, 2048), dtype=np.int64)
    if family == "independent":
        for j in range(9):
            out[:, masks(j)] = DEN*comb(11, 8-j)//comb(22, 8)
    else:
        out[:, masks(8-k)] = DEN//(2*len(masks(8-k)))
        if family == "all":
            out[:, masks(k)] += DEN//(2*rows)
        else:
            for i, subset in enumerate(combinations(NAMES, k)):
                for f in family:
                    y = sum(1 << f[j] for j in subset)
                    out[i, y] += DEN//(2*len(family))
    check(np.all(out.sum(axis=1) == DEN), "Deployment mass")
    return out


@cache
def price(kind, q, k):
    truth = table(physical(kind), k)
    marginal = table("independent", k)
    offered = table(q, k)
    diff = (truth-marginal)**2-(truth-offered)**2
    return F(int(diff.sum()), len(diff)*DEN**2)


def pricing():
    data = read("scores.json")
    values = {}
    checks = 0
    exact = Counter()
    for p, s, kind, _, rec in joined():
        n = rec["n"]
        states = [normalized(family, p, s) for family in rec["states"]]
        exact[n] += int(states[-1] == physical(kind))
        for k in (4, 5):
            for j, q in enumerate([*states, physical(kind)]):
                key = (kind, n, k, j)
                values[key] = values.get(key, F())+price(kind, q, k)/PANELS
                checks += len(masks(k))
    for row in data["scores"]:
        for k, columns in row["gains"].items():
            for j, value in enumerate(columns):
                check(F(value) == values.pop((row["source"], row["n"], int(k), j)),
                      "Prediction score")
    check(not values, "Missing score")
    table.cache_clear()
    return dict(actions=checks, exact=[(k, exact[k]) for k in sorted(exact)])


def operations():
    # Every recovered operation gives the private affine orbit of triples
    # without being supplied a numerical coordinate in the learner.
    exact = 0
    charts = 0
    for p, kind, left, right, row in new_records():
        arms = row["prediction"]["states"]
        exact += normalized(arms[-1], p, row["slot"]) == physical(kind)
        found = row["operation"]["tables"]
        if not found:
            continue
        for lab, m in zip((left, right), found, strict=True):
            classes = {tuple(sorted((i, j, m[i][j]))) for i, j in combinations(NAMES, 2)}
            by_steps = {tuple(sorted((lab[x], lab[(x+d) % 11], lab[(x+2*d) % 11])))
                        for x, d in product(NAMES, range(1, 11))}
            check(classes == by_steps and len(classes) == 55, "Arithmetic triples")
            charts += 1
    return dict(exact=exact, charts=charts)


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Results drift")
    inputs = [*LOCK, "audit_stride.py"]
    result = dict(hashes=source_hashes(HOME, inputs), imports=interface(),
                  lower=small_probes(), pricing=pricing(), fresh=operations())
    seal("audit.json", result, write)
    return result
