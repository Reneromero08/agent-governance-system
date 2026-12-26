"""Independent full translation replay of the six-port example and small controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from random import Random

import numpy as np

from worlds import OPTIONS, PAIR, PILOT, act, draw, require
from independent import group, inverse, replies
from votes import (LOW, HIGH, confidence, coverage, describe, histogram, images, information,
                   metrics, symmetry_count, vote)


def hist_text(hist):
    return {str(k): w for k, w in sorted(hist.items())}


def literal(routes, pair, x):
    n = len(x)
    frames = group(n)
    backs = list(map(inverse, frames))
    cols = [replies(r, frames, backs) for r in routes]
    ys = np.array([act(m, x) for m in frames])
    pairs = list(combinations(range(n), 2))
    values = np.stack([ys[:, i]*ys[:, j] for i, j in pairs], axis=1)
    q = pairs.index(tuple(sorted(pair)))
    reports = []
    single = []
    for arm in ((0,), (1,), (2,), *OPTIONS):
        src = tuple(routes[k] for k in arm)
        lookup = {}
        keys = zip(*(cols[k] for k in arm), strict=True)
        ids = [lookup.setdefault(z, len(lookup)) for z in keys]
        counts = np.bincount(ids)
        sums = np.zeros((len(counts), len(pairs)), dtype=np.int64)
        np.add.at(sums, ids, values)
        weights = Counter()
        summary = Counter()
        for z, pos in lookup.items():
            size = int(counts[pos])
            yes = (size+int(sums[pos, q]))//2
            actual = F(yes, size)
            require(actual == vote(images(src, pair, z), x), "Wrong conditional votes")
            weights[confidence(actual)] += size
            summary[f"{max(yes, size-yes)}:{min(yes, size-yes)}"] += 1
        require(np.all(counts == symmetry_count(src)), "Wrong symmetry count")
        expected = histogram(src, pair)
        require(set(expected) == set(weights) and all(
            expected[c]*len(frames) == weights[c]*(1 << n) for c in weights), "Prior differs")
        B = (sums.T @ sums)/(len(frames)*counts[0])
        df = np.trace(B)**2/np.sum(B*B) if B.any() else 0
        result = dict(arm="".join("ABC"[k] for k in arm), bins=dict(summary),
                      weights=hist_text(weights), Df=int(round(df)),
                      usable=str(coverage(weights, LOW)), certain=str(coverage(weights, HIGH)))
        if len(arm) == 1:
            single.append((information(weights), int(counts[0])))
        else:
            _, scores = describe(src, pair, [single[k] for k in arm])
            direct = metrics(weights, int(round(df)), n)
            require(abs(df-scores["Df"]) < 1e-9 and all(
                abs(v-scores[k]) < 1e-10 for k, v in direct.items()), "Baseline differs")
            result["scores"] = {k: round(v, 12) for k, v in scores.items()}
        reports.append(result)
    return dict(frames=len(frames), routes=routes, pair=pair, reports=reports)


def controls():
    example = literal(PILOT, PAIR, (1,)*6)
    a, b = example["reports"][-2:]
    require(a["bins"] == {"16:0": 1440, "8:8": 1440} and
            b["bins"] == {"12:0": 960, "8:4": 2880}, "Pilot changed")
    require(all(row["weights"] == {"1/2": 46080} for row in example["reports"][:3]),
            "A single probe was informative")
    rng = Random(31521)
    sizes = Counter()
    for n, reps in ((4, 24), (5, 8), (6, 2)):
        for k in range(reps):
            trial = draw(n, rng, "unrestricted", k)
            checked = literal(trial.routes, trial.pair, trial.x)
            sizes[n] += len(checked["reports"])
    return dict(example=example, additional_partitions=dict(sizes))
