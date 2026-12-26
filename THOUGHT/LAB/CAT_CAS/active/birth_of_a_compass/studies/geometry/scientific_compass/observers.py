"""Empirical confidence distributions learned from training measurements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from random import Random

from worlds import OPTIONS, act, draw, measure, require
from votes import HIGH, LOW, confidence, coverage, images, key, vote


def pick(scores):
    a, b = scores
    if isinstance(a, float):
        a, b = round(a, 12), round(b, 12)
    return 0 if a > b else 1 if b > a else 2


def public_keys(routes, pair):
    return tuple(key((routes[i], routes[j]), pair) for i, j in OPTIONS)


def observe(trial, replies):
    """Vote over receiver images before using the secret for verification."""
    votes = []
    for i, j in OPTIONS:
        src = trial.routes[i], trial.routes[j]
        dst = replies[i], replies[j]
        votes.append(vote(images(src, trial.pair, dst), trial.x))
    y = act(trial.secret, trial.x)
    u, v = trial.pair
    truth = y[u] == y[v]
    for p, (i, j) in zip(votes, OPTIONS, strict=True):
        check = vote(images((trial.routes[i], trial.routes[j]), trial.pair), y)
        require(p == check, "Measured and source-frame votes disagree")
        if confidence(p) == HIGH:
            require((p == 1) == truth, "Wrong unanimous answer")
    return tuple(votes), truth


class Table:
    def __init__(self, rows):
        self.cells = defaultdict(Counter)
        for k, c in rows:
            for part in (k, k[:2], ()):
                self.cells[part][c] += 1

    def lookup(self, k):
        for part, level in ((k, "full"), (k[:2], "size"), ((), "global")):
            if part in self.cells:
                return self.cells[part], level
        raise ValueError("Missing training data")

    def plan(self, keys, requirement):
        return pick(coverage(self.lookup(k)[0], requirement) for k in keys)

    def export(self):
        return [{"key": k, "counts": {str(c): w for c, w in sorted(cell.items())}}
                for k, cell in sorted(self.cells.items()) if len(k) == 3]


def train(bench, seed):
    rng = Random(seed)
    rows = []
    for n in (6, 8):
        for k in range(192):
            trial = draw(n, rng, "matching", k)
            keys = public_keys(trial.routes, trial.pair)
            replies = measure(bench, trial, f"train_{seed}_{n}")
            votes, _ = observe(trial, replies)
            rows.extend(zip(keys, map(confidence, votes), strict=True))
    return rows


def fit(bench):
    rows = train(bench, 31501)
    other = train(bench, 31502)
    labels = [c for _, c in rows]
    Random(31505).shuffle(labels)
    shuffled = list(zip((k for k, _ in rows), labels, strict=True))
    return Table(rows), Table(other), Table(shuffled)


def choices(tables, keys, t):
    base, other, shuffled = tables
    return dict(reliability=base.plan(keys, LOW), discovery=base.plan(keys, HIGH),
                adaptive=base.plan(keys, t), independent=other.plan(keys, t),
                wrong=base.plan(keys, HIGH if t <= F(3, 4) else LOW),
                shuffled=shuffled.plan(keys, t), random=2)
