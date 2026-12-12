"""Public rules for selecting a route or pair without seeing its outcome.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: decision rules with a common measurement budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: explicit finite class distributions
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import sys

import numpy as np

from compass_world import AXES, CONJ, GROUP, HERE, IDS, N, PAIRS, PAIR_VALUES, predict

sys.path.insert(0, str(HERE.parents[2]))
from _lib.formula import r_full, r_simple

OPTIONS = {h: tuple(combinations(AXES, h)) for h in (1, 2)}


def features(routes):
    """Public group properties only, independent of the measured target."""
    symmetries = IDS[np.all(CONJ[list(routes)] == np.array(routes)[:, None], axis=0)]
    out = []
    for i, j in PAIRS:
        images = set()
        for s in symmetries:
            u, v = GROUP[s][i], GROUP[s][j]
            images.add((*sorted((abs(u), abs(v))), u*v > 0))
        out.append((len(routes), len(symmetries),
                    len({x[:2] for x in images}), len(images)))
    return out


class Table:
    """Learn empirical probabilities from public certificates on training panels."""
    def __init__(self):
        self.counts = defaultdict(lambda: [0, 0])

    def fit(self, rows):
        for key, reward in rows:
            for group in ((key, key[:2]) if len(key) > 2 else (key,)):
                cell = self.counts[group]
                cell[0] += int(reward)
                cell[1] += 1

    def score(self, key):
        yes, total = self.counts.get(key, (0, 0))
        return (yes + 1) / (total + 2)

    def export(self):
        return [[*k, *v] for k, v in sorted(self.counts.items())]

    @classmethod
    def restore(cls, rows):
        model = cls()
        for *key, yes, total in rows:
            model.counts[tuple(key)] = [yes, total]
        return model


def certificates(values):
    if len(values) == 0:
        raise ValueError("Inconsistent observations")
    return np.where((values == values[0]).all(axis=0), values[0], 0)


def consistent(routes, readings):
    return np.all(CONJ[list(routes)] == np.array(readings)[:, None], axis=0)


def training_rows(routes, state, readings, horizon):
    rows = []
    for choice in OPTIONS[horizon]:
        selected = tuple(routes[i] for i in choice)
        mask = consistent(selected, tuple(readings[i] for i in choice))
        answers = certificates(PAIR_VALUES[state, mask])
        rows.extend(zip(features(selected), np.abs(answers), strict=True))
    return rows


def entropy(p):
    # log2(1) at a zero-probability entry contributes 0.
    return -p * np.log2(np.where(p > 0, p, 1.0))


def conditional_entropy(means):
    return entropy((1 + means)/2) + entropy((1 - means)/2)


def grouped_sums(codes, values):
    _, bins, sizes = np.unique(codes, return_inverse=True, return_counts=True)
    totals = np.zeros((len(sizes), values.shape[1]), dtype=np.int64)
    np.add.at(totals, bins.ravel(), values)
    return totals, sizes


def distributions(codes, values):
    """Posterior means per answer and outcome, and mass of each outcome."""
    totals, sizes = grouped_sums(codes, values)
    return totals/sizes[:, None], sizes/len(values)


def info_gain(codes, values):
    means, weight = distributions(codes, values)
    return conditional_entropy(values.mean(axis=0)) - weight @ conditional_entropy(means)


def responses(codes, values):
    sums, sizes = grouped_sums(codes, values)
    # A route response is a conjugate. Its fibers are equally sized cosets
    # of the common centralizer. Accumulate integer sums before dividing:
    # 192 identical biases must average to exactly 1 in every coordinate frame.
    if not np.all(sizes == sizes[0]) or len(values) != N:
        raise ValueError("Expected a full uniform orbit")
    size = int(sizes[0])
    means, w = sums / size, sizes / N
    B = (sums.T @ sums) / (N * size)
    eigenvalues, axes = np.linalg.eigh(B)
    if eigenvalues[-1] < 1e-10:
        alignment = np.zeros(len(PAIRS))
        df = 0.0
    else:
        top = axes[:, eigenvalues > eigenvalues[-1] - 1e-10]
        alignment = np.linalg.norm(top, axis=1)
        df = float(np.trace(B)**2 / np.sum(B*B))

    E = np.abs(sums).sum(axis=0) / N
    grad = np.sqrt(np.maximum(0, np.diag(B) - E**2))
    floor = 1/N
    inputs = [(float(e), max(floor, float(g)), 0.27, df) for e, g in zip(E, grad)]
    scores = {
        "random": np.ones(len(PAIRS)),
        "map_information": np.full(len(PAIRS), entropy(w).sum()),
        "question_information": 1 - w @ conditional_entropy(means),
        "cosine": np.sqrt(np.diag(B)),
        "eigenalignment": alignment,
        "resonance": np.array([r_full(*z) for z in inputs]),
        "simple_ratio": np.array([r_simple(*z) for z in inputs]),
        "planner": w @ (np.abs(means) == 1),
    }
    return scores, (int((grad < floor).sum()), float(np.max(np.abs(B@B-B))))


def priority(scores):
    """Return a distribution over tied best choices in each question column."""
    rounded = np.round(scores, 12)
    if not np.isfinite(rounded).all():
        raise ValueError("Undefined policy score")
    best = rounded == rounded.max(axis=0)
    return best / best.sum(axis=0)


@dataclass
class Decisions:
    scores: dict
    weights: dict
    floor_count: int
    projector_error: float


def decide(routes, state, horizon, models):
    """No case, output panel or hidden translation can enter this function."""
    by_policy = defaultdict(list)
    floors = 0
    worst = 0.0
    for choice in OPTIONS[horizon]:
        selected = tuple(routes[i] for i in choice)
        keys = features(selected)
        row, (count, err) = responses(predict(selected), PAIR_VALUES[state])
        floors += count
        worst = max(worst, err)
        for name, table in models.items():
            row[name] = [table.score(k) for k in keys]
        row["blind"] = [models["learned"].score(k[:2]) for k in keys]
        row["small_orbit"] = [-k[-1] for k in keys]
        row["wrong_question"] = np.roll(row["learned"], -1)
        for name, scores in row.items():
            by_policy[name].append(scores)
    scores = {k: np.array(v) for k, v in by_policy.items()}
    return Decisions(scores, {k: priority(v) for k, v in scores.items()}, floors, worst)


def greedy_second(routes, state, first, observation):
    """One disclosed response, all remaining actions scored counterfactually."""
    mask = CONJ[routes[first]] == observation
    values = PAIR_VALUES[state, mask]
    scores = [info_gain(CONJ[a, mask], values) if j != first else -np.ones(len(PAIRS))
              for j, a in enumerate(routes)]
    return priority(scores)
