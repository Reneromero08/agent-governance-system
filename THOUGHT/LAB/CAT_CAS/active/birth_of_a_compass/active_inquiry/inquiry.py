"""Keep the empirical parity minimizers and compare their predictions on previews.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a discriminating experiment and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "prediction_control"))
from forecast import Forecast, PARITY, basis, project


@dataclass(frozen=True)
class Fits:
    """Counts and future sums by stable code suffice for all future refits."""
    checks: tuple
    counts: np.ndarray
    sums: np.ndarray

    @classmethod
    def train(cls, views, y):
        checks = basis(views)
        size = 1 << len(checks)
        return cls(checks, np.zeros(size, dtype=int),
                   np.zeros((size, y.shape[1]), dtype=int)).add(views, y)

    def add(self, views, y):
        code = project(views, self.checks)
        if not np.array_equal(code[:, 0], code[:, 1]):
            raise ValueError("New observations violate a learned repeat invariant")
        counts, sums = self.counts.copy(), self.sums.copy()
        np.add.at(counts, code[:, 0], 1)
        np.add.at(sums, code[:, 0], y)
        counts.setflags(write=False)
        sums.setflags(write=False)
        return Fits(self.checks, counts, sums)

    def winners(self):
        # The constant part of the squared error cancels. Keep every mask
        # with maximal explained energy, in the old forecaster's local order.
        masks = np.arange(1, len(self.counts))
        ones = PARITY[masks[:, None] & np.arange(len(self.counts))]
        n, v = ones @ self.counts, ones @ self.sums
        count = np.stack((self.counts.sum()-n, n), axis=1)
        sums = np.stack((self.sums.sum(axis=0)-v, v), axis=1)
        squares = (sums**2).sum(axis=2)
        gains = {i: Fraction(int(a), int(x)) + Fraction(int(b), int(y))
                 for i, ((a, b), (x, y)) in enumerate(zip(squares, count, strict=True))
                 if x and y}
        if not gains:
            raise ValueError("No nonconstant forecast")
        best = max(gains.values())
        tied = [i for i, value in gains.items() if value == best]
        result = []
        for i in tied:
            head = sums[i]/count[i, :, None]
            head.setflags(write=False)
            result.append(Forecast(self.checks, int(masks[i]), head, len(tied)))
        return tuple(result)


def disagreement(models, previews):
    """Each row is an offer. Each column is one preview byte for an endpoint."""
    guesses = np.stack([m.head[m.read(previews)] for m in models])
    delta = guesses[:, None] - guesses[None, :]
    return (delta**2).sum(axis=(3, 4)).max(axis=(0, 1))


def choose(models, previews):
    scores = disagreement(models, previews)
    return int(np.argmax(scores)) if np.any(scores > 0) else None


def affine_rank(codes):
    points = [int(x) for x in codes]
    if not points:
        raise ValueError("Need at least one point")
    span = {0}
    for x in points[1:]:
        shift = x ^ points[0]
        if shift not in span:
            span |= {v ^ shift for v in span}
    return len(span).bit_length()-1


def baselines(checks, training_bytes, previews):
    """Neither geometric policy uses an outcome, a fitted head or its loss."""
    known = np.unique(project(training_bytes, checks)).tolist()
    menu = project(previews, checks).tolist()
    rank = [affine_rank(known + pair) - affine_rank(known) for pair in menu]
    distance = [min((a ^ b).bit_count() for a in pair for b in known) for pair in menu]
    return int(np.argmax(rank)), int(np.argmax(distance)), rank, distance
