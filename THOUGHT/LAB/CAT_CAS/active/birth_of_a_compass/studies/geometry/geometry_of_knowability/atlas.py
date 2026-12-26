"""Exact four-port atlas. Group actual replies and keep every compatible vote.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product
from math import sqrt
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "discovery_law"))
sys.path.insert(0, str(LAB))
from independent import act, group, inverse, replies
from _lib.formula import r_full

MAPS = tuple(group(4))
BACKS = tuple(map(inverse, MAPS))
PAIRS = tuple(combinations(range(4), 2))
INPUTS = tuple(product((1, -1), repeat=4))
QUERY = (0, 1)
LEVELS = (F(2, 3), F(3, 4), F(1))
N = len(MAPS)
IDS = {m: i for i, m in enumerate(MAPS)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dist(counts):
    total = sum(counts.values())
    require(total > 0 and min(counts.values()) >= 0, "Invalid distribution")
    return tuple((x, F(w, total)) for x, w in sorted(counts.items()) if w)


def mix(components):
    counts = Counter()
    for w, hist in components:
        require(w >= 0, "Negative weight")
        for c, p in hist:
            counts[c] += w*p
    return dist(counts)


def cover(hist, threshold):
    return sum((p for c, p in hist if c >= threshold), F(0))


def tails(hist):
    return tuple(cover(hist, t) for t in LEVELS)


def moments(hist):
    return tuple(sum((2*c-1)**k*w for c, w in hist) for k in (1, 2))


def integrate(hist):
    """Integrate the tail and twice the bias times the tail, exactly."""
    left = first = second = F(0)
    for c, _ in hist:
        right = 2*c-1
        height = cover(hist, c)
        first += (right-left)*height
        second += (right**2-left**2)*height
        left = right
    return first, second


def vector_text(v):
    return list(map(str, v))


def hist_text(hist):
    return {str(x): str(w) for x, w in hist}


@dataclass(frozen=True)
class Profile:
    hist: tuple
    matrix: tuple  # Flattened second moment of the six posterior pair means.

    @property
    def df(self):
        tr = sum(self.matrix[::7])
        square = sum(x*x for x in self.matrix)
        return tr*tr/square if square else F(0)

    @property
    def score(self):
        e, m2 = moments(self.hist)
        return r_full(float(e), max(1/N, sqrt(m2-e*e)), 0.27, float(self.df))

    def export(self):
        e, m2 = moments(self.hist)
        return dict(hist=hist_text(self.hist), coverage=vector_text(tails(self.hist)),
                    E=str(e), second=str(m2), variance=str(m2-e*e), Df=str(self.df),
                    matrix=vector_text(self.matrix), R=round(self.score, 14))


def combine(atlas, ticket):
    """Draw ticket, disclose button, then measure. Pool BEFORE scoring."""
    weights = dist(ticket)
    hist = mix((w, atlas[a].hist) for a, w in weights)
    matrix = tuple(sum(w*atlas[a].matrix[k] for a, w in weights) for k in range(36))
    return Profile(hist, matrix)


def enumerate_all():
    # For all-positive input the signs of the frame give the query votes.
    ballots = [tuple(1 if m[i]*m[j] > 0 else -1 for i, j in PAIRS) for m in MAPS]
    out = {}
    for a in MAPS:
        bins = defaultdict(list)
        for b, ballot in zip(replies(a, MAPS, BACKS), ballots, strict=True):
            bins[b].append(ballot)
        size = len(next(iter(bins.values())))
        require(len(bins)*size == N and all(len(v) == size for v in bins.values()),
                "Response classes must have equal weight")
        totals = [tuple(map(sum, zip(*block, strict=True))) for block in bins.values()]
        hist = dist(Counter(F(size+abs(z[0]), 2*size) for z in totals))
        matrix = tuple(F(sum(z[i]*z[j] for z in totals), size*N)
                       for i in range(6) for j in range(6))
        require(moments(hist) == integrate(hist) and moments(hist)[1] == matrix[0],
                "Tail reconstruction failed")
        out[a] = Profile(hist, matrix)
    return out


def pilot():
    a = Counter(replies((1, 3, 4, 2), MAPS, BACKS))
    b = Counter(replies((1, 2, 4, 3), MAPS, BACKS))
    b.update(replies((2, 3, 4, -1), MAPS, BACKS))
    return a, b


def extremal():
    # Four equally weighted sign orientations of a 3-cycle on 1,2,3.
    a = Counter((2*i, 3*j, i*j, 4) for i, j in product((1, -1), repeat=2))
    # Two swaps plus three mutually orthogonal signed four-cycle directions.
    b = Counter({(1, 2, 4, 3): 2, (2, 1, 3, 4): 2, (-2, 3, 4, 1): 4,
                 (2, -3, 4, 1): 2, (2, 3, -4, 1): 2})
    return a, b
