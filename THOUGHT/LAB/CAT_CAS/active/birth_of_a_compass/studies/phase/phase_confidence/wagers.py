"""Test every proposed dictionary by conditional predictions inside two reply groups.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
from functools import cache
from hashlib import sha256
from itertools import combinations
from math import log2

import numpy as np

from sensor import (ADJ, ALL, BLOCK, HOME, LIMIT, N, NO, READINGS, check, forecast_masks,
                    packed, seal, source_hashes, ticket_audit, unanimous, universe, votes)

SCALE = 4096
GRID = LIMIT+1
SQUARE = GRID*GRID


def lower(n, d):
    # The floating estimate is just a hint. Verify both inequalities
    # by exact integer powers before any increment can be used.
    k = int(np.floor(SCALE*log2(n/d)))
    a, b = n**SCALE, d**SCALE
    a, b = a << max(0, -k), b << max(0, k)
    check(b <= a < 2*b, "Inexact grid floor")
    return k


THRESHOLD = lower(100, 1)+1


@cache
def neighborhoods():
    # For each first symbol store every map's four valid reply positions
    # as one of the 330 combinations. Indices skip the first token.
    table = universe()[0]
    sets = list(combinations(range(11), 4))
    flags = np.zeros((len(sets), 11), dtype=np.uint8)
    for j, s in enumerate(sets):
        flags[j, list(s)] = 1
    code = np.full(2048, -1, dtype=np.int16)
    shifts = 1 << np.arange(11, dtype=np.int32)
    code[flags @ shifts] = np.arange(len(sets))
    charts = np.zeros((12, N), dtype=np.intp)
    hits = np.zeros((12, 12, N), dtype=np.uint8)
    for u in range(12):
        for v in READINGS[u]:
            hits[u, v] = ADJ[table[:, u], table[:, v]]
        bits = shifts @ hits[u, list(READINGS[u])]
        charts[u] = code[bits]
        check(int(charts[u].min()) >= 0, "Non-cubic neighborhood")
        for j, v in enumerate(READINGS[u]):
            check(np.array_equal(hits[u, v], flags[charts[u], j]), "Wrong group")
    return flags, charts, hits


@cache
def weights():
    # axes: channel mode, predicted pattern, partner slot, tested pattern
    flags = neighborhoods()[0]
    lookup = np.empty((2, 330, 11, 330), dtype=np.int16)
    ratios = {}
    for mode in (0, 1):
        q = np.where(flags, 15 if mode else 1, 1 if mode else 9).astype(np.int16)
        check((q.sum(axis=1) == 67).all(), "Weights")
        match_mass = q @ flags.T
        # For each tested neighborhood and each prediction, group mass
        # has only five possible values, indexed by overlap.
        for hit, size, mass in ((True, 4, match_mass), (False, 7, 67-match_mass)):
            for n in np.unique(q).tolist():
                grid = np.zeros(68, dtype=np.int16)
                for d in np.unique(mass).tolist():
                    k = lower(size*n, d)
                    check(-32768 <= k < 32768, "Increment range")
                    ratios[size*n, d] = k
                    grid[d] = k
                for j in range(11):
                    idx = np.ix_(q[:, j] == n, flags[:, j] == hit)
                    lookup[mode, :, j, :][idx] = grid[mass[idx]]
    check(int(np.max(np.abs(lookup.astype(np.int32))))*LIMIT < 2**31, "Overflow")
    return lookup, sorted((a, b, k) for (a, b), k in ratios.items())


@cache
def ranks():
    # Exact likelihood numerators on the entire count grid. A common
    # denominator 67^t cancels. Unique ranks avoid float comparisons.
    values = [15**h*9**l for h in range(GRID) for l in range(GRID)]
    order = sorted(range(SQUARE), key=values.__getitem__)
    check(len(set(values)) == SQUARE, "Ambiguous factorization")
    rank = np.zeros(SQUARE, dtype=np.uint16)
    rank[order] = np.arange(SQUARE)
    return values, rank


def prior(row, buy):
    # Observing the offer itself changes the prior on the dictionary.
    table = universe()[0]
    mass = np.asarray(row["once"], dtype=np.int64)[table[:, row["offer"]]]
    check(mass.min() > 0 and int(mass.max())*N*11 < 2**53, "Weight precision")
    return mass.astype(np.float64), unpack_offset(buy)


def unpack_offset(buy):
    raw = np.frombuffer(buy.to_bytes(N//8, "little"), dtype=np.uint8)
    return SQUARE*np.unpackbits(raw, bitorder="little").astype(np.int32)


def fit(phase_hits, sizes, evidence=None):
    # Number of compatible readings in the four high positions (a)
    # and incompatible readings in the other seven (b), by chart.
    values, rank = ranks()
    n = int(sizes.sum())
    total = phase_hits.sum(axis=0, dtype=np.int32)
    high = phase_hits[:4].sum(axis=0, dtype=np.int32)
    last, best = int(sizes[:4].sum()), -1
    if evidence is not None:
        weights0, offset = evidence
        hist = np.zeros(2*SQUARE, dtype=np.float64)
    for z in range(11):
        # a * GRID + b where b = (n - last) - (total - high)
        code = (GRID+1)*high-total+(n-last)
        score = rank[code]
        index = int(score.argmax())
        if score[index] > best:
            best, origin, chart = int(score[index]), z, index
        if evidence is not None:
            hist += np.bincount(code+offset, weights=weights0, minlength=2*SQUARE)
        high -= phase_hits[z]
        high += phase_hits[(z+4) % 11]
        last += int(sizes[(z+4) % 11])-int(sizes[z])
    if evidence is None:
        return origin, chart
    # Binned counts are integer sums below 2^53. The final weighted
    # sums use unbounded Python integers before any ratio comparison.
    check(int(hist.sum()) == int(weights0.sum())*11, "Lost posterior mass")
    sides = [sum(int(row[k])*values[k] for k in np.flatnonzero(row).tolist())
             for row in hist.reshape((2, SQUARE))]
    return origin, chart, sides


def certain(sides):
    wait, buy = sides
    check(wait+buy > 0, "No hypothesis")
    return (buy >= wait) if 100*min(wait, buy) <= wait+buy else None


class Reader:
    # The reader has no trial index, hidden frame or known winning action.
    def __init__(self, row):
        self.row = row
        self.buy = votes(row["menus"], row["offer"])
        self.forecasts = forecast_masks(row)
        self.step = 0
        self.alive = np.ones(N, dtype=bool)
        self.balance = np.zeros(N, dtype=np.int32)
        self.ended = np.full(N, NO, dtype=np.uint8)
        self.flags, self.charts, self.hits = neighborhoods()
        self.pay = weights()[0]
        self.cum = np.zeros((11, N), dtype=np.uint8)
        self.sizes = np.zeros(11, dtype=np.int16)
        self.history = []
        self.origin = self.chart = None
        self.evidence = prior(row, self.buy)
        self.pending = None
        self.log = []
        self.record = {}
        self.poll(ALL)
        mass, offset = self.evidence
        sides = [int(mass[offset == tag].sum()) for tag in (0, SQUARE)]
        self.posterior(sides[1] >= sides[0], sides, None)
        self.pay_counts = [0, 0, 0]

    def posterior(self, forced, sides, best):
        wait, buy = sides
        self.log.append(dict(fixed=forced, posterior=certain(sides), majority=buy >= wait,
                             odds=sha256(str(sides).encode("ascii")).hexdigest(), peak=best,
                             maps=int(self.alive.sum()), predictor=None if self.chart is None
                             else [self.origin, self.chart]))

    def poll(self, s):
        if not s:
            self.record.setdefault("empty", self.step)
            return
        if "move" not in self.record:
            a = unanimous(s, self.buy)
            if a is not None:
                self.record["move"] = [self.step, a, s.bit_count()]
        if "forecast" not in self.record:
            for g in self.forecasts:
                if g & s == s:
                    index = (s & -s).bit_length()-1
                    e = universe()[0][index, self.row["offer"]]
                    self.record["forecast"] = [self.step, self.row["once"][e],
                                               self.row["twice"][e], s.bit_count()]
                    break
        if "map" not in self.record and s.bit_count() == 1:
            self.record["map"] = [self.step, s.bit_length()-1]

    def predict(self, u, z):
        # Fix a distribution *before* the hidden partner is exposed.
        check(self.pending is None and self.step < LIMIT and 0 <= u < 12 and 0 <= z < 11,
              "Unexpected input")
        p = None if self.chart is None else (int((z-self.origin) % 11 < 4),
                                            int(self.charts[u, self.chart]))
        self.pending = u, z, p
        if p is None:
            return [1]*11
        mode, pattern = p
        return [(15 if mode else 1) if f else (1 if mode else 9) for f in self.flags[pattern]]

    def see(self, v):
        check(self.pending is not None, "Missing prediction")
        u, z, p = self.pending
        self.pending = None
        self.step += 1
        check(v in READINGS[u], "Bad partner")
        if p is not None:
            mode, pattern = p
            j = READINGS[u].index(v)
            match = self.flags[pattern, j]
            self.pay_counts[(1 if mode else 2) if match == mode else 0] += 1
            self.balance += self.pay[mode, pattern, j][self.charts[u]]
            new = (self.balance >= THRESHOLD) & self.alive
            self.ended[new] = self.step
            self.alive[new] = False
            self.poll(packed(self.alive))
        self.cum[z] += self.hits[u, v]
        self.sizes[z] += 1
        if self.step % BLOCK == 0:
            self.update()

    def update(self):
        check(self.pending is None, "Lookahead")
        z, d, sides = fit(self.cum, self.sizes, self.evidence)
        self.posterior(bool(self.buy >> d & 1), sides, [z, d])
        self.log[-1]["counts_1_15_9"] = self.pay_counts
        self.pay_counts = [0, 0, 0]
        if self.step == LIMIT:
            return
        if self.step <= BLOCK*2:
            self.origin, self.chart = z, d
        else:
            old, sizes = self.history.pop(0)
            self.origin, self.chart = fit(self.cum-old, self.sizes-sizes)
        self.history.append((self.cum.copy(), self.sizes.copy()))
