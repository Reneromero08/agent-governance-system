"""Choose the first full-rank intervention and update a bounded distribution of maps.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
from math import comb, prod

import numpy as np

from blind_maps import candidates, design, fibers, image_table, kernel, masks, response

N = 11
BLOCK = 32
LIMIT = 2048
TIMES = (256, LIMIT)
Q = 1 << 12
SCALE = 1 << 20
TAIL = 1 << 128


def demand(fact, message):
    if not fact:
        raise ValueError(message)


def channel(mass):
    # Push each signed column through the same eleven sensor channels.
    den = 67**12
    low, high = [den-sum(comb(12, j)*p**j*(67-p)**(12-j) for j in range(3))
                 for p in (2, 30)]
    a = mass.astype(object)
    for k in range(N):
        b = a.reshape(-1, 2, 1 << k, a.shape[1])
        hit = low*b[:, 0]+high*b[:, 1]
        miss = den*(b[:, 0]+b[:, 1])-hit
        b[:, 0], b[:, 1] = miss, hit
    return a, den**N


def observed(nmaps, size, labels, weight, diff):
    mass = np.zeros((1 << N, diff.shape[1]+1), dtype=np.int64)
    other = masks(N, 8-size)
    mass[other, 0] = nmaps
    mass[labels, 0] += len(other)*weight
    mass[labels, 1:] = len(other)*diff
    a, factor = channel(mass)
    den = 2*len(other)*nmaps*factor
    demand(a[:, 0].sum() == den and np.all(a[:, 1:].sum(axis=0) == 0), "Normalization")
    demand(np.all(a[:, 0] > abs(a[:, 1:]).sum(axis=1)), "Missing positive floor")
    return a, den


def increments(a, den):
    p = np.array([x/den for x in a[:, 0]])
    score = np.array([[x/row[0] for x in row[1:]] for row in a])
    info = score.T @ (p[:, None]*score)
    inc = np.linalg.solve(info, score.T).T
    # Exact first moments before rounding: zero at the center, identity
    # on response directions. Reject a numerically unstable table.
    demand(np.max(abs(p @ inc)) < 1e-10, "Nonzero center")
    demand(np.max(abs(inc.T @ (p[:, None]*score)-np.eye(len(info)))) < 1e-10, "Bad scaling")
    demand(abs(inc).max()*SCALE*LIMIT < 2**62, "Score overflow")
    return np.rint(inc*SCALE).astype(np.int64)


class Instrument:
    def __init__(self, calibration):
        self.family = candidates(N, calibration)
        table = image_table(N, self.family)
        for s, row in calibration.items():
            cells = fibers(table[s])
            demand(row.keys() == cells.keys() and
                   all(len(self.family)*v == len(cells[z]) for z, v in row.items()), "Base mass")
        self.basis, _, _ = kernel(table, calibration)
        self.action, menu = design(N, table, self.basis)
        self.dim = self.basis.shape[1]
        demand(menu[self.action][0] == self.dim, "No complete measurement")
        size = self.action.bit_count()
        labels, mass, diff = response(table[self.action], self.basis)
        self.sign = np.zeros(1 << N, dtype=np.int64)
        for s in masks(N, size):
            if not menu[s][0]:
                continue
            keys, m, d = response(table[s], self.basis)
            demand(np.array_equal(labels, keys) and np.array_equal(mass, m), "Different base")
            demand(np.array_equal(diff, d) or np.array_equal(-diff, d), "Different directions")
            self.sign[s] = 1 if np.array_equal(diff, d) else -1
        self.a, self.den = observed(len(self.family), size, labels, mass, diff)
        self.inc = increments(self.a, self.den)


def rounded(x, den):
    return (1 if x >= 0 else -1)*min(Q, (2*abs(x)*Q+den)//(2*den))


class Observer:
    def __init__(self, sensor):
        self.sensor = sensor
        self.n = self.good = 0
        self.total = np.zeros(sensor.dim, dtype=np.int64)
        self.w = [0]*sensor.dim
        self.stop = None
        self.lo = self.hi = TAIL
        self.factors = []

    def collect(self, inputs, raw):
        demand(raw.shape == (BLOCK, N, 12) and np.all(raw <= 1), "Replies")
        demand(inputs.shape == (BLOCK,), "Action block")
        output = (raw.sum(axis=2) >= 3) @ (1 << np.arange(N))
        signs = self.sensor.sign[inputs]
        # Test the estimate from previous blocks. The denominator is the
        # center likelihood. Uninformative controls contribute factor one.
        if self.stop is None:
            for z, sign in zip(output.tolist(), signs.tolist()):
                if sign:
                    row = self.sensor.a[z]
                    den = Q*row[0]
                    num = den+sign*sum(x*y for x, y in zip(row[1:], self.w))
                    self.factors.append((num, den))
                    self.lo = self.lo*num//den
                    self.hi = (self.hi*num+den-1)//den
        self.n += BLOCK
        self.good += int(np.count_nonzero(signs))
        self.total += signs @ self.sensor.inc[output]
        self.w = [rounded(x, SCALE*(self.good+64)) for x in self.total.tolist()]
        if self.stop is None and self.hi >= 100*TAIL:
            if self.lo < 100*TAIL:
                num = prod(x for x, _ in self.factors)
                den = prod(y for _, y in self.factors)
                self.lo = TAIL*num//den
                self.hi = (TAIL*num+den-1)//den
            if self.lo >= 100*TAIL:
                self.stop = self.n

    def forecast(self):
        return dict(n=self.n, charged=self.n*N*12, informative=self.good, alarm=self.stop,
                    weights=self.w.copy() if self.stop else [0]*self.sensor.dim)
