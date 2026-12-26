"""Test a ray of forecasts using a scalar measurement of future gain.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from math import gcd, prod
from types import SimpleNamespace

import numpy as np

from blind_maps import image_table
from learner_repair import BLOCK, LIMIT, Q, SCALE, demand, increments, rounded

POINTS = (128, 512, 2048)
STEPS = (1, 2, 4, 8)
TESTS = STEPS + (-8,)
UNIT = 1 << 100
BAR = 20


def gram(model):
    # Sum the integer distances between laws over all target settings,
    # in the learned coordinates. No reads from any target are needed.
    table = image_table(11, model.family)
    g = np.zeros((model.dim, model.dim), dtype=np.int64)
    for s in range(len(table)):
        if s.bit_count() in (5, 6, 7):
            _, inv = np.unique(table[s], return_inverse=True)
            d = np.zeros((int(inv.max())+1, model.dim), dtype=np.int64)
            np.add.at(d, inv, model.basis)
            g += d.T @ d
    return g


def group(model):
    # COMPRESS-01. Equal primitive rows have the same likelihood ratio.
    # Pool first, then check the independently refitted increments.
    seen = {}
    ids = []
    for row in model.a:
        div = gcd(*row)
        ids.append(seen.setdefault(tuple(x//div for x in row), len(seen)))
    ids = np.array(ids)
    rows = np.zeros((len(seen), model.dim+1), dtype=object)
    np.add.at(rows, ids, model.a)
    demand(np.array_equal(rows[ids, 1:]*model.a[:, :1], model.a[:, 1:]*rows[ids, :1]),
           "Grouping changed likelihood ratio")
    inc = increments(rows, model.den)
    demand(np.array_equal(inc[ids], model.inc), "Grouping changed increments")
    return SimpleNamespace(ids=ids, inc=inc, a=rows, den=model.den)


def words(raw):
    demand(raw.shape[1:] == (11, 12) and raw.max() <= 1, "Invalid data")
    return (raw.sum(axis=2) >= 3) @ (1 << np.arange(11))


def estimate(total, n):
    return [rounded(x, SCALE*(n+64)) for x in total.tolist()]


def ceilings(a, y, v, den):
    # Exact L1 support function of the cube. All arrays here are Python
    # integers, including the 67^132 channel denominator in the weights.
    moments = a.T @ y
    radius = sum(abs(moments[1:] - 2*Q*SCALE*den*v))
    return tuple(-((-(sign*moments[0]+radius))//den) for sign in (1, -1))


def first(factors, path, den, unit=UNIT):
    lo = hi = unit
    for n in range(BLOCK, len(path)+1, BLOCK):
        for i in path[n-BLOCK:n]:
            num = factors[i]
            lo = lo*num//den
            hi = (hi*num+den-1)//den
        if lo >= BAR*unit:
            return n
        if hi >= BAR*unit:
            num = prod(factors[i] for i in path[:n])
            div = den**n
            if num >= BAR*div:
                return n
            lo, mod = divmod(num*unit, div)
            hi = lo+int(bool(mod))
    return 0


class Validation:
    def __init__(self, compressed, g, proposal):
        w = np.array(proposal, dtype=object)
        v = g.astype(object) @ w
        b = w @ v
        demand(b >= 0 and max(abs(w)) <= Q, "Bad forecast")
        self.grouped = compressed
        self.cost = SCALE*b
        self.y = (2*Q)*(compressed.inc.astype(object) @ v)
        self.c = ceilings(compressed.a, self.y, v, compressed.den)
        self.factors = {}
        self.r = 1
        if b:
            moment = compressed.a[:, 0] @ (self.y*self.y)
            # Protect both tests all along the ray. The second moment
            # sets the wager size, and has no role in its validity.
            scale = -((-moment)//(compressed.den*self.cost))
            bound = max(max(abs(sign*(self.y-t*self.cost)-c))
                        for sign, c in zip((1, -1), self.c) for t in (0, 1))
            self.r = max(1, scale, 2*bound)
            for j in TESTS:
                sign = 1 if j > 0 else -1
                c = self.c[int(j < 0)]
                nums = 8*(self.r + sign*self.y-c)-j*self.cost
                demand(min(nums) >= 4*self.r and max(nums) <= 12*self.r, "Unsafe wager")
                self.factors[j] = nums.tolist()

    def evaluate(self, raw, past, n):
        comp = self.grouped
        path = comp.ids[words(raw)]
        demand(len(path) == LIMIT and n > 0 and n % BLOCK == 0, "Validation path")
        keys = path.tolist()
        stop = {j: first(row, keys, 8*self.r) for j, row in self.factors.items()}
        if not stop:
            stop = {j: 0 for j in TESTS}
        order = [stop[j] or LIMIT+1 for j in STEPS]
        demand(order == sorted(order), "Non-nested checks")
        epochs = []
        for m in POINTS:
            total = comp.inc[path[:m]].sum(axis=0)
            empirical = 8*sum(self.y[path[:m]])
            loose = max([0]+[j for j in STEPS if self.cost and empirical > j*self.cost*m])
            reject = 0 < stop[-8] <= m
            full = 0 < stop[8] <= m
            valid = [j for j in STEPS if 0 < stop[j] <= m and (j < 8 or not reject)]
            epochs.append(dict(m=m, sample=loose, partial=max([0]+valid),
                               full=8*int(full and not reject), harm=reject,
                               conflict=reject and full, restart=estimate(total, m),
                               longer=estimate(past+total, n+m)))
        return dict(c=list(self.c), r=self.r, cost=self.cost,
                    stops=[stop[j] for j in TESTS], epochs=epochs)
