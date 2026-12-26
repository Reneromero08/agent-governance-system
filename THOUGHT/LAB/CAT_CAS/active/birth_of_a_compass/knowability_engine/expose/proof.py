"""Audit operator spectra and exact positive aliases, independently of queries.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from itertools import product, combinations
from math import gcd
from mpmath import iv as I
import numpy as np
from access import check, inputs, forms, count
from learner import alias, normals

I.dps = 45


@lru_cache(None)
def root(h, j):
    return I.cos(2*I.pi*j/h)


@lru_cache(None)
def mobius(n):
    return 1 if n == 1 else -sum(mobius(t) for t in range(1, n) if n % t == 0)


@lru_cache(None)
def ramanujan(h, k):
    return sum(t*mobius(h//t) for t in range(1, h+1) if gcd(h, k) % t == 0)


class R:
    """Integer combinations of powers of zeta_h. Real symmetric inputs only."""
    def __init__(self, h, c):
        self.h = h
        self.c = {k: x for k, x in c.items() if x}

    def __add__(self, b):
        if isinstance(b, int):
            b = R(self.h, {0: b})
        out = self.c.copy()
        for k, x in b.c.items():
            out[k] = out.get(k, 0)+x
        return R(self.h, out)

    __radd__ = __add__

    def __neg__(self):
        return R(self.h, {k: -x for k, x in self.c.items()})

    def __sub__(self, b):
        return self+(-b)

    def __mul__(self, b):
        if isinstance(b, int):
            return R(self.h, {k: v*b for k, v in self.c.items()})
        assert self.h == b.h
        out = {}
        for i, x in self.c.items():
            for j, y in b.c.items():
                k = (i+j) % self.h
                out[k] = out.get(k, 0)+x*y
        return R(self.h, out)

    __rmul__ = __mul__

    def zero(self):
        # Sum of squared moduli over primitive conjugates; integer, no tolerance.
        return sum(x*y*ramanujan(self.h, i-j) for i, x in self.c.items()
                   for j, y in self.c.items()) == 0

    def real(self):
        check(all(self.c.get((-k) % self.h) == v for k, v in self.c.items()),
              "not real under conjugation")
        return sum((v*root(self.h, k) for k, v in self.c.items()), I.mpf(0))


def tone(h, k):
    return R(h, {k: 1}) + R(h, {(-k) % h: 1})


def det(rows):
    if len(rows) == 1:
        return rows[0][0]
    return sum((-1)**i * x * det([r[:i]+r[i+1:] for r in rows[1:]])
               for i, x in enumerate(rows[0]))


def reconstruct(X, cut):
    i, others, minor = (cut[k] for k in ("row", "support", "minor"))
    check(i not in others and len(set(others)) == len(others) == len(minor)+1,
          "invalid support")
    one = R(X[0][0].h, {0: 1})
    cols = [[one] + [X[r][j] for j in minor] for r in others+[i]]
    den = det(cols[:-1])
    nums = [det(cols[:k]+[cols[-1]]+cols[k+1:-1]) for k in range(len(others))]
    check(not den.zero() and (sum(nums)-den).zero(), "bad minor")
    weights = [n.real()/den.real() for n in nums]
    check(all(w > 0 for w in weights), "nonpositive mixture")
    check(set(cut["chosen"]).issubset(cut["same"]), "cut misses own query")
    for j in cut["same"]:
        check((sum(n * X[r][j] for n, r in zip(nums, others, strict=True))
               -den*X[i][j]).zero(), "false skip")
    return weights


def spectral(e):
    spec, sites = e["spec"], e["permutation"]
    ops, moves, costs, perm = inputs(spec)
    check(perm == sites and moves == e["moves"] and costs == e["costs"] and
          e["bank"] == sha256(ops.astype("<i8").tobytes()).hexdigest(), "bank drift")
    if isinstance(spec, int):
        # Reconstruct the eigenfunctions from the action at the principal row.
        fs = forms(spec)
        n, h = len(fs), 2*len(fs)-1
        check(len(moves) == n-1 and all(0 < b < a < c for a, b, c in fs[1:]),
              "self-inverse row")
        addresses = [next(k for k, g in enumerate(fs) if count(g, p)) for p in moves]
        check(sorted(addresses) == list(range(1, n)), "missing representative")
        grid = [tone(h, k) for k in range(n)]
        exact, binding = [], []
        for proposal in e["proposed"]:
            mode = [min(range(n), key=lambda k: abs(float(grid[k].real().mid)-v*1.e-9))
                    for v in proposal]
            row = [grid[k] for k in mode]
            phase = [0]*n
            for a, t in zip(addresses, mode, strict=True):
                phase[a] = t
            # A hollow calibration on one matrix cannot pass these all-edge checks.
            for op, jump in zip(ops, mode, strict=True):
                for j, coeff in enumerate(op):
                    x = phase[sites[j]]
                    want = [min(t % h, (-t) % h) for t in [x+jump, x-jump]]
                    got = [phase[sites[k]] for k, m in enumerate(coeff) for _ in range(m)]
                    check(sorted(got) == sorted(want), "edge disagreement")
            exact.append(row)
            binding.append(phase)
    else:
        # Independent Walsh response by counting actual displacements.
        labels = list(product(*(range(d+1) for d in spec)))
        def signature(label):
            return tuple(sum((-1)**((s & (2**label[j]-1)).bit_count())
                             for s in range(2**spec[j]) if s.bit_count() == r)
                         for j, r in moves)
        by_row = {signature(label): label for label in labels}
        exact, binding = [], []
        for proposal in e["proposed"]:
            row = tuple(round(v/1.e9) for v in proposal)
            binding.append(by_row[row])
            exact.append([R(1, {0: k}) for k in row])
    check(len(set(map(tuple, binding))) == len(sites), "incomplete modes")
    for xs, guess in zip(exact, e["proposed"], strict=True):
        check(all(abs(x.real()*10**9-t) < 1 for x, t in zip(xs, guess, strict=True)),
              "signature mismatch")
    return exact, binding


def expose(X, ids, dirs):
    gap = I.mpf(1000)
    for i, direction in enumerate(dirs):
        scale = sum(map(abs, direction))
        check(scale > 0 and len(ids) == len(direction), "empty direction")
        for k in range(len(X)):
            if i == k:
                continue
            val = sum(c*(X[i][j]-X[k][j]) for c, j in zip(direction, ids)).real()/scale
            check(val > 0, ("unsupported vertex", i, k, ids))
            if val.a < gap.a:
                gap = val
    check(len(dirs) == len(X), "missing direction")
    return gap


def prove(e):
    X, binding = spectral(e)
    costs = e["costs"]
    coords = range(len(costs))
    selected = e["selected"]
    def key(ids):
        return len(ids), sum(costs[i] for i in ids), list(ids)
    def distinct(ids):
        return all(any(not (a[j]-b[j]).zero() for j in ids)
                   for a, b in combinations(X, 2))
    pool = [ids for k in range(1, len(selected)+1) for ids in combinations(coords, k)]
    check(list(min(filter(distinct, pool), key=key)) == e["identify"], "ID baseline")
    for hit in e["laws"]:
        i, j, a, b, c = hit
        for row in X:
            x, y = row[selected[i]], row[selected[j]]
            lhs = R(x.h, {0: 1})
            for _ in range(e["degree"]):
                lhs = lhs*x
            check((1000000*lhs - round(a*1000000) - round(b*1000000)*x
                   - round(c*1000000)*y).zero(), "learned relation")
    weights = [reconstruct(X, cut) for cut in e["cuts"]]
    cheap = [ids for ids in pool if key(ids) < key(selected)]
    for ids in cheap:
        check(any(set(ids).issubset(cut["same"]) for cut in e["cuts"]),
              ("unproven alternative", ids))
    gap = expose(X, selected, e["directions"])
    # Independently verify the naive prefix until it works.
    lam = np.array([[float(v.real().mid) for v in row] for row in X])
    prefix = sorted(coords, key=lambda j: (costs[j], j))
    metrics = dict(alias_lp=0, directions_lp=0)
    for k in range(1, len(prefix)+1):
        ids = prefix[:k]
        fail = alias(lam, ids, metrics)
        if fail is None:
            expose(X, ids, normals(lam[:, ids], metrics))
            break
        reconstruct(X, fail)
    else:
        raise ValueError("prefix failed")
    special = None
    for cut, w in zip(e["cuts"], weights):
        if set(e["identify"]).issubset(cut["same"]):
            special = cut, w
            break
    check((special is None) == (selected == e["identify"]), "absent ID collision")
    return X, binding, special, dict(prefix=prefix[:k], cheaper=len(cheap),
                                     cuts=len(weights), margin="%.10g" % float(gap.a)), gap
