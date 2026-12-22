"""Search experimental signatures and certify the resulting linear operations.

FRAME: readout
OFF-FRAME: rational vector measurements through calibrated mixtures
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_carillon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn an inferred measurement code into successive new inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software readout on archive-derived matrices
"""
from itertools import permutations, combinations_with_replacement, count
from math import gcd, prod

import numpy as np
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix


P = 1000003
WIDTH = 8


def rank(columns):
    # Proposal arithmetic only. Each row reduction fits in int64.
    a = np.array(columns, dtype=np.int64).reshape(-1, 48)
    size = 0
    for i in range(len(a)):
        hits = np.flatnonzero(a[i])
        if len(hits):
            p = hits[0]
            size += 1
            if i+1 < len(a):
                v = a[i]*pow(int(a[i, p]), -1, P) % P
                a[i+1:] = (a[i+1:] - a[i+1:, p:p+1]*v) % P
    return size


def op(a, b, sign):
    return tuple(x+sign*y for x, y in zip(a, b, strict=True))


def formulas(k):
    unit = tuple(tuple(int(i == j) for i in range(k)) for j in range(k))
    return (0,)*k, unit


class Synth:
    def __init__(self, calibration):
        self.cal = calibration
        self.c = np.array(calibration, dtype=np.int64).T % P
        self.one, self.unit = formulas(len(self.c))
        self.cache = {}
        self.stats = dict(attempts=0, collisions=0, duplicates=0)

    def evaluate(self, expr):
        if expr not in self.cache:
            raw = [prod(pow(a, power, P) for a, power in zip(row, expr, strict=True)) % P
                   for row in self.cal]
            self.cache[expr] = tuple(x*pow(raw[0], -1, P) % P for x in raw)
        return self.cache[expr]

    def profile(self, program):
        # The extra signatures have to contribute one independently
        # decodable column for every requested direction.
        c = (self.c[:, None, :]*np.array([self.evaluate(x) for x in program])) % P
        leaks = rank(c[1:].reshape(-1, 48))
        total = rank(c.reshape(-1, 48))
        return total if total == leaks+len(program) else 0

    def children(self, accepted):
        for i, expression in enumerate(accepted):
            for j, factor in enumerate((self.one, *self.unit)):
                sig = op(expression, factor, 1)
                for k, c in enumerate(self.unit):
                    for t, candidate in enumerate((op(sig, c, 1), op(sig, c, -1), op(c, sig, -1))):
                        yield candidate, [i, j, k, t]

    def learn(self, inherit):
        program = [self.one]
        ranks = [self.profile(program)]
        assert ranks[0]
        parents = [None]
        sizes = [0]
        while len(program) < WIDTH:
            best = None
            known = {self.evaluate(x) for x in program}
            for candidate, recipe in self.children(program if inherit else program[:1]):
                values = self.evaluate(candidate)
                if values in known:
                    self.stats['duplicates'] += 1
                    continue
                known.add(values)
                self.stats['attempts'] += 1
                r = self.profile(program+[candidate])
                if not r:
                    self.stats['collisions'] += 1
                elif best is None or r < best[0]:
                    best = r, candidate, recipe
            if best is None:
                break
            r, candidate, recipe = best
            ranks.append(r)
            program.append(candidate)
            parents.append(recipe)
            sizes.append(sizes[recipe[0]]+1)
        return dict(code=program, parents=parents, depths=sizes, ranks=ranks,
                    stats=dict(self.stats))

    def series(self):
        keys = range(1, len(self.unit))
        for a, b in permutations(keys, 2):
            diff = op(self.unit[a], self.unit[b], -1)
            yield 'power', [tuple(x*i for x in diff) for i in range(WIDTH)]
        for denom, *indices in permutations(keys):
            seq = [self.one]
            for degree in count(1):
                for terms in combinations_with_replacement(indices, degree):
                    expr = self.one
                    for idx in terms:
                        expr = op(op(expr, self.unit[idx], 1), self.unit[denom], -1)
                    seq.append(expr)
                    if len(seq) == WIDTH:
                        break
                if len(seq) == WIDTH:
                    break
            yield 'graded', seq

    def price(self, code):
        remain = WIDTH
        pieces = []
        while remain:
            block = code[:remain]
            while block and not (cost := self.profile(block)):
                block = block[:-1]
            assert block
            pieces.append((block, cost))
            remain -= len(block)
        return pieces


def integral(cal, code):
    # One independent scaling per setting. Materialize all commands
    # from the final exponents without evaluating any parent graph.
    low = [min(c) for c in zip(*code, strict=True)]
    result = []
    for row in cal:
        values = [prod(v**(a-b) for v, a, b in zip(row, expr, low, strict=True))
                  for expr in code]
        scale = gcd(*values)
        result.append([v//scale for v in values])
    return result


def exact(cal, code, cost):
    g = integral(cal, code)
    width = len(code)
    m = [[v*w for v in c for w in x] for c, x in zip(cal, g, strict=True)]
    equations = [list(col)+[int(i == j) for j in range(width)]
                 for i, col in enumerate(zip(*m, strict=True))]
    mat = DomainMatrix.from_list(equations, ZZ)
    reduced, denom, pivots = mat.rref_den(method='FF')
    assert len(pivots) == cost and max(pivots) < len(cal)
    den = int(denom)
    coeff = [[int(x) for x in row[len(cal):]] for row in reduced.to_list()[:cost]]
    scale = gcd(den, *(x for row in coeff for x in row))
    den //= scale
    coeff = [[x//scale for x in row] for row in coeff]
    check = np.array([m[i] for i in pivots], dtype=object).T @ np.array(coeff, dtype=object)
    assert den and np.array_equal(check, np.eye(len(equations), width, dtype=object)*den)
    return dict(ids=list(pivots), launches=[g[i] for i in pivots], coeff=coeff, scale=den)
