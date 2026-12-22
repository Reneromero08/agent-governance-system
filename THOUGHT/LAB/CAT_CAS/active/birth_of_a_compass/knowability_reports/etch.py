"""Discover equations for reusable two-command merges from trial powers.

FRAME: readout
OFF-FRAME: terminal complex projection on isolated CPU instances of NativeEigenCore
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_etch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce the equations for a reusable edit from observed consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software interventions on fresh initializations, no pretrained model or semantic claim
"""
from fractions import Fraction as F
from itertools import combinations, product

import numpy as np
from scipy.optimize import minimize
import thimble

TOL = 1e-7
MIXES = sorted((c for c in product(range(-2, 3), repeat=2) if any(c)),
               key=lambda c: (c[0]**2+c[1]**2, c))


def gaussian(rng, shape):
    return rng.standard_normal(shape)+1j*rng.standard_normal(shape)


def trial(read, rng, width):
    u, v = (gaussian(rng, width) for _ in range(2))
    u, v = u/np.linalg.norm(u), v/np.linalg.norm(v)
    log, cache = [], {}

    def objective(x):
        z = complex(*x)
        if z not in cache:
            cache[z] = read(u+z*v)
        log.append([z.real, z.imag, cache[z]])
        return cache[z]

    minimum = minimize(objective, np.zeros(2), method='Nelder-Mead',
                       options=dict(initial_simplex=[[0., 0.], [1., 0.], [0., 1.]],
                                    xatol=1e-10, fatol=1e-19, maxfev=256))
    trials = list(log)
    powers = [objective([0, 0]), read(v)]+[objective(c) for c in MIXES]
    return dict(trials=trials, powers=powers, success=bool(minimum.success),
                calls=len(cache)+1, best=minimum.x.tolist(), loss=float(minimum.fun))


def rank(x):
    singular = np.linalg.svd(x, compute_uv=False)
    return int(sum(singular > TOL*singular[0]))


def dependencies(x):
    keep, rules = [], []
    for j in range(x.shape[1]):
        if rank(x[:, keep+[j]]) > len(keep):
            keep.append(j)
            continue
        coeff = np.linalg.lstsq(x[:, keep], x[:, j], rcond=TOL)[0]
        rule = [F(0)]*x.shape[1]
        rule[j] = F(1)
        for k, v in zip(keep, coeff, strict=True):
            rule[k] = -F(float(v)).limit_denominator(128)
        err = np.max(np.abs(x@np.array(rule, dtype=float)))
        if err <= np.max(np.abs(x))*1e-6:
            rules.append([str(v) for v in rule])
    return rules


def solve(program, powers, update):
    p = [F(float(x)) for x in powers]
    n = len(p)
    statements = []
    for relation in program['rules']:
        def dot(offset):
            return sum(F(relation[offset+j])*x for j, x in enumerate(p))
        statements.append([dot(n), dot(2*n), -dot(0)])
    if program['kind'] == 'affine':
        return complex(*[float(sum(F(a)*v for a, v in zip(row, [F(1)]+p, strict=True)))
                         for row in program['predictor']])
    for left, right in combinations(statements, 2):
        a, b = left[:2]
        c, d = right[:2]
        if abs(a*d-b*c)*10**9 > max(abs(x) for x in [a, b, c, d])**2:
            solved = thimble.execute(update, [left, right])
            assert [r[:2] for r in solved] == [[1, 0], [0, 1]]
            return complex(*[float(r[2]) for r in solved])
    return None


def discover(records, update):
    raw = np.array([r['powers'] for r in records])
    goal = np.array([r['best'] for r in records])
    columns, attempts = [], []
    winner = None
    for i in range(raw.shape[1]):
        if rank(raw[:, columns+[i]]) <= len(columns):
            continue
        columns.append(i)
        x = raw[:, columns]
        basis = np.column_stack([np.ones(len(x)), x])
        fit = np.linalg.lstsq(basis, goal, rcond=TOL)[0].T
        simple = [[str(F(float(v)).limit_denominator(128)) for v in row] for row in fit]
        affine = dict(kind='affine', probes=columns[:], predictor=simple, rules=[])
        expanded = np.hstack((x, goal[:, :1]*x, goal[:, 1:]*x))
        lifted = dict(kind='implicit', probes=columns[:], rules=dependencies(expanded))
        for program in (affine, lifted):
            predicted = [solve(program, row, update) for row in x]
            errors = [abs(z-complex(*y)) for z, y in zip(predicted, goal, strict=True)
                      if z is not None]
            ok = len(errors) == len(x) and max(errors) <= 1e-5
            attempts.append(dict(size=len(columns), kind=program['kind'],
                                 fitted=len(errors), max_error=max(errors, default=None),
                                 passed=ok))
            if ok and winner is None:
                winner = program
    return dict(attempts=attempts, winner=winner, rank=len(columns))


def request(index, u, v):
    if index == 0:
        return u
    if index == 1:
        return v
    return u+complex(*MIXES[index-2])*v
