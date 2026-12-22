"""Infer a scalar response model from the old optimizer traces and compile derivatives.

FRAME: readout
OFF-FRAME: power-only commitments on isolated NativeEigenCore output weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_opal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a forward model from experiments and use it to accept new commitments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software edits on Gaussian contexts, no semantic or pretrained performance claim
"""
from fractions import Fraction as F
from itertools import combinations_with_replacement

import numpy as np
from scipy.optimize import least_squares

from audit_etch import discover, solve, from_receipts


def fit(samples, count):
    values = np.array(samples)
    x, target = values[:, :count], values[:, -1]
    columns, powers, trials = [], [], []
    for degree in range(4):
        for selection in combinations_with_replacement(range(count), degree):
            columns.append(x[:, selection].prod(axis=1))
            powers.append(list(selection))
        mat = np.stack(columns, axis=1)
        coefs = np.linalg.lstsq(mat, target, rcond=1e-10)[0]
        rational = [F(float(v)).limit_denominator(128) for v in coefs]
        error = np.max(abs(mat@np.array(rational, dtype=float)-target)/(1+abs(target)))
        terms = [[str(c), s] for c, s in zip(rational, powers, strict=True) if c]
        trials.append(dict(degree=degree, error=float(error), terms=terms))
        if error < 1e-7:
            break
    return dict(trials=trials, best=min(trials, key=lambda t:t['error']))


def synthesize(records, update):
    old = discover(records, update)['winner']
    samples = []
    for r in records:
        z = solve(old, [r['powers'][i] for i in old['probes']], update)
        for a, b, loss in r['trials']:
            samples.append([a, b, z.real, z.imag, loss/r['powers'][1]])
    return dict(samples=len(samples), old=old, update=update,
                full=fit(samples, 4), reduced=fit(samples, 2))


def decode(law, receipt):
    high = receipt['pivot']
    data = receipt['pure']
    assert data[high] > 0
    measured = np.zeros(len(data), dtype=np.complex128)
    direct = measured.copy()
    for k, mixed in enumerate(receipt['mixed']):
        if k != high:
            values = [data[k], data[high], *mixed]
            measured[k] = solve(law['old'], values, law['update'])
            direct[k] = from_receipts(law['old']['probes'], values)
    return measured, direct


def flatten(w):
    return np.r_[w.real, w.imag]


def unpack(x):
    n = len(x)//2
    return x[:n]+1j*x[n:]


class Surface:
    def __init__(self, law, receipts, coords, scale, mode):
        # Axes 0,1 are the reference coefficient. Axes 2,3 are the
        # substitution in that reference from all remaining weights.
        m, d = np.shape(coords)
        ref = np.zeros((m, d))
        ref[np.arange(m), [r['pivot'] for r in receipts]] = 1
        self.gain = np.array([r['pure'][r['pivot']] for r in receipts])
        self.original = np.array([r['original'] for r in receipts])
        self.factor = np.array([r['factor'] for r in receipts])
        z = np.array(coords)
        self.rows = (ref-z)*scale
        self.axes = np.stack([np.hstack([a.real, -a.imag]) for a in
                              (ref, -1j*ref, z, -1j*z)])*scale
        self.mode = mode
        if mode != 'analytic':
            self.terms = [(float(F(c)), s) for c, s in law[mode]['best']['terms']]
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        if self.mode == 'analytic':
            y = self.rows@unpack(x)
            g = y.conj()[:, None]*self.rows
            power, jac = abs(y)**2, 2*np.hstack([g.real, -g.imag])
        else:
            values = self.axes@x
            power = np.zeros(len(self.gain))
            jac = np.zeros((len(power), len(x)))
            for coef, indices in self.terms:
                term = np.full(len(power), coef)
                for i in indices:
                    term *= values[i]
                power += term
                for k, j in enumerate(indices):
                    derivative = np.full(len(power), coef)
                    for h, i in enumerate(indices):
                        if h != k:
                            derivative *= values[i]
                    jac += derivative[:, None]*self.axes[j]
        ratio = self.gain/self.original
        return power*ratio-self.factor, jac*ratio[:, None]


def propose(arm, f, start, last):
    if arm == 'fixed':
        w = unpack(start)
        rhs = (np.sqrt(f.factor)-1)*(f.rows@w)
        return start+flatten(np.linalg.lstsq(f.rows, rhs, rcond=1e-11)[0])
    if arm in ('restart', 'warm'):
        result = least_squares(lambda x:f(x)[0], start if arm == 'restart' else last,
                               jac=lambda x:f(x)[1], method='trf',
                               ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=80)
        return result.x
    x = last.copy()
    for _ in range(40):
        loss, jac = f(x)
        if max(abs(loss)) <= 1e-9:
            break
        origin = x if arm == 'gauss' else start
        correction = np.linalg.lstsq(jac, jac@(x-origin)-loss, rcond=1e-11)[0]
        delta = origin+correction-x
        for i in range(8):
            proposal = x+delta/(2**i)
            if np.linalg.norm(f(proposal)[0]) < np.linalg.norm(loss):
                x = proposal
                break
        else:
            break
    return x
