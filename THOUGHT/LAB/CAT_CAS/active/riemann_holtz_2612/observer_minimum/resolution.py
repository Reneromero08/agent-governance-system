"""Resolution of the recursive singlet response on a bounded time interval.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B resolution.py --verify
"""
import argparse
from fractions import Fraction as F
from itertools import combinations, product
import json
from math import comb, factorial, pi, prod, sqrt
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply
from hierarchy import (PAULI, basis, check, direction, exchange, full, marginal,
                       project, vector_matrix)

HORIZONS = (.5, 2., 2*pi)
EPS = (.1, .01, .001)
WINDOW = (1.4, pi/2, 1.7)


def budget(t, eps):
    x = .75*t
    p = 0
    while x**(p+1)/factorial(p+1) > eps/2:
        p += 1
    scale = sum(x**j/factorial(j) for j in range(p+1))
    step = eps/(sqrt(2)*scale)
    return dict(degree=p, order=p+2, step=step, tail=x**(p+1)/factorial(p+1))


def propagate(h, a, zi, zj, times):
    """Independently write both bits and evolve on the full balanced sector."""
    check(h @ a.T, 0)
    x = np.hstack([a.T*(1+1j*b*zi[:, None])/sqrt(2) for b in (1, -1)])
    if times[0] == 0:
        check(np.diff(times), times[1])
        states = expm_multiply(-1j*h, x, start=0, stop=times[-1], num=len(times))
    else:
        states = np.array([expm_multiply(-1j*t*h, x) for t in times])
    probs = abs(states)**2
    check(probs.sum(axis=1), 1)
    plus, minus = np.split(zj @ probs, 2, axis=1)
    return (plus-minus)/2


def bounded(m):
    n = 2*(m+2)
    w, z = basis(n, n//2)
    h0 = exchange(n, 0)
    hsum = sum(1/j for j in range(1, m+1))
    h = h0+(exchange(n, m)-h0)/hsum
    s, v, _ = direction(m, m, h0)
    rng = np.random.default_rng(102400+m)
    raw = rng.integers(-10, 11, size=(2, len(w)))
    fresh = project(h0, n//2, raw[0]+1j*raw[1])
    a = np.stack([(s+v)/sqrt(2), (s-v)/sqrt(2), fresh/np.linalg.norm(fresh)])
    rho = marginal(full(n, a), n, list(reversed(range(m+2))))
    d = 1 << m
    b = np.eye(3*d)
    u, vec = np.linalg.eigh(b+(vector_matrix(m)-b)/hsum)
    q = (u-1.25)/.75
    assert max(abs(q)) <= 1+1e-9
    # Contract endpoint operators with one spectral column at a time.
    parts = vec.reshape(3, d, -1)
    weights = np.zeros((3, len(q)), complex)
    for g, axis in enumerate(PAULI):
        end = np.kron(PAULI[2], axis)
        reduced = np.einsum('siajb,ji->sab', rho.reshape(3, 4, d, 4, d), end)
        weights += np.einsum('sab,be,ae->se', reduced, parts[2], parts[g].conj(),
                             optimize=True)
    records = []
    for t in HORIZONS:
        ts = np.linspace(0, t, 9)
        truth = propagate(h, a, z[:, m], z[:, m+1], ts)
        check(truth, -(np.exp(-1j*np.outer(ts, u)) @ weights.T).imag)
        errors = []
        for eps in EPS:
            plan = budget(t, eps)
            p = np.arange(plan['degree']+1)
            moments = (q[:, None]**p).T @ weights.T
            assert np.abs(moments).max() <= 1+1e-9
            coeff = np.exp(-1.25j*ts[:, None])*(-.75j*ts[:, None])**p
            coeff /= [factorial(int(j)) for j in p]
            step = plan['step']
            approx = -(coeff @ (step*np.round(moments/step))).imag
            assert np.max(abs(truth+(coeff @ moments).imag)) <= plan['tail']+1e-9
            err = np.max(abs(truth-approx))
            assert err <= eps+1e-9
            errors.append(round(float(err), 10))
        records.append(dict(peak_pair_gap=round(float(max(abs(truth[:, 0]-truth[:, 1]))), 10),
                            quantized_max_errors=errors))
    return dict(m=m, by_horizon=records)


def laws(order, spacing):
    """Exchangeable signs, balanced over the two orientations of each imbalance."""
    d = order//2
    nodes = list(range(d+2)) if spacing == 1 else [0, 1]+[spacing*i for i in range(1, d+1)]
    groups = 2*nodes[-1]
    x = [j*j for j in nodes]
    coef = [F(1, prod(y-z for z in x if z != y)) for y in x]
    coef = [c/coef[0] for c in coef]
    pos = sum(c for c in coef if c > 0)
    distributions = []
    for sign in (1, -1):
        law = {}
        for j, c in zip(nodes, coef):
            if sign*c > 0:
                for k in (groups//2+j, groups//2-j):
                    law[k] = law.get(k, 0)+sign*c/(2*pos)
        assert sum(law.values()) == 1
        distributions.append(law)
    # All-plus events of each size determine every pattern by inclusion-exclusion.
    def moment(law, r):
        return sum(prob*F(comb(k, r), comb(groups, r)) for k, prob in law.items())
    for r in range(order+1):
        assert moment(distributions[0], r) == moment(distributions[1], r)
    assert moment(distributions[0], 2*d+2) != moment(distributions[1], 2*d+2)
    tail = max(sum(v for k, v in law.items() if abs(k-groups//2) > 1)
               for law in distributions)
    if spacing == 20:
        assert tail <= F(4, 399)
    return groups, distributions, tail


def omega(m, signs):
    # Basis on m marks, two endpoints, m complementary unmarked spins.
    n = 2*m+2
    w, z = basis(n, n//2)
    up = [i if bit else m+2+i for i, bit in enumerate(signs)]
    flips = ((1-z[:, up])//2).sum(axis=1)
    amps = np.array([(-1)**k/comb(m, k) for k in range(m+1)])
    return (z[:, m]-z[:, m+1])*amps[flips]/sqrt(8*(m+1))


def small(m):
    n = 2*m+2
    _, z = basis(n, n//2)
    signs = list(product((0, 1), repeat=m))
    a = np.stack([omega(m, bits) for bits in signs])
    check(np.linalg.norm(a, axis=1), 1)
    h0 = exchange(n, 0)
    check(h0 @ a.T, 0)
    rho = marginal(full(n, a), n, list(reversed(range(m))))
    e, v = np.linalg.eigh(vector_matrix(m))
    d = 1 << m
    curves = []
    for t in WINDOW:
        unitary = ((v*np.exp(-1j*t*e)) @ v.conj().T).reshape(3, d, 3, d)
        avg = np.trace(unitary, axis1=0, axis2=2)/3
        curves.append(np.einsum('sab,ba->s', rho, avg).imag)
    curves = np.array(curves)
    ids = [signs.index((1,)*k+(0,)*(m-k)) for k in range(m+1)]
    truth = propagate(exchange(n, m), a[ids], z[:, m], z[:, m+1], WINDOW)
    check(curves[:, ids], truth)
    check(propagate(h0, a[ids], z[:, m], z[:, m+1], WINDOW),
          -np.sin(WINDOW)[:, None])
    return signs, curves


def compact(order, cache):
    m, laws_pair, _ = laws(order, 1)
    if m not in cache:
        cache[m] = small(m)
    signs, curves = cache[m]
    weights = [[law.get(sum(s), F(0))/comb(m, sum(s)) for s in signs] for law in laws_pair]
    delta = [p-q for p, q in zip(*weights)]
    for r in range(order+1):
        for subset in combinations(range(m), r):
            bins = {}
            for bits, weight in zip(signs, delta):
                key = tuple(bits[i] for i in subset)
                bins[key] = bins.get(key, 0)+weight
            assert not any(bins.values())
    means = curves @ np.array(weights, dtype=float).T
    return dict(order=order, m=m, signed_gaps=np.round(means[:, 1]-means[:, 0], 10).tolist())


def main():
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    bounds = []
    for t in HORIZONS:
        row = [budget(t, eps) for eps in EPS]
        print('T', t, 'orders', [x['order'] for x in row], flush=True)
        bounds.append(row)
    signs = []
    for k in list(range(1, 13))+[32, 64]:
        groups, _, tail = laws(k, 20)
        signs.append(dict(order=k, groups=groups, tail=round(float(tail), 10)))
    cache = {}
    compact_rows = [compact(k, cache) for k in range(1, 6)]
    print(compact_rows, flush=True)
    trials = []
    for m in range(1, 7):
        trials.append(bounded(m))
        print(m, trials[-1], flush=True)
    data = dict(horizons=HORIZONS, errors=EPS, budgets=bounds, normalized=trials,
                sign_laws=signs, compact=compact_rows, times=WINDOW)
    path = Path(__file__).with_suffix('.json')
    result = json.dumps(data, indent=2)+'\n'
    if args.verify:
        assert path.read_text() == result
        print('Resolution ledger reproduced')
    else:
        path.write_text(result)


if __name__ == '__main__':
    main()
