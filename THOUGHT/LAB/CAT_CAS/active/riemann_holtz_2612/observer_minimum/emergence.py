"""Autonomous records in one undivided finite space.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B emergence.py --verify
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

from itertools import product
from math import factorial
import sys
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).parent
EPS = 1.e-8
CASES = [('real', 32, (0, 11)), ('complex', 32, (0, 11)),
         ('complex', 243, (0, 61, 143))]


def check(x, y):
    assert np.max(abs(np.asarray(x)-y)) < EPS


def dag(x):
    return x.conj().T


def rotation(rng, d, real):
    x = rng.standard_normal((d, d))
    if not real:
        x = x+1j*rng.standard_normal(x.shape)
    u, r = np.linalg.qr(x)
    return u*(np.diag(r)/np.abs(np.diag(r)))


def periodic(d, real):
    # Frequency representation, no local observables or tensor factors.
    theta = 2*np.pi*np.arange(d)/d
    if not real:
        return np.diag(np.exp(1j*theta)), np.ones(d)/np.sqrt(d)
    assert d % 2 == 0
    u = np.eye(d)
    u[1, 1] = -1
    v = np.zeros(d)
    v[:2] = 1/np.sqrt(d)
    for k in range(1, d//2):
        c, s = np.cos(theta[k]), np.sin(theta[k])
        u[2*k:2*k+2, 2*k:2*k+2] = [[c, -s], [s, c]]
        v[2*k] = np.sqrt(2/d)
    return u, v


def cases():
    for field, d, times in CASES:
        rng = np.random.default_rng(282250+d)
        real = field == 'real'
        period, v = periodic(d, real)
        q = len(times)
        rays = rotation(rng, d, real)[:, :q]
        random = rotation(rng, d, real)
        timed = np.column_stack([np.linalg.matrix_power(period, k)@v for k in times])
        weights = np.arange(q, 0, -1, dtype=float)
        weights /= weights.sum()
        for tag, u, launch in [('generic', random, rays), ('periodic', period, rays),
                               ('clock', period, timed)]:
            rho = (launch*weights)@dag(launch)
            check(dag(launch)@launch, np.eye(q))
            for seed in [282251, 282252]:
                r = rotation(np.random.default_rng(seed), d, real)
                yield tag, seed, r@u@dag(r), r@rho@dag(r)


def span(x):
    a, s, _ = np.linalg.svd(x, full_matrices=False)
    return a[:, s > EPS]


def round_one(u, rho):
    d = len(u)
    check(dag(u)@u, np.eye(d))
    check(np.trace(rho), 1)
    assert np.linalg.norm(u@rho@dag(u)-rho) > EPS
    w, v = np.linalg.eigh(rho)
    q = int(sum(w > EPS))
    assert w.min() > -EPS and min(np.diff(w[-q:])) > EPS
    launch = v[:, ::-1][:, :q]
    states = [launch]
    for _ in range(d):
        states.append(u@states[-1])
    states = np.stack(states)
    # Maximize equal-prior success on alternatives 0,1 subject to
    # zero probability of reading 1 on the entire blank subspace.
    x = states[1, :, :2]
    x = x-launch@(dag(launch)@x)
    gram = dag(x)@x
    a, b = np.diag(gram).real
    pos = .5*(b-a+np.sqrt(max(0, (a+b)**2-4*abs(gram[0, 1])**2)))
    one_step = (1+pos)/2
    def groups(k):
        return [np.column_stack([launch, states[1:k+1, :, 0].T])]+[
            states[1:k+1, :, j].T for j in range(1, q)]
    def leakage(k):
        g = groups(k)
        return float(max(np.max(abs(dag(g[i])@g[j]))
                         for i in range(q) for j in range(i)))
    # A first failure can never be fixed by a longer read window.
    k = 0
    while k < d and leakage(k+1) < EPS:
        k += 1
    assert k < d and q+(q-1)*k <= d
    row = dict(D=d, events=q, lifetime=k, perfect_three=k >= 3,
               binary_opt=round(float(one_step), 10),
               overlap=round(leakage(3), 10), failure_overlap=round(leakage(k+1), 10))
    if k < 3:
        return row, None
    g = list(map(span, groups(3)))
    read = [b@dag(b) for b in g[1:]]
    read.insert(0, np.eye(d)-sum(read))
    row['forced_ranks'] = [b.shape[1] for b in g]
    row['free'] = d-sum(row['forced_ranks'])
    for t in range(4):
        for j in range(q):
            expected = 0 if t == 0 else j
            check(read[expected]@states[t, :, j], states[t, :, j])
    # Fourth tick is not used to select the readout.
    projector = sum(b@dag(b) for b in g)
    check(projector@states[4], 0)
    return row, (states, read)


def round_two(u, inferred):
    states, read = inferred
    d = len(u)
    q = len(read)
    kick = np.eye(d)-2*read[1]
    check(dag(kick)@kick, np.eye(d))
    # The phase convention is shared by coherent preparation and readout.
    # Mixture results need no such convention.
    outcomes = []
    for time in [None, 0, 2]:
        x = states[0, :, :2].copy()
        launch = x @ np.ones(2)/np.sqrt(2)
        for t in range(d):
            if t == time:
                before = x
                x = kick@x
                for r in read:
                    check(dag(x)@r@x, dag(before)@r@before)
            x = u@x
        amplitudes = launch.conj()@x
        outcomes.append([round(float(abs(amplitudes.sum())**2/2), 10),
                         round(float(np.linalg.norm(amplitudes)**2/2), 10)])
    check(outcomes, np.array([[1,.5],[1,.5],[0,.5]]))
    fourth = [[round(float(np.linalg.norm(r@states[4, :, j])**2), 10)
               for r in read] for j in range(q)]
    check(fourth, np.eye(q)[np.zeros(q, dtype=int)])
    return dict(return_tests=outcomes, fourth=fourth)


def complete(indices, q, d):
    # A conditional completion of the already measured history subspaces.
    # Each (b,z) column contains the entire first-symbol space.
    m = d//(q*q)
    cells = {}
    for letter, start in enumerate(indices):
        cells[start] = (0, 0, 3+letter)
        for t, z in [(2, 0), (3, 1), (1, 2)]:
            cells[start+t] = (letter, letter, z)
    occupied = {v[1:] for v in cells.values()}
    unseen = sorted(set(product(range(q), range(m)))-occupied)
    s = next(j for j in range(d) if j not in cells)
    cells[s] = (1, 0, 0)
    left = sorted(set(product(range(q), range(q), range(m)))-set(cells.values()),
                  key=lambda item: (item[1:] in occupied, item[1:], item[0]))
    cells.update(zip([i for i in range(d) if i not in cells], left, strict=True))
    assert len(set(cells.values())) == d and cells[s+1][1:] in unseen
    labels = np.array([cells[j] for j in range(d)], int)
    return labels, s, unseen


def round_three(u, inferred):
    states, read = inferred
    q, d = len(read), len(u)
    orbit = states[:-1, :, 0].T
    check(dag(orbit)@orbit, np.eye(d))
    check(u@orbit, np.roll(orbit, -1, axis=1))
    indices = np.argmax(abs(dag(orbit)@states[0]), axis=0).tolist()
    for a, t in enumerate(indices):
        check(abs(np.vdot(orbit[:, t], states[0, :, a])), 1.)
    labels, s, unseen = complete(indices, q, d)
    m = d//q**2
    counts = [sum(b == j for b, _ in unseen) for j in range(q)]
    # Same first-symbol operation on the same physical space in every case.
    def exchange(a):
        return 1-a if a < 2 else a
    def swap(table):
        index = {tuple(cell): i for i, cell in enumerate(table)}
        return np.array([index[exchange(a),b,z] for a,b,z in table])
    action = swap(labels)
    check(action[action], np.arange(d))
    assert action[2] == s
    effect = []
    witnesses = []
    for symbol in range(q):
        table = labels.copy()
        old = tuple(labels[s+1, 1:])
        new = next(pair for pair in unseen if pair[0] == symbol)
        for k, (_, b, z) in enumerate(labels):
            if (b, z) == old:
                table[k, 1:] = new
            elif (b, z) == new:
                table[k, 1:] = old
        check(swap(table), action)
        for a, start in enumerate(indices):
            check(table[start, :2], 0)
            check(table[start+1:start+4, :2], a)
        check(table[action, 1:], table[:, 1:])
        check(table[action[2], :2], np.array([1, 0]))
        assert table[3, 1] == 0 and table[(action[2]+1)%d, 1] == symbol
        effect.append(int(symbol != 0))
        # At tick two the equal coherent launch gives sum |a,a,0>.
        # Remove global off-diagonals, preserving both one-record states.
        coherent = np.zeros((q,q,m), dtype=orbit.dtype)
        for j, t in enumerate(indices):
            coherent[tuple(table[t+2])] = np.vdot(orbit[:, t], states[0, :, j])/np.sqrt(q)
        for k in [0,1]:
            y = np.moveaxis(coherent, k, 0).reshape(q,-1)
            check(y@dag(y), np.eye(q)/q)
            check(np.sum(abs(y)**2, axis=1), np.ones(q)/q)
        # Check actual coherent vs dephased readout probabilities in
        # recovered orbit coordinates, with and without first-record flip.
        launch = states[2]@np.ones(q)/np.sqrt(q)
        amp = dag(orbit)@launch
        ko = abs(amp)**2
        data = []
        for op in [np.arange(d), action]:
            actual = dag(orbit)@u@(orbit@amp[op])
            mixture = np.roll(ko[op], 1)
            check(abs(actual)**2, mixture)
            probs = np.bincount(table[:, 1], weights=mixture, minlength=q)
            data.append(np.round(probs, 10).tolist())
        witnesses.append(dict(next_symbol=symbol, pulse_off_on=data))
    return dict(times=indices, free_columns=len(unseen), counts=counts,
                completion_count=str(factorial(len(unseen))), pulse_slot=s,
                effects=effect, knockout=witnesses,
                capacity=max(k for k in range(1, 6) if d//(q**k) >= q+3))


def main():
    assert __debug__
    rows = []
    for tag, seed, u, rho in cases():
        row, inferred = round_one(u, rho)
        row.update(field='real' if np.isrealobj(u) else 'complex', source=tag, seed=seed)
        if inferred:
            row['phase'] = round_two(u, inferred)
            row['joint'] = round_three(u, inferred)
        print(tag, seed, row['field'], len(u), row['lifetime'], row['binary_opt'],
              row.get('joint', {}).get('counts'), flush=True)
        rows.append(row)
    path = BASE/'emergence.json'
    data = json.dumps(rows, indent=1)+'\n'
    if '--verify' in sys.argv:
        assert path.read_text() == data
        print('Joint ledger reproduced')
    else:
        path.write_text(data)


if __name__ == '__main__':
    main()
