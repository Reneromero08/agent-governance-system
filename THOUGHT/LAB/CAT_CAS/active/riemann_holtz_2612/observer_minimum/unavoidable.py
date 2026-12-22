"""Unlabeled disturbances, necessary syndromes and spatial ambiguity.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B unavoidable.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from math import comb, log2
import json
import sys
import numpy as np
from emergence import BASE, rotation, EPS

assert __debug__ and EPS == 1.e-8
SEEDS = (79631, 79632)
SIZES = (10, 12, 14)


def adj(x):
    return x.conj().swapaxes(-1, -2)


def check(x, y):
    assert np.max(abs(x-y)) < EPS


def law(d, seed):
    rng = np.random.default_rng(seed+d)
    frame = rotation(rng, d, False)
    phase = np.exp(2j*np.pi*np.outer(np.arange(d)+np.sqrt(2)/10, np.arange(d))/d)
    ops = (frame*phase[:, None, :]) @ adj(frame)
    check(adj(ops) @ ops, np.eye(d))
    assert max(abs(np.trace(ops, axis1=1, axis2=2))) < d-EPS
    return rng, ops


def differences(events):
    m, d, _ = events.shape
    ratios = (adj(events)[:, None] @ events).reshape(-1, d, d)
    # Distinct relative operators here are orthogonal for the trace.
    flat = ratios.reshape(m*m, -1)
    overlaps = flat.conj() @ flat.T/d
    equal = abs(overlaps-1) < EPS
    check(overlaps, equal.astype(float))
    counts = equal.sum(1)
    indices = np.flatnonzero(np.argmax(equal, axis=1) == np.arange(m*m))
    return d-len(indices), ratios[indices], counts.reshape(m, m)


def generator(ratios, order):
    # Use an intrinsic element of maximal cyclic order. No field or
    # residue labels enter. Eigenvectors within a degeneracy are arbitrary.
    for x in ratios:
        a = np.exp(.113j)*x
        _, u = np.linalg.eigh(a+adj(a))
        values = np.diag(adj(u) @ x @ u)
        ix = np.rint(np.angle(values)*order/(2*np.pi)).astype(int) % order
        if len(set(ix)) == order:
            check(adj(u) @ x @ u, np.diag(np.exp(2j*np.pi*ix/order)))
            return u[:, np.argsort(ix)]
    raise AssertionError('no generator')


def codes(events, h, ratios):
    m, d, _ = events.shape
    if h == m:
        z = generator(ratios, m)
        yield z[:, :2]
        yield z @ (np.tile(np.eye(2), (m, 1))/np.sqrt(m))
        return
    z = generator(ratios, d)
    # Alternating logical rows on the supported eigenphases.
    sparse = np.zeros((d, 2))
    sparse[::h] = np.tile(np.eye(2), (m//h, 1))/np.sqrt(m//h)
    yield z @ sparse
    yield z @ (np.eye(2)[(np.arange(d)//h) % 2]/np.sqrt(m))


def recovery(events, b, target):
    # One trace-preserving map per family. Every Kraus operator is
    # applied in a sum, with no event label or external outcome input.
    m, d, _ = events.shape
    check(adj(b) @ b, np.eye(2))
    v = events @ b
    pairs = adj(v)[:, None] @ v
    g = np.trace(pairs, axis1=2, axis2=3)/2
    check(pairs, g[:, :, None, None]*np.eye(2))
    check(np.diag(g), np.ones(m))
    check(abs(g), (abs(g) > EPS).astype(float))
    eig = np.linalg.eigvalsh(g/m)
    check(eig, np.r_[np.zeros(m-target), np.ones(target)/target])
    reps = np.flatnonzero(np.argmax(abs(g), axis=1) == np.arange(m)) if target == m else (
        np.flatnonzero(np.argmax(abs(g) > .5, axis=1) == np.arange(m)))
    assert len(reps) == target
    paths = v[reps]
    missing = np.eye(d)-(paths @ adj(paths)).sum(0)
    kraus = np.concatenate((b @ adj(paths), missing[None]))
    check((adj(kraus) @ kraus).sum(0), np.eye(d))
    maps = kraus[:, None] @ v
    scalars = np.trace(adj(b) @ maps, axis1=2, axis2=3)/2
    check(maps, scalars[:, :, None, None]*b)
    check(adj(scalars) @ scalars, g)
    # All four matrix units. The scalar identity above covers cross-event coherences.
    units = np.eye(4).reshape(4, 2, 2)
    code_units = b @ units @ adj(b)
    out = np.einsum('aeix,nxy,aeky->enik', maps, units, maps.conj(), optimize=True)
    check(out, code_units)
    # Every ordered pair with the same response in between.
    inner = adj(b) @ out @ b
    check(b @ inner @ adj(b), out)
    again = np.einsum('afix,enxy,afjy->efnij', maps, inner, maps.conj(), optimize=True)
    check(again, code_units)
    dist = 1-abs(g)**2
    centering = np.eye(m)-np.ones((m, m))/m
    rank = np.linalg.matrix_rank(centering @ dist @ centering, tol=EPS)
    assert rank == target-1
    return dist > .5


def weight_signature(counts):
    m = len(counts)
    return tuple(sorted(int(x) for x in counts[np.triu_indices(m, k=1)]))


def audit(d, seed):
    rng, all_events = law(d, seed)
    m = d//2
    histogram = Counter()
    examples = {}
    digest = sha256()
    for family in combinations(range(d), m):
        order = rng.permutation(m)
        events = all_events[np.array(family)[order]]
        h, ratios, counts = differences(events)
        minimum = m//h if h else 0
        signature = weight_signature(counts)
        histogram[minimum] += 1
        digest.update(bytes(family)+bytes([minimum])+bytes(signature))
        if not h:
            continue
        assert m % h == 0
        small, large = codes(events, h, ratios)
        delta = recovery(events, small, minimum)
        check(delta.astype(float), (counts < m).astype(float))
        all_distinct = recovery(events, large, m)
        assert np.array_equal(all_distinct, ~np.eye(m, dtype=bool))
        twice = events[:, None] @ events
        # Inner product with one pair product labels each delayed change.
        pair = twice.reshape(m*m, -1)
        same = abs(pair.conj() @ pair.T/d-1) < EPS
        n2 = int(np.count_nonzero(np.argmax(same, axis=1) == np.arange(m*m)))
        assert n2 in (d-h, d)
        if minimum == 1:
            recovery(twice.reshape(m*m, d, d), small, 1)
        assert (n2 > m) == (minimum > 1)
        key = (minimum, signature)
        if key not in examples:
            reorder = np.argsort(order)
            matrix = counts[reorder][:, reorder]
            examples[key] = dict(family=family, minimum=minimum, difference_counts=matrix.tolist(),
                                 entropy=round(log2(minimum), 8), delayed_actions=n2,
                                 classes=[[family[j] for j in range(m) if matrix[i, j] == m]
                                          for i in range(m) if m not in matrix[i, :i]])
    assert sum(histogram.values()) == comb(d, m)
    return dict(d=d, families=sum(histogram.values()),
                histogram={str(k): v for k, v in sorted(histogram.items())},
                membership=digest.hexdigest(), examples=list(examples.values()))


def main():
    runs = []
    for seed in SEEDS:
        rows = []
        for d in SIZES:
            result = audit(d, seed)
            print(seed, d, result['histogram'], len(result['examples']), flush=True)
            rows.append(result)
        runs.append(rows)
    assert runs[0] == runs[1]
    data = json.dumps(dict(seeds=SEEDS, census=runs[0]), indent=2)+'\n'
    path = BASE/'unavoidable.json'
    if sys.argv[1:] == ['--verify']:
        assert path.read_text() == data
    elif sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(data)
    else:
        raise SystemExit('Use --verify')
    print('Both orientations and all recovery checks matched.')


if __name__ == '__main__':
    main()
