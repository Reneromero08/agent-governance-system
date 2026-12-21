"""A fixed marker as a path-comparison oracle.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B route.py --verify
"""
from itertools import product
import json
import sys

import numpy as np
from sympy import Matrix
from marked import BASE, graphs


def calibration(d):
    basis = np.eye(d, dtype=int)
    shifts = [np.zeros(d, int), *basis]
    if d == 2:
        shifts.extend(-basis)
    if d == 3:
        shifts.append(basis[0]+basis[1])
    n = 17**d
    xyz = np.array(np.unravel_index(np.arange(n), (17,)*d))
    y = np.empty((5, 2*n), np.int32)
    for j, v in enumerate(shifts):
        moved = np.ravel_multi_index((xyz+v[:, None]) % 17, (17,)*d)
        y[j, :n] = n+moved
        y[j, n+moved] = np.arange(n)
    return y


def flip(e):
    # Exchange two colors on the anchor cycle. A global renaming then
    # makes 01 the same physical placement in the two presentations.
    out = e.copy()
    x, j = 0, 0
    while True:
        out[[0, 1], x] = e[[1, 0], x]
        x, j = e[j, x], 1-j
        if x == 0:
            break
    out[[0, 1]] = out[[1, 0]]
    assert np.array_equal(np.sort(e, axis=0), np.sort(out, axis=0))
    assert out[1, out[0, 0]] == e[1, e[0, 0]]
    return out


def panels():
    for name, e, o, _ in graphs():
        yield name, e, o
    for d in range(2, 5):
        yield f'layer-{d}', calibration(d), 0
    yield 'recolored', flip(calibration(3)), 0


def words(p):
    return [w for k in range(6) for w in product(range(p), repeat=k)
            if all(a != b for a, b in zip(w, w[1:]))]


def contexts(p, rng):
    out = []
    for _ in range(16):
        w = [int(rng.integers(p))]
        for _ in range(11):
            a = int(rng.integers(p-1))
            w.append(a+(a >= w[-1]))
        out.append(w)
    return out


def anchor(e, o):
    assert all(np.array_equal(v[v], np.arange(len(v))) for v in e)
    m = e[1, e[0, o]]
    assert m != o and e[0, e[1, m]] == o
    return int(m)


def compare(e, m, routes, i, j, prefix=(), disabled=False):
    # Each SIMD lane is one serial experiment. Never read a station name
    # in the learner. Padding is an identity operation of zero duration.
    start = np.repeat(np.int32(m), len(i))
    pos = start.copy()
    for a in prefix:
        pos = e[a, pos]
    for col in routes.T:
        pos = e[col[i], pos]
    for col in routes.T[::-1]:
        pos = e[col[j], pos]
    for a in prefix[::-1]:
        pos = e[a, pos]
    hit = (pos == m) & (not disabled)
    # Retrace the full interrogation even on a hit.
    for a in prefix:
        pos = e[a, pos]
    for col in routes.T:
        pos = e[col[j], pos]
    for col in routes.T[::-1]:
        pos = e[col[i], pos]
    for a in prefix[::-1]:
        pos = e[a, pos]
    assert np.array_equal(pos, start)
    return hit


def observe(e, m, w, ctx):
    p = len(e)
    machine = np.vstack((e, np.arange(e.shape[1], dtype=np.int32)))
    words5 = np.array([list(u)+[p]*(5-len(u)) for u in w], np.int32)
    i, j = np.triu_indices(len(w), k=1)
    hits = np.empty(len(i), bool)
    for k in range(0, len(i), 65536):
        cut = slice(k, k+65536)
        hits[cut] = compare(machine, m, words5, i[cut], j[cut])
    t = np.array([u for u in w if len(u) == 3], np.int32)
    a, b = np.triu_indices(len(t), k=1)
    transfer = [compare(machine, m, t, a, b, c) for c in ctx]
    return hits, np.stack(transfer)


def signature(p, w):
    return np.array([sum((1 if j % 2 == 0 else -1)*int(x == a)
                         for j, x in enumerate(u)) for u in w for a in range(p)],
                    dtype=np.int64).reshape(len(w), p)


def fit(p, train, replies):
    # Only training routes and answers. Infer a rational quotient.
    x = signature(p, train)
    a, b = np.triu_indices(len(train), k=1)
    delta = x[a[replies]]-x[b[replies]]
    good = delta.sum(axis=1) == 0
    rows = sorted(set(map(tuple, delta[good].tolist()))-{(0,)*p})
    basis = Matrix(rows or [[0]*p]).nullspace()
    transform = []
    for col in basis:
        scale = int(np.lcm.reduce([int(v.q) for v in col]))
        transform.append([int(scale*v) for v in col])
    return len(basis)-1, np.array(transform, np.int64).T, int(sum(~good)), len(rows)


def errors(truth, pred):
    return dict(n=int(truth.size), hits=int(truth.sum()), fp=int((pred & ~truth).sum()),
                fn=int((~pred & truth).sum()))


def groups(n, a, b, equal):
    labels = np.arange(n)
    np.minimum.at(labels, b[equal], a[equal])
    assert np.array_equal(labels[a] == labels[b], equal)
    return labels


def scan(w, labels):
    # Compare to first representatives in order, stopping at first match.
    reps = {}
    n = hops = 0
    for j, k in enumerate(labels):
        for i in reps.values():
            n += 1
            hops += 2*(len(w[i])+len(w[j]))
            if labels[i] == k:
                break
        reps.setdefault(k, j)
    return [n, hops+4]


def decode(p, w, hit, transfer):
    a, b = np.triu_indices(len(w), k=1)
    size = np.array(list(map(len, w)))
    train = size[b] <= 3
    small = [u for u in w if len(u) <= 3]
    d, trans, bad, nr = fit(p, small, hit[train])
    x = signature(p, w)
    z = np.column_stack((size % 2, x @ trans))
    _, ids = np.unique(z, axis=0, return_inverse=True)
    pred = ids[a] == ids[b]
    t = ids[size == 3]
    i, j = np.triu_indices(len(t), k=1)
    after = np.broadcast_to(t[i] == t[j], transfer.shape)
    labels = groups(len(w), a, b, hit)
    actual = [int(sum((labels == np.arange(len(w))) & (size <= r))) for r in range(6)]
    expected = [len(set(ids[size <= r])) for r in range(6)]
    # Swapping two adjacent two-step blocks. Count each nontrivial pair once.
    index = {u: i for i, u in enumerate(w)}
    swap = [(j, index[v]) for j, u in enumerate(w) if len(u) == 4
            and (v := u[2:]+u[:2]) in index and u < v]
    swaps = sum(int(labels[i] == labels[j]) for i, j in swap)
    costs = dict(root_pairs=len(a), transfer_pairs=int(transfer.size),
                 hops=4+int(2*(len(w)-1)*size.sum())+60*int(transfer.size),
                 representatives=scan(w, labels), train_pairs=int(train.sum()),
                 train_hops=4+2*(len(small)-1)*sum(map(len, small)))
    scores = [errors(hit[train], pred[train]), errors(hit[~train], pred[~train]),
              errors(transfer, after)]
    return dict(d=d, transform=trans.tolist(), parity_errors=bad, relations=nr,
                matches=all(s['fp']+s['fn'] == 0 for s in scores) and actual == expected,
                balls=actual, predicted=expected, scores=scores, cost=costs,
                swaps=[swaps, len(swap)], classes=labels.tolist(),
                transfer=[np.flatnonzero(v).tolist() for v in transfer])


def main():
    assert __debug__
    rng = np.random.default_rng(282120)
    data = []
    for name, e, o in panels():
        m = anchor(e, o)
        w, ctx = words(len(e)), contexts(len(e), rng)
        result = decode(len(e), w, *observe(e, m, w, ctx))
        result.update(name=name, p=len(e), contexts=ctx)
        print(name, result['d'], result['matches'], result['balls'], result['predicted'][-1],
              result['swaps'], [(s['fp'], s['fn']) for s in result['scores']], flush=True)
        data.append(result)
    out = BASE/'route.json'
    encoded = json.dumps(data, separators=(',', ':'))+'\n'
    if '--verify' in sys.argv:
        assert out.read_text() == encoded
        print('Route records reproduced')
    else:
        out.write_text(encoded)


if __name__ == '__main__':
    main()
