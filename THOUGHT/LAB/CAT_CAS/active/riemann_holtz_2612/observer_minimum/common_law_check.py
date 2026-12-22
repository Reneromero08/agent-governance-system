"""Exact cross-check by trace geometry, cosets and an absorbing error walk.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B common_law_check.py
"""
from itertools import product, combinations
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import json

assert __debug__
V = list(product(range(3), repeat=3))
E = list(product(range(3), repeat=2))


def dot(x, y):
    # Trace on 1,t,t^2,t^3,t^4 is 0,0,2,0,2 using t^3=t+1.
    a, b, c = x
    u, v, w = y
    return (2*(a*w+b*v+c*u+c*w)) % 3


def line(x):
    return min(x, tuple(-a % 3 for a in x))


def verify_dark(r, axes):
    # Z(r) restricts support. X(r) makes amplitudes constant on orbits.
    support = {x for x in V if dot(r, x) == 0}
    orbits = set()
    for x in support:
        orbit = frozenset(tuple((a+j*b) % 3 for a, b in zip(x, r)) for j in range(3))
        if orbit <= support:
            orbits.add(orbit)
    if not orbits:
        assert dot(r, r)
        return 0
    assert not dot(r, r) and len(orbits) == 3
    assert all(dot(r, u) != 0 for u in axes)
    rows = [(i,)+tuple(dot(x, u) for u in axes)
            for i, orbit in enumerate(orbits) for x in orbit]
    for i, j in combinations(range(4), 2):
        assert {(x[i], x[j]) for x in rows} == set(E)
    return len(orbits)


def kind(s):
    if len(set(s)) == 1:
        return 0  # scalar on the code
    if all(sum(x) % 3 == 0 for x in zip(*s)):
        return 1  # nontrivial logical displacement
    return 2 if len(set(s)) == 2 else 3


def verify_walk(verbose=True):
    bins = Counter()
    counts = {}
    for s in product(E, repeat=3):
        k = kind(s)
        bins[k] += 1
        if k < 2:
            continue
        # Each move replaces one label by any of the other eight.
        visits = Counter(kind(s[:i]+(x,)+s[i+1:]) for i in range(3) for x in E if x != s[i])
        v = tuple(visits[t] for t in range(4))
        assert v == counts.setdefault(k, v)
        assert sum(v) == 24 and v[0]+v[1] == 3
    a, b = counts[2], counts[3]
    # Probabilities of reaching a scalar before a nontrivial logical move.
    det = (24-a[2])*(24-b[3])-a[3]*b[2]
    h = F(a[0]*(24-b[3])+a[3]*b[0], det)
    k = F(b[0]*(24-a[2])+b[2]*a[0], det)
    assert 24*h == a[0]+a[2]*h+a[3]*k
    assert 24*k == b[0]+b[2]*h+b[3]*k
    # Replacement is the uniform mixture of nine local displacements.
    f = (1+8*h)/9
    t = (9*f-1)/8
    if verbose:
        print('729 labels:', sorted(bins.items()), 'moves:', counts, 'absorption:', h, k)
        print('Entanglement fidelity', f, 'contrast', t)
    return str(f), str(t), [a, b]


def main():
    cert = json.loads(Path(__file__).with_name('common_law.json').read_text())
    assert cert['seeds'] == [75231, 75232]
    lines = {line(v) for v in V if any(v)}
    axes = sorted(x for x in lines if dot(x, x) == 1)
    assert len(lines) == 13 and len(axes) == 3
    assert all(dot(x, y) == 0 for x, y in combinations(axes, 2))
    assert len({tuple(dot(x, u) for u in axes) for x in V}) == 27
    full = dict(rank=24, center=0, sectors=[3]*3, multiplicity=1,
                off_block_norm=0, status='independent')
    assert cert['constant'] == dict(full, stationary=1)
    fidelity, contrast, _ = verify_walk()
    expected = dict(single='I/3', pair_units=9, dephased='PPT',
                    unflagged_entanglement_fidelity=fidelity, retained_contrast=contrast)
    assert len(cert['cases']) == 14
    assert cert['cases'][0]['direction'] == '100'
    seen = set()
    wins = 0
    for record in cert['cases']:
        label = record['direction']
        assert label not in seen
        seen.add(label)
        if label == 'mean':
            assert record == dict(direction='mean', norm=None, stationary=1)
            continue
        r = tuple(map(int, label))
        assert r in lines
        n = dot(r, r)
        dim = verify_dark(r, axes)
        if not dim:
            assert record == dict(direction=label, norm=n, stationary=1)
            continue
        wins += 1
        assert record == dict(direction=label, norm=n, stationary=dim**2,
            raw=dict(rank=24, status='not adjoint closed'), record=dim,
            normalized=full, completion_rank=24*dim, zero_compression=True,
            loss=[expected]*3, depletion_bound=float(F(9, 128)))
    print('Exact orbit check:', wins, 'of', len(lines), 'directions. Ledger matched.')


if __name__ == '__main__':
    main()
