"""Independent lower bounds on response rank using integer derivatives.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B hierarchy_check.py
"""
from itertools import combinations
import json
from math import lcm
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

PRIME = 1000003


def rank(rows):
    # A nonzero minor over the prime field is nonzero over the rationals.
    pivots = {}
    for row in rows:
        x = row.ravel() % PRIME
        while np.any(x):
            j = np.flatnonzero(x)[0]
            if j not in pivots:
                pivots[j] = (x*pow(int(x[j]), -1, PRIME)) % PRIME
                break
            x = (x - x[j]*pivots[j]) % PRIME
    return len(pivots)


def pairings(sites):
    if not sites:
        yield ()
    for k in range(1, len(sites), 2):
        for left in pairings(sites[1:k]):
            for right in pairings(sites[k+1:]):
                yield ((sites[0], sites[k]),) + left + right


def lower_bounds(n, dimension, steps):
    # Independent balanced basis and unnormalized products of two-site singlets.
    bits = list(combinations(range(n), n//2))
    z = np.array([[-1 if i in occupied else 1 for i in range(n)] for occupied in bits],
                 dtype=np.int64)
    s = np.array([np.prod([(z[:, i]-z[:, j])//2 for i, j in p], axis=0)
                  for p in pairings(tuple(range(n)))]).T
    gram = s.T @ s
    assert rank(gram) == dimension == s.shape[1]
    bra = (s*z[:, -1, None]).T.copy()
    # 8 L H in the Z basis. A flip of unlike spins contributes twice
    # the corresponding ZZ coefficient in X X + Y Y + Z Z.
    scale = lcm(*range(1, n))
    diag = np.arange(len(z))
    for m in range(n-1):
        weights = [scale//(i+1) if i < m else 0 for i in range(n)]
        h = np.eye(len(z), dtype=np.int64)*(3*n*scale + 6*sum(weights))
        for i, j in combinations(range(n), 2):
            strength = 2*(scale+weights[i]+weights[j])
            h[diag, diag] += strength*z[:, i]*z[:, j]
            for row in np.flatnonzero(z[:, i] != z[:, j]):
                dest = tuple(sorted(set(bits[row]) ^ {i, j}))
                h[row, bits.index(dest)] += 2*strength
        assert not (h @ s).any()
        h = csr_matrix(h)
        y = s*z[:, -2, None]
        odd, even = [], []
        for p in range(2*steps):
            a = (bra @ y) % PRIME
            if p%2:
                x = a+a.T
                odd.append(x*gram[0, 0]-gram*x[0, 0])
            else:
                even.append(a-a.T)
            y = (h @ y) % PRIME
        yield rank(odd)+rank(even)


def tangent_test(m):
    # Additional proof check after the frozen panel. No change to the trials.
    from hierarchy import direction, exchange, basis, check
    n = 2*(m+2)
    h0, h = exchange(n, 0), exchange(n, m)
    _, z = basis(n, n//2)
    directions = [direction(m, k, h0) for k in range(m+1)]
    columns = np.column_stack([directions[0][0]]+[v for _, v, _ in directions])
    check(columns.conj().T @ columns, np.eye(m+2))
    y = z[:, m, None]*columns
    bra = (z[:, m+1, None]*columns).conj().T
    for p in range(1, m+2):
        y = h @ y
        a = bra @ y
        jac = -((-1j)**p*(a[0, 1:]+a[1:, 0])).imag
        k = p-1
        eta = directions[k][2]
        expected = 2*(-1)**(p//2)*(p+sum(.5/j for j in range(1, p)))/(3*2**k*eta)
        assert abs(jac[k]-expected) < 1e-7
        assert np.all(abs(jac[p:]) < 1e-7)
    print(m+1, 'independent directions in a single curve')


def main():
    assert __debug__
    assert all(PRIME % k for k in range(2, 1001))
    tangent_test(6)
    data = json.loads(Path(__file__).with_name('hierarchy.json').read_text())
    for block in data['fixed']:
        bounds = list(lower_bounds(block['n'], block['singlets'], block['spin_one_jz_zero']))
        expected = [row['ranks'][0] for row in block['curves']]
        print(block['n'], 'integer lower bounds', bounds, flush=True)
        assert bounds == expected, (bounds, expected)


if __name__ == '__main__':
    main()
