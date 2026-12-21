"""Rational resource certificates and a small digital implementation check.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B preparation_check.py
"""
from fractions import Fraction as F
from itertools import combinations
import json
from math import ceil, factorial
from pathlib import Path

import numpy as np
from hierarchy import basis, check, swap
from preparation import SHOTS, TIMES, inputs

T, EPS = F(17, 10), F(1, 10)


def head_error(h, n):
    # K = 2**h. H_K <= 1 + log K < 1 + 0.694 h.
    x = F(3, 8)*T*(1+F(347, 500)*h)
    return 2*x**n/factorial(n)


def bounds():
    for depth in (1, 2, 4, 8, 16, 32, 64):
        h = 0
        while 6*T*T*2**depth > EPS**2*2**h:
            h += 1
        n = 1
        while head_error(h, n) > EPS/2:
            n += 1
        print('depth', depth, 'exact cap', 2**depth, 'approx cap', n+1, 'h', h)
    for k in (16, 32, 64, 128):
        h = 0
        while head_error(h+1, k-1) <= EPS/2:
            h += 1
        assert head_error(h, k-1) <= EPS/2
        kept = 2**h
        spread = max(k+1, 1+int(EPS**2*kept/(6*T*T)))
        # sqrt(6) < 49/20. Sufficient threshold for continuous action.
        action = int(EPS*kept/(8*F(49, 20)*T)) if kept*EPS**2 >= 24*T*T else 0
        print('k', k, 'h', h, 'spread >=', spread, 'depth >=', (spread-1).bit_length(),
              'action exceeds', action if action else 'no extra bound')
    # Previous example. Bound exp(2G) above and below with rational powers.
    for k in (1, 4, 8, 32, 64):
        groups = 2*max(1, 20*(k//2))
        prefix = 100*groups
        lo = int(prefix*(F(271828, 100000)**(2*groups)-1))
        hi = ceil((prefix+1)*F(271829, 100000)**(2*groups))-prefix
        length = 10000*hi
        width = prefix+2*length+4*groups*(k+1)+2
        work = groups+1+2*(length+1)
        prep = (prefix//2+1 + groups+2+8*groups**2 +
                3*length+4+16*length**2+7*hi +
                groups*k+5*groups*(k+1))
        spread = (9999*lo+2)//3
        print('005 k', k, 'N >= 10^', len(str(20000*lo))-1,
              'width incl work < 10^', len(str(width+work)),
              'depth >=', (spread-1).bit_length(), 'prep gates < 10^', len(str(prep)))


def matchings(n):
    sites = list(range(n))
    pairs = []
    for _ in range(n-1):
        layer = list(zip(sites[:n//2], sites[n//2:][::-1]))
        assert sorted(i for p in layer for i in p) == list(range(n))
        pairs.extend(tuple(sorted(p)) for p in layer)
        sites = [sites[0], sites[-1]]+sites[1:-1]
    assert sorted(pairs) == list(combinations(range(n), 2))
    return pairs


def digital(row):
    g = row['blocks']
    n, m = 4*g, 2*g-2
    pairs = matchings(n)
    if g > 2:
        return
    w, z = basis(n, n//2)
    a, _, _ = inputs(g)
    zi, zj = z[:, m], z[:, m+1]
    encoded = np.hstack([a.T*(1+1j*b*zi[:, None])/np.sqrt(2) for b in (1, -1)])
    lam = [1/(i+1) if i < m else 0 for i in range(n)]
    targets = np.array(row['plus_minus_u_v_fresh'])
    worst = 0
    for r, t in enumerate(TIMES):
        cost = row['costs'][r]
        steps, bits = cost['sweeps'], cost['precision_bits']
        sweep = np.eye(len(w), dtype=complex)
        if steps:
            for i, j in pairs:
                theta = t*(1+lam[i]+lam[j])/(2*steps)
                angle = round(theta*2**bits)*2**(-bits)
                sweep = np.cos(angle)*sweep-1j*np.sin(angle)*sweep[swap(z, w, i, j)]
        states = np.linalg.matrix_power(sweep, steps) @ encoded
        check(np.linalg.norm(states, axis=0), 1)
        plus, minus = np.split(zj @ abs(states)**2, 2)
        err = float(np.max(abs((plus-minus)/2-targets[r])))
        assert err <= .05
        worst = max(worst, err)
    print('rounded exchange N', n, 'max error', worst)


def main():
    assert __debug__
    data = json.loads(Path(__file__).with_name('preparation.json').read_text())
    assert SHOTS == data['shots'] and 2*np.exp(-SHOTS*.05**2/2) <= .05
    bounds()
    for row in data['rows']:
        digital(row)


if __name__ == '__main__':
    main()
