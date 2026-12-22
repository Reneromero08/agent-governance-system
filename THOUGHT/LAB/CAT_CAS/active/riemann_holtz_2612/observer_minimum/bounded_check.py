"""Independent checks without NumPy, circuit code or numerical optimization.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bounded_check.py
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import isqrt
import json
from pathlib import Path

assert __debug__
SCALE = 10**22
DELTA = F(1, 10**10)


def root(x):
    k = isqrt((x.numerator*SCALE**2)//x.denominator)
    lo, hi = F(k, SCALE), F(k+1, SCALE)
    assert lo*lo <= x < hi*hi
    return lo, hi


def check(actual, ideal):
    assert abs(F(str(actual))-ideal) <= F(1, 10**12), (actual, ideal)


def lower(n, b):
    # Rational intervals, rounding in the unfavorable direction.
    p = F(b, n)-DELTA
    e = n*DELTA
    max_weight = (p+e)/(1-e)
    assert 0 < p < max_weight < 1
    width = root(F(n-4, 4*n*(n-1)))[0]
    align = root(e/p)[1]+root(1/(1-e))[1]-1
    small, big = (1/max_weight-1)**2, (1/p-1)**2
    gap = ((1+width)*small-big)/2-4*align
    assert gap > F(5, 10000)
    return gap


def verify(row, n, seed):
    b = n-2
    prob = F(b, n)
    assert (row['n'], row['seed'], row['capacity']) == (n, seed, b)
    check(row['fidelity'], prob)
    check(row['threshold'], prob-DELTA)
    check(row['fixed'], F(1, n))
    check(row['lower_bound'], lower(n, b))
    # Relative errors have trace zero for any two different Walsh rows.
    lab = row['labels']
    assert sorted(lab) == list(range(n))
    for i, j in product(lab, repeat=2):
        signs = [(-1)**(((i ^ j) & x).bit_count()) for x in range(16)]
        assert sum(signs) == 16*(i == j)
    assert set(row['trials']) == {'one_basis', 'two_bases', 'reassigned'}
    for name, trial in row['trials'].items():
        ids = list(range(n))
        if name == 'reassigned':
            ids[1], ids[2] = 2, 1
        d = trial['distances']
        assert len(d) == n and all(len(r) == n for r in d)
        freq = Counter()
        for i, x in enumerate(ids):
            total = 0
            for j, y in enumerate(ids):
                different = name == 'two_bases' and (x < n//2) != (y < n//2)
                h = F(1, 2) if different else F(x % 2 == y % 2)
                # Off-diagonal normalized squared overlap of the complement.
                overlap = F(1) if x == y else F(4, b*b)*h
                total += prob*overlap
                check(d[i][j], root(1-overlap)[0])
                if i < j:
                    freq[d[i][j]] += 1
            assert total == 1
        for i, j, k in product(range(n), repeat=3):
            assert d[i][k] <= d[i][j]+d[j][k]+1e-12
        assert trial['bins'] == [list(pair) for pair in sorted(freq.items())]
        if name == 'one_basis':
            check(row['keyed_distance'], sum(F(str(k))*v for k, v in freq.items())/sum(freq.values()))
        assert len(freq) == (3 if name == 'two_bases' else 2)
    pairs = n*(n-1)//2
    assert row['dephased'] == [[0, pairs]]
    check(row['classical_score'], prob)
    check(row['matched_separable'], (16*prob+1)/17)
    assert len(row['relaxed']) == 1 and row['relaxed'][0][1] == pairs
    check(row['relaxed'][0][0], prob-(1-prob)/(n-1))
    print(n, 'certified spread above', int(lower(n, b)*10**8)/10**8, 'all pair and control checks passed')


if __name__ == '__main__':
    ledger = json.loads(Path(__file__).with_name('bounded_records.json').read_text())
    assert len(ledger) == 3
    for j, size in enumerate((8, 12, 16)):
        verify(ledger[j], size, 81591+j)
