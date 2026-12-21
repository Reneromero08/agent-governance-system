"""Independent integer spectra, rational probabilities and pulse checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B foundations_check.py
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
import json
import numpy as np
from pathlib import Path

BASE = Path(__file__).parent


def exact_check(obs, row):
    n, q = row['n'], row['q']
    d = q**n
    assert obs['D'] == d
    assert obs['mixed_difference'] == -q
    # Direct finite action on ordered energy levels, no diagonalization.
    def move(k, stride):
        return k+stride if (k//stride)%q < q-1 else k-stride*(q-1)
    diag = lambda k: 1-2*int(k == 0)
    sign = lambda k: diag(k)*diag(move(k, 1))
    sq = sum((sign(move(k, q))-sign(k))**2 for k in range(d))
    assert abs(sq-obs['reflected_commutator']**2) < 1.e-7
    # In units of 1/(2D), weight a string by 1 plus D/q on constant strings.
    words = list(product(range(q), repeat=n))
    weights = [1+(d//q if len(set(x)) == 1 else 0) for x in words]
    assert sum(weights) == 2*d
    # The dephased and coherent states differ exactly at off-diagonal
    # pairs of different constant strings. Test every discarded set.
    assert row['matched'] == 2**n-2
    const = [x for x in words if len(set(x)) == 1]
    for mask in range(1, 2**n-1):
        for a, b in combinations(const, 2):
            assert any((mask >> j)&1 and a[j] != b[j] for j in range(n))
    target = [Fraction(1, 2)+Fraction(1, 2*d), Fraction(1, 2*q)+Fraction(1, 2*d)]
    assert target[0] > Fraction(1, q) >= target[1]
    np.testing.assert_allclose(row['fidelity'], list(map(float, target)), atol=1e-9, rtol=0)
    results = []
    for i, j in permutations(range(n), 2):
        mismatch = Fraction(sum(w for w, x in zip(weights, words) if x[i] != x[j]), 2*d)
        assert mismatch == Fraction(q-1, 2*q)
        for matrix in row['mismatch']:
            assert abs(matrix[i][j]-float(mismatch)) < 1e-9
        values = []
        for x in words:
            others = {x[k] for k in range(n) if k != i and k != j}
            weight = q*q+(d//q if len(others) == 1 else 0)
            values.append(weight if max(x[i], x[j]) <= 1 else 0)
        results.append(values+[0])
    results = np.array(results)
    np.testing.assert_allclose(results/(2*d), row['pulses'], atol=1e-9, rtol=0)
    spread = np.ptp(results, axis=0)
    assert row['unequal_pulses'] == np.count_nonzero(spread)
    assert abs(row['max_spread']-max(spread)/(2*d)) < 1e-9
    assert results.size == row['tests']
    # Independent polarization identity with the last observer as origin.
    for square in row['mismatch']:
        x = np.array(square)
        edges = (x[:-1, -1, None]+x[-1, None, :-1]-x[:-1, :-1])/2
        assert np.linalg.eigvalsh(edges).min() > 0


def main():
    assert __debug__
    data = json.loads((BASE/'foundations.json').read_text())
    records = data['conservation']
    assert len(records) == 54
    ladders = []
    for obs in records:
        d = obs['D']
        if obs['spectrum'] == 'irregular':
            energy = sorted(map(int, np.random.default_rng(70000+d).choice(
                10**9, size=d, replace=False)))
            gaps = Counter(y-x for x, y in combinations(energy, 2))
            assert max(gaps.values())**2 < d
            assert obs['status'] == 'additive split excluded by gaps'
        elif obs['spectrum'] == 'projector':
            assert obs['status'] == 'rank-one up to offset'
        else:
            assert obs['spectrum'] == 'ladder' and obs['status'] == 'additive candidate'
            ladders.append(obs)
    assert len(ladders) == 18
    for obs, row, dim in zip(ladders, data['conditional'], data['dimensions'], strict=True):
        assert all(row[k] == obs[k] == dim[k] for k in ['field', 'seed', 'n', 'q'])
        exact_check(obs, row)
        assert dim['ranks'] == [row['n']-1]*2
        assert dim['single'] == {('real',2):2, ('complex',2):3, ('complex',3):8}[
            row['field'], row['q']]
    assert [dict(x, seed=0) for x in data['conditional'][:9]] == [
        dict(x, seed=0) for x in data['conditional'][9:]]
    print('Exact gap, sign, partial-trace, witness, response and rank checks passed')
    print('Matched reductions', sum(r['matched'] for r in data['conditional']))
    print('Ordered pair and pulse settings per arm', sum(r['tests'] for r in data['conditional']))


if __name__ == '__main__':
    main()
