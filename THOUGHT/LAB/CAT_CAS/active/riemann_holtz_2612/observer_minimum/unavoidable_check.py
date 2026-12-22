"""Independent integer census and exact root-of-unity overlap checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B unavoidable_check.py
"""
from collections import Counter
from hashlib import sha256
from math import log2
from pathlib import Path
import json

assert __debug__
# Cyclotomic polynomials in ascending order.
PHI = {10: [1, -1, 1, -1, 1], 12: [1, 0, -1, 0, 1],
       14: [1, -1, 1, -1, 1, -1, 1]}


def overlap(d, rows, shift, predicted):
    # Does the normalized sum over this logical column equal predicted?
    p = [0]*d
    p[0] = -len(rows)*int(predicted)
    for j in rows:
        p[shift*j % d] += 1
    poly = PHI[d]
    while len(p) >= len(poly):
        lead = p[-1]
        for i, a in enumerate(reversed(poly), 1):
            p[-i] -= lead*a
        assert p.pop() == 0
    assert not any(p)


def check(row):
    d = row['d']
    m = d//2
    universe = set(range(d))
    families = sorted(tuple(i for i in universe if (mask >> i) & 1)
                      for mask in range(1 << d) if mask.bit_count() == m)
    hist, delayed = Counter(), Counter()
    sample = {}
    digest = sha256()
    for s in families:
        shifted = [{(a+b) % d for a in s} for b in range(d)]
        stabilizer = {b for b, t in enumerate(shifted) if t == set(s)}
        flips = {b for b, t in enumerate(shifted) if not t.intersection(s)}
        counts = [len(t.intersection(s)) for t in shifted]
        matrix = [[counts[(i-j) % d] for j in s] for i in s]
        profile = tuple(sorted(x for i, line in enumerate(matrix) for x in line[:i]))
        groups = sorted({tuple(sorted(shifted_group)) for shifted_group in
                         ({(i+b) % d for b in stabilizer} for i in s)})
        r = len(groups) if flips else 0
        hist[str(r)] += 1
        digest.update(bytes(s)+bytes([r])+bytes(profile))
        delta = {(i-j) % d for i in s for j in s}
        assert flips == universe-delta
        if not r:
            continue
        h = len(stabilizer)
        assert flips == set(range(r, d, 2*r))
        assert stabilizer == set(range(0, d, 2*r))
        # Disjoint column supports make the two off-diagonals zero.
        for bit in [0, 1]:
            sparse = range(bit*h, d, 2*h)
            dense = [j for j in universe if (j//h) % 2 == bit]
            assert len(sparse) == r and len(dense) == m
            for k in delta:
                overlap(d, sparse, k, k in stabilizer)
                overlap(d, dense, k, k == 0)
        sums = {(i+j) % d for i in s for j in s}
        delta2 = {(i-j) % d for i in sums for j in sums}
        assert (delta2 == universe) == (r > 1)
        if r == 1:
            assert delta2 == delta
        assert len(sums) in (d-h, d)
        delayed[r, len(sums)] += 1
        sample.setdefault((r, profile), dict(family=list(s), minimum=r,
                          difference_counts=matrix, entropy=round(log2(r), 8),
                          delayed_actions=len(sums), classes=list(map(list, groups))))
    assert row['membership'] == digest.hexdigest()
    assert row['histogram'] == hist and row['families'] == len(families)
    assert row['examples'] == list(sample.values())
    print(d, 'counts by (minimum, delayed actions)', sorted(delayed.items()))
    return len(families), hist['0'], hist['1']


if __name__ == '__main__':
    data = json.loads(Path(__file__).with_name('unavoidable.json').read_text())
    assert data['seeds'] == [79631, 79632]
    assert [x['d'] for x in data['census']] == list(PHI)
    totals = list(map(sum, zip(*(check(row) for row in data['census']))))
    assert totals == [4608, 4376, 6]
    print('Exact census, witness overlaps, delayed controls and examples passed.')
