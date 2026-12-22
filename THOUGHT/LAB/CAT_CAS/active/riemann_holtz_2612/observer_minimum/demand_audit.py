"""Cross-check demand receipts using scalar permutations and full traces.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: demand_jumps
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error demand_audit.py
"""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from random import Random
from endpoint_audit import E, step, RIGHT

if not __debug__:
    raise RuntimeError('require assertions')
R = json.loads(Path(__file__).with_name('demand_receipt.json').read_text())


def simulate(x, k, t):
    w = len(x)
    q, tape = E, list(x)
    events = []
    turns = [(q, x)]
    for r in range(t):
        for i in range(w) if r%2 == 0 else reversed(range(w)):
            if i < w-w%k and i%k == (k-1 if r%2 else 0):
                start = i-i%k
                events.append((q, r%2, tuple(tape[start:start+k])))
            q, tape[i] = step(q, tape[i], r%2)
        if r%2:
            turns.append((q, tuple(tape)))
    return turns, len(set(events)), len(events)-len(set(events))


def fold_price(x, middle):
    right, y = middle
    left = E
    for j, bit in enumerate(x):
        left, mid = step(left, bit, 0)
        right, written = RIGHT[right, mid]
        if written != y[j]:
            return j+1, 2*j+1, False
    return len(x), 2*len(x), left == right


def check_small():
    for row, whole in zip(R['small'], R['whole']['original']):
        w = row['w']
        assert w == whole['w'] and w in (6, 8, 10, 12)
        totals = Counter()
        for x in product(range(2), repeat=w):
            turns, misses, hits = simulate(x, 2, w)
            assert len(set(turns[:-1])) == w//2
            assert turns[1] != turns[-2]
            probes, _, accepted = fold_price(x, turns[-2])
            assert not accepted
            totals.update(hits=hits, misses=misses, hit_tests=int(hits > 0),
                          changed=turns[1][1][0]+1-turns[-2][1][0],
                          fold_reads=w+2*probes, generated=2*misses)
        assert all(row[k] == v for k, v in totals.items())
        assert row['restored'] == row['seeded'] == 2 << w
        assert whole['leaves'] == whole['cases']*(w//2)
        assert whole['nodes'] == whole['requests'] == whole['cases']*(w-2)
        assert row['repair_damaged'] == row['changed']
    assert [r['escape'] for r in R['witnesses']] == [0, 1, 0, 1]


def check_large():
    rng = Random(22131428)
    for row in R['held']:
        w, label, k = row['w'], row['case'], row['k']
        assert k == {8: 2, 16: 2, 32: 3, 64: 3, 128: 4}[w]
        if isinstance(label, int):
            v = rng.getrandbits(w)
            x = tuple(v >> j & 1 for j in range(w))
        else:
            x = {'zero': (0,)*w, 'one': (1,)*w, 'alternating': (0, 1)*(w//2)}[label]
        turns, misses, hits = simulate(x, k, w)
        assert row['hits'] == hits and row['misses'] == misses
        base = w*w-hits*k
        assert base == row['matched'] == k*misses + w*(w%k)
        assert row['eager'] == sum(240 << j for j in range(1, k+1))+w*(w%k)
        for seed, sub in enumerate(row['seeded']):
            middle = turns[-2] if seed else turns[1]
            probes, products, same = fold_price(x, middle)
            assert same == (middle == turns[1])
            checks = 2 if seed and not same else 1
            assert sub['probes'] == probes*checks
            assert sub['products'] == base+products*checks
            assert sub['predicates'] == base+2*probes*checks
            assert sub['changed'] == int(not sub['escape'] and middle[1][0] != seed)


if __name__ == '__main__':
    check_small()
    check_large()
    print('PASS scalar orbit uniqueness, block reuse, tail and fold counts')
