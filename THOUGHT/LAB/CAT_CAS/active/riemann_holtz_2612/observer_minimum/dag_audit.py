"""Cross-check the frozen census without importing either solver.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_live_dag
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error dag_audit.py
"""
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

if not __debug__:
    raise RuntimeError("require assertions")
R = json.loads(Path(__file__).with_name("dag_receipt.json").read_text())
GEN = (((1, 2, 3, 4, 0), (1, 0, 2, 3, 4)),
       ((1, 2, 0, 3, 4), (0, 2, 3, 4, 1)))


def plain(x):
    p = tuple(range(5))
    a = list(x)
    w = len(a)
    flips = 0
    # A bad selector accumulates the odd offsets of each PRE-update word.
    # Initialization and final repair telescope against the two end terms.
    drift = [0]*w
    for r in range(w):
        side = r % 2
        for col in range(w):
            i = w-1-col if side else col
            start = i - i%3
            if sum(a[start:start+3]) % 2:
                for j in range(start, min(w, start+3)):
                    drift[j] ^= a[j]
            p = tuple(p[j] for j in GEN[side][a[i]])
            if side:
                flip = p[2] == 4 or (p[4] > p[3] and p[1] != 1)
            else:
                flip = p[3] == 0 or (p[0] > p[1] and p[2] != 2)
            a[i] ^= flip
            flips += flip
    return p, tuple(a), flips, any(drift)


def offset(x):
    groups = [x[i:i+3] for i in range(0, len(x), 3)]
    return [v if sum(v) % 2 else (0,)*len(v) for v in groups]


def audit_sharing():
    n = changes = fixed = omit = gates = 0
    for w in range(1, 7):
        for x in product(range(2), repeat=w):
            _, out, flips, damage = plain(x)
            n += 2**w
            gates += w*w*2**w
            changes += flips*2**w
            fixed += damage*2**w
            omit += any(map(any, offset(out)))*2**w
    assert R['small'] == dict(cases=n, gates=gates, restored=n,
                              switches=changes, dirty_changes_inside=changes,
                              fixed_failed_repair=fixed, omit_failed_repair=omit,
                              fixed_wrong_answer=0, omit_wrong_answer=0)
    rng = Random(22122027)
    for row in R['core']['holdouts']:
        w = row['w']
        total = 0
        for _ in range(4):
            total += plain(tuple(rng.randrange(2) for _ in range(w)))[2]
            for _ in range(w):
                rng.randrange(2)
        assert total == row['switches'] == row['dirty_changes_inside']
        # Propagate final control demand backwards along both incoming edges.
        vertical = [0]*w
        h, count = 1, 0
        for r in reversed(range(w)):
            for i in range(w) if r%2 else reversed(range(w)):
                h += vertical[i]
                vertical[i] = h
                count += h
        assert count == row['final_q_tree']


def audit_late():
    for row in R['late']:
        space = {0}
        for v in row['rows']:
            space |= {y ^ v for y in space}
        assert len(space) == 2**row['k']
        assert min(y.bit_count() for y in space if y) == row['min_weight'] > row['k']
        assert row['cut_lower_if_certified'] == 3*row['k']
    for row in R['core']['single']:
        w, k = row['w'], row['k']
        # Bitsets of inputs per output and per coordinate, no bucket counters.
        classes = Counter()
        ones = [0]*w
        for j, x in enumerate(product(range(2), repeat=w)):
            p, tape, _, _ = plain(x)
            classes[p, tape[:k-1]] |= 1 << j
            for i, b in enumerate(x):
                ones[i] |= b << j
        def size(places):
            cells = [(1 << (1 << w))-1]
            for i in places:
                cells = [part for c in cells for part in (c & ones[i], c & ~ones[i])]
            return sum(max((cell & v).bit_count() for v in classes.values())
                       for cell in cells)
        best = max(map(size, combinations(range(w), k)))
        assert best == size(row['actual']['probe_set']) == row['actual']['max_class']
        assert ((2**w-1)//best).bit_length() == row['actual']['clean_lower']


if __name__ == '__main__':
    audit_sharing()
    audit_late()
    print("PASS independent permutation, fault counts, demand, row spans and cut bounds")
