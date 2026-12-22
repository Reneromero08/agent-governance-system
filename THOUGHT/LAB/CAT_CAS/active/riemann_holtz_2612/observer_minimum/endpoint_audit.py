"""Independent finite census and replay from the permutation definitions.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: folded_endpoint
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error endpoint_audit.py
"""
from collections import Counter
from itertools import groupby, permutations
import json
from pathlib import Path
from random import Random

if not __debug__:
    raise RuntimeError('require assertions')
R = json.loads(Path(__file__).with_name('endpoint_receipt.json').read_text())
P = list(permutations(range(5)))
E = P[0]
G = (((1, 2, 3, 4, 0), (1, 0, 2, 3, 4)),
     ((1, 2, 0, 3, 4), (0, 2, 3, 4, 1)))


def step(p, b, side):
    q = tuple(p[i] for i in G[side][b])
    if side:
        bit = b ^ (q[2] == 4 or (q[4] > q[3] and q[1] != 1))
    else:
        bit = b ^ (q[3] == 0 or (q[0] > q[1] and q[2] != 2))
    return q, bit


# Index the right sweep by its exiting head and incoming bit.
# This avoids the candidate's inverse lookup and predicate inversion.
RIGHT = {(step(q, b, 1)[0], b): (q, step(q, b, 1)[1]) for q in P for b in (0, 1)}
assert len(RIGHT) == 240


def advance(u, x):
    heads = []
    b = x
    for a, d in zip(u[::2], u[1::2]):
        l, v = step(a, b, 0)
        r, b = RIGHT[d, v]
        heads.extend([l, r])
    return tuple(heads), b


def census():
    for k, rec in enumerate(R['certificates']['folded'], 1):
        layer = Counter([(E, E)] if k == 1 else [(E, z, z, E) for z in P])
        reached = set()
        for w in range(128):
            reached.update(layer)
            new = Counter()
            for old, paths in layer.items():
                for x in (0, 1):
                    u, y = advance(old, x)
                    if x == y:
                        new[u] += paths
            assert rec['returns'][w] == sum(n for u, n in new.items() if u[::2] == u[1::2])
            assert rec['before_turn_test'][w] == sum(new.values())
            assert rec['layer_sizes'][w] == len(new)
            layer = new
        assert len(reached) == rec['states']
        if k == 1:
            assert all(u == (E, E) or u[0] != u[1] for u in reached)
            for u in reached:
                for x in (0, 1):
                    v, y = advance(u, x)
                    if x == y:
                        assert v in reached and v != (E, E)


def costs(x):
    w = len(x)
    a = list(x)
    p = E
    stats = Counter()
    turns = []
    for r in range(w):
        side = r%2
        direction = a[::-1] if side else a
        new = []
        for bit, group in groupby(direction):
            seen = set()
            phases = Counter()
            initial = p
            stats['runs'] += 1
            for b in group:
                p, out = step(p, b, side)
                new.append(out)
                if p not in seen:
                    stats['run_only_predicates'] += 1
                    stats['run_only_products'] += p != initial
                seen.add(p)
                phases[p] += 1
            stats['dirty_writes'] += 2*sum(n > 1 for n in phases.values())
            stats['broadcast_cells'] += sum(n for n in phases.values() if n > 1)
        a = new[::-1] if side else new
        if r < 4:
            turns.append((p, tuple(a)))
    return stats, turns, (p, tuple(a))


def audit():
    for rec in R['certificates']['witnesses']:
        x = tuple(map(int, rec['word']))
        _, turns, answer = costs(x)
        assert turns[3] == (E, x) and turns[1] != (E, x)
        assert answer == ((E, x) if len(x)%4 == 0 else turns[1])
        for guess, seed in zip(rec['checks']+[rec['direct']], (0, 1, 0)):
            assert P[guess['z']] == turns[1][0]
            probes = 0
            for trial in range(120):
                z = P[trial ^ seed]
                u = (E, z, z, E)
                for b in x:
                    probes += 1
                    u, y = advance(u, b)
                    if y != b:
                        break
                else:
                    if u[::2] == u[1::2]:
                        break
            assert (trial+1, probes) == (guess['trials'], guess['probes'])
    rng = Random(22124303)
    for row in R['transfer']:
        w, label = row['w'], row['case']
        if isinstance(label, int):
            x = tuple(rng.randrange(2) for _ in range(w))
        else:
            x = {'zero': (0,)*w, 'one': (1,)*w, 'alternating': (0, 1)*(w//2)}[label]
        stats, _, _ = costs(x)
        for key, value in stats.items():
            assert row[key] == value
        u = (E, E)
        for i, b in enumerate(x, 1):
            u, y = advance(u, b)
            if y != b:
                break
        assert row['source'] == w+i
        assert row['predicates'] == stats['run_only_predicates']+2*i
        assert row['products'] == stats['run_only_products']+2*i-(b != y)


if __name__ == '__main__':
    census()
    audit()
    print("PASS independent closure, all 256 counts, witness searches and 55 cost traces")
