"""Independent endpoint, graph growth, relabeling and accounting checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B route_check.py
"""
from collections import deque
from itertools import combinations
from math import log2
import json
import sys

import numpy as np
from route import BASE, panels, words, anchor, observe, compare


def balls(e, source):
    visited = bytearray(e.shape[1])
    visited[source] = 1
    queue = deque([source])
    count = 1
    sizes = [1]
    for _ in range(32):
        for _ in range(len(queue)):
            site = queue.popleft()
            for j in range(len(e)):
                x = int(e[j, site])
                if not visited[x]:
                    visited[x] = 1
                    queue.append(x)
                    count += 1
        sizes.append(count)
    return sizes


def direct(e, source, w):
    # Validation only. Read true endpoints without reverse travel.
    labs = {}
    answer = []
    for i, u in enumerate(w):
        x = source
        for a in u:
            x = e[a, x]
        answer.append(labs.setdefault(x, i))
    return np.array(answer)


def verify(row, e, o, rng):
    p = len(e)
    m = anchor(e, o)
    w = words(p)
    short = [x for x in w if len(x) == 3]
    labels = direct(e, m, w)
    assert row['classes'] == labels.tolist()
    a, b = np.triu_indices(len(w), 1)
    i, j = np.triu_indices(len(short), 1)
    perm = rng.permutation(e.shape[1])
    moved = np.empty_like(e)
    moved[:, perm] = perm[e]
    hits, transfer = observe(moved, anchor(moved, perm[o]), w, row['contexts'])
    assert np.array_equal(labels[a] == labels[b], hits)
    for c, gold, bits in zip(row['contexts'], row['transfer'], transfer, strict=True):
        tags = direct(e, m, [c+list(u) for u in short])
        assert np.array_equal(tags[i] == tags[j], bits)
        assert np.flatnonzero(bits).tolist() == gold
    # Sensor-off test and guaranteed positive on identical routes.
    test = np.array(short)
    both = np.arange(len(short))
    assert compare(e, m, test, both, both).all()
    assert not compare(e, m, test, both, both, disabled=True).any()
    assert not compare(e, m, test, i, j, disabled=True).any()
    lengths = np.array(list(map(len, w)))
    n = len(w)
    total = int(4+sum(2*(len(x)+len(y)) for x, y in combinations(w, 2))
                +sum(4*(len(c)+3)*len(i) for c in row['contexts']))
    cost = row['cost']
    assert total == cost['hops']
    assert cost['root_pairs'] == len(a) and cost['transfer_pairs'] == transfer.size
    # A streaming oracle need only retain the first word per class.
    reps = np.flatnonzero(labels == np.arange(n))
    comparisons = np.searchsorted(reps, labels, side='right')-(labels == np.arange(n))
    lengthsums = np.r_[0, lengths[reps].cumsum()]
    rep_hops = int(4+2*sum(lengths*comparisons+lengthsums[comparisons]))
    assert cost['representatives'] == [int(comparisons.sum()), rep_hops]
    # Hit counts for both actual holdouts and the no-merge predictor.
    test_pairs = lengths[b] >= 4
    assert row['scores'][1]['hits'] == int(hits[test_pairs].sum())
    assert row['scores'][2]['hits'] == int(transfer.sum())
    assert row['matches'] == all(not s['fp']+s['fn'] for s in row['scores'])
    sizes = balls(e, m)
    assert sizes[:6] == row['balls']
    return dict(name=row['name'], balls=sizes,
                exponents=[round(log2(sizes[2*r]/sizes[r]), 8) for r in [4, 8, 16]],
                answers=int(len(a)+transfer.size), hops=total,
                root_hops=total-int(60*transfer.size),
                local_representatives=cost['representatives'])


def main():
    assert __debug__
    rows = json.loads((BASE/'route.json').read_text())
    rng = np.random.default_rng(282121)
    output = []
    for (name, e, o), row in zip(panels(), rows, strict=True):
        assert row['name'] == name
        result = verify(row, e, o, rng)
        output.append(result)
        print(name, result['exponents'], result['answers'], result['hops'],
              result['local_representatives'], flush=True)
    assert output[-1]['balls'] == output[-3]['balls']
    assert len(rows) == 19
    data = json.dumps(output, indent=1)+'\n'
    out = BASE/'route_audit.json'
    if '--write' in sys.argv:
        out.write_text(data)
    else:
        assert out.read_text() == data
    print('Verified all endpoint classes, transfers, budgets and graph balls')


if __name__ == '__main__':
    main()
