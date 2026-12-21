"""Infer causal volume from disjoint contacts and a finite slot time.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B causal.py --verify
"""
import argparse
from itertools import product
import json
from math import log2
from pathlib import Path

import numpy as np

PORTS = (1, 2, 3, 4, None)
SIZES = (64, 1024, 16384, 196608)


def volume(p, ticks):
    """Slot 0 holds just the source. Every first contact consumes a port."""
    births = [1]
    for t in range(1, ticks+1):
        if p is None:
            births.append(2**(t-1))
        else:
            births.append(int(t <= p)+sum(births[max(1, t-p+1):t]))
    return np.cumsum(births, dtype=object).tolist()


def exhaustive(p, ticks=8):
    """All productive histories up to permutation, including idle choices."""
    if p is None:
        states = {1}
        for _ in range(ticks):
            states = {n+j for n in states for j in range(n+1)}
        best = max(states)
    else:
        # State indexed by remaining unused ports, including exhausted sites.
        states = {(0,)*p+(1,)}
        for _ in range(ticks):
            after = set()
            for hist in states:
                for uses in product(*(range(n+1) for n in hist[1:])):
                    nxt = list(hist)
                    for a, count in enumerate(uses):
                        nxt[a+1] -= count
                        nxt[a] += count
                    nxt[p-1] += sum(uses)
                    after.add(tuple(nxt))
            states = after
        best = max(map(sum, states))
    assert best == volume(p, ticks)[-1]
    return dict(maximum=best, final_histograms=len(states))


def tree(n, p):
    """Allocate fresh labels on demand. No neighbor list or coordinates."""
    if p == 1 and n > 2:
        return None
    free = [(0, p or n)]
    used = 1
    while used < n:
        count = min(len(free), n-used)
        assert count
        new = [(used+j, (p or n)-1) for j in range(count)]
        yield [(free[j][0], used+j) for j in range(count)]
        free = [(i, left-1) for i, left in free[:count] if left > 1]+new
        used += count


def audit_tree(n, p):
    if p == 1:
        assert not list(tree(n, p))
        return None
    forward = list(tree(n, p))
    degree = np.zeros(n, int)
    reached = {0}
    curve = [1]
    for layer in forward:
        assert len(set(i for edge in layer for i in edge)) == 2*len(layer)
        for a, b in layer:
            assert a in reached and b not in reached
            degree[a] += 1
            degree[b] += 1
        reached.update(b for _, b in layer)
        curve.append(len(reached))
    # Reverse CNOTs collect the phase: propagate the final root X backward.
    x = {0}
    for layer in forward:
        for a, b in layer:
            if a in x:
                x.symmetric_difference_update([b])
    assert len(x) == len(reached) == n and degree.sum() == 2*(n-1)
    assert p is None or degree.max() <= p
    if p == 2:
        assert curve == [min(n, 2*t) if t else 1 for t in range(len(curve))]
    else:
        assert curve == [min(n, v) for v in volume(p, len(forward))]
    return dict(slots=len(forward), links=n-1, max_degree=int(degree.max()),
                round_trip_slots=2*len(forward), total_gates=12*n-1)


def draw(n, rng):
    matchings = []
    for _ in range(3):
        while True:
            pairs = rng.permutation(n).reshape(-1, 2)
            first, second = pairs.T
            a = np.empty(n, np.int32)
            a[first], a[second] = second, first
            if all(not np.any(a == b) for b in matchings):
                matchings.append(a)
                break
    return np.array(matchings)


def cubic(side=32):
    """Calibration only. Three internal axes are explicitly supplied."""
    i = np.arange(6*side**3, dtype=np.int32)
    cell, port = i//6, i%6
    a = i ^ 1
    b = 6*cell+(port+np.where(port%2, 1, -1))%6
    stride = side**(port%3)
    coord = (cell//stride)%side
    nxt = (coord+np.where(port < 3, 1, -1))%side
    c = 6*(cell+(nxt-coord)*stride)+(port+3)%6
    return np.array([a, b, c], dtype=np.int32)


def arrivals(edges, root, delay=1):
    """Offer one matching per slot. Once an edge is tried it cannot add again."""
    n = edges.shape[1]
    when = np.full(n, -1, np.int32)
    when[root] = 0
    wave = [np.array([root])]
    slot = 0
    while any(len(x) for x in wave[-3:]) and len(wave) <= n*3:
        eligible = np.concatenate(wave[-3:])
        dst = edges[slot%3, eligible]
        fresh = dst[when[dst] < 0]
        slot += 1
        when[fresh] = slot*delay
        wave.append(fresh)
    return when


def stats(edges, root, permutation=None):
    n = edges.shape[1]
    idx = np.arange(n)
    for j, q in enumerate(edges):
        assert np.all(q != idx) and np.array_equal(q[q], idx)
        assert all(np.all(q != prev) for prev in edges[:j])
    when = arrivals(edges, root)
    if permutation is not None:
        relabeled = np.empty_like(edges)
        relabeled[:, permutation] = permutation[edges]
        other = arrivals(relabeled, permutation[root], 2)[permutation]
        assert np.array_equal(other, np.where(when < 0, -1, 2*when))
    curve = np.bincount(when[when >= 0]).cumsum()
    assert all(v <= cap for v, cap in zip(curve, volume(3, len(curve)-1)))
    return dict(root=int(root), volume=curve.tolist(),
                half=int(curve.searchsorted(n//2)) if curve[-1] >= n//2 else None,
                complete=len(curve)-1 if curve[-1] == n else None)


def transfer(n):
    rows = []
    for j in range(3):
        rng = np.random.default_rng(215000+n+j)
        edges = draw(n, rng)
        roots = rng.choice(n, size=8, replace=False)
        for k, root in enumerate(roots):
            result = stats(edges, root, rng.permutation(n) if k == 0 else None)
            result['draw'] = j
            rows.append(result)
    return rows


def summary(rows):
    def span(key):
        a = [r[key] for r in rows if r[key] is not None]
        return [min(a), float(np.median(a)), max(a), len(a)] if a else []
    length = max(len(r['volume']) for r in rows)
    v = [float(np.median([r['volume'][min(t, len(r['volume'])-1)] for r in rows]))
         for t in range(length)]
    return dict(half=span('half'), complete=span('complete'), median=v,
                doubling={str(t): round(log2(v[2*t]/v[t]), 5)
                          for t in (1, 2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96)
                          if 2*t < length})


def main():
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    opt = {}
    for p in PORTS:
        key = str(p) if p is not None else 'free'
        info = dict(enumerated=exhaustive(p), growth=volume(p, 32),
                    networks=[audit_tree(n, p) for n in SIZES])
        opt[key] = info
        print(key, info['enumerated'], [row and row['slots'] for row in info['networks']],
              flush=True)
    panels = {}
    for n in SIZES[1:]:
        rows = transfer(n)
        panels[str(n)] = dict(samples=rows, summary=summary(rows))
        print(n, summary(rows), flush=True)
    grid = cubic()
    rng = np.random.default_rng(217100)
    control = [stats(grid, i, rng.permutation(grid.shape[1]) if i == 0 else None)
               for i in range(6)]
    print('calibration', {k: v for k, v in summary(control).items() if k != 'median'})
    data = dict(sizes=SIZES, opt=opt, panels=panels,
                control=dict(samples=control, summary=summary(control)))
    path = Path(__file__).with_suffix('.json')
    text = json.dumps(data, separators=(',', ':'))+'\n'
    if args.verify:
        assert path.read_text() == text
        print('Causal ledger reproduced')
    else:
        path.write_text(text)


if __name__ == '__main__':
    main()
