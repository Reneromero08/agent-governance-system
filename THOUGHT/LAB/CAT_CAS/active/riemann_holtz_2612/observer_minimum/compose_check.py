"""Independent physical-graph audit, charged comparator and unseen tour tests.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B compose_check.py
"""
from collections import Counter
from math import log2
import json
import sys

import numpy as np
from compose import BASE, Listener, instrument, panels, run, walk
from route_check import balls


def match(s, u, v, disabled=False):
    x, _ = s.destination(u)
    _, incoming = s.destination(v)
    path = u+incoming[::-1]
    y, actual = walk(s.go, s.back, s.m, path)
    z, _ = walk(s.go, s.back, y, actual[::-1])
    assert z == s.m
    return not disabled and y == s.m and actual[len(u):] == v[::-1]


def audit_table(go, back, root, depth):
    # Direct BFS uses site IDs, no query oracle. Account separately for
    # measuring this table via comparisons in canonical discovery order.
    p = go.shape[1]
    nodes = [root]
    dist = [0]
    index = {root: 0}
    table = [[-1]*p]
    costs = Counter(hops=4, reads=0, discoveries=0)
    distance_sum = [0, 0]
    for i, x in enumerate(nodes):
        if dist[i] >= depth:
            break
        for a in range(p):
            y = int(go[x, a])
            b = int(back[x, a])
            if table[i][a] >= 0:
                continue
            new = y not in index
            j = index.setdefault(y, len(nodes))
            q = j+int(not new)
            costs['discoveries'] += 1
            costs['reads'] += q
            costs['hops'] += 2*((q+1)*(dist[i]+1)+distance_sum[q])
            if new:
                nodes.append(y)
                dist.append(dist[i]+1)
                distance_sum.append(distance_sum[-1]+dist[-1])
                table.append([-1]*p)
            table[i][a], table[j][b] = j*p+b, i*p+a
    return tuple(map(tuple, table)), costs


def open_exits(table):
    return sum(row.count(-1) for row in table)


def long_paths(sim, saved, depth, rng):
    # A fresh nonbacktracking walk longer than any training comparison.
    # Ask whether it meets the predicted canonical path. Charge every
    # attempt, including failed lookups, and separately score abstentions.
    length = depth*2+5
    out = dict(length=length, trials=256, covered=0, correct=0, hops=0,
               checks=0, reads=0, beyond=0)
    if not saved:
        out.update(coverage='no forecast', trials=0)
        return out
    table = saved[max(saved)]
    ref = {0: ()}
    for i, row in enumerate(table):
        for a, edge in enumerate(row):
            if edge >= 0 and edge//sim.p not in ref:
                ref[edge//sim.p] = ref[i]+(a,)
    # Additional audit on these same walks. Keep BOTH affirmative and
    # negative predictions and charge a serial comparison for every pair.
    near = {sim.m}
    for _ in range(depth):
        near.update(sim.go[list(near)].ravel().tolist())
    selected = []
    for _ in range(256):
        x, last = sim.m, -1
        word = []
        j = 0
        for t in range(length):
            a = int(rng.integers(sim.p-int(t > 0)))
            if last >= 0 and a >= last:
                a += 1
            word.append(a)
            x, last = int(sim.go[x, a]), int(sim.back[x, a])
            if j >= 0:
                j = table[j][a]//sim.p
        out['hops'] += 2*length
        if j < 0:
            continue
        u, v = tuple(word), ref[j]
        out['hops'] += 2*len(v)+2*(len(u)+len(v))
        out['checks'] += len(v)
        out['reads'] += 1
        out['covered'] += 1
        good = match(sim, u, v)
        assert good == (x == sim.destination(v)[0])
        out['correct'] += int(good)
        out['beyond'] += int(good and x not in near)
        selected.append((j, x))
    tp = fp = fn = tn = 0
    for k, (a, b) in enumerate(selected):
        for c, d in selected[:k]:
            if a == c:
                tp += int(b == d)
                fp += int(b != d)
            else:
                tn += int(b != d)
                fn += int(b == d)
    out.update(tp=tp, fp=fp, fn=fn, tn=tn, scored_pairs=tp+fp+fn+tn,
               extra_pair_hops=4*length*(tp+fp+fn+tn))
    return out


def context_validation(sim, row):
    # Probe the whole hidden switch with a witness withheld from the learner.
    n = len(sim.go)
    half = n//2
    delta = np.array(row['transitions'])
    x = np.arange(n)
    u = sim.go[sim.go[x, 1], 0]
    v = sim.go[sim.go[x, 3], 2]
    assert np.array_equal(u == v, x < half)
    assert np.all(sim.back == np.arange(sim.p))
    assert np.array_equal(delta[x//half], sim.go//half)
    return dict(sites=n, checks=n*sim.p, one_state_errors=n,
                witness_equal=int((u == v).sum()))


def audit(name, e, o, order, seed):
    sim = instrument(e, o, order)
    start = sim.m
    assert not match(sim, (0,), (0,), disabled=True)
    assert match(sim, (0,), (0,))
    row, saved = run(sim, keep=True)
    expected = dict(row, name=name)
    sim.m = start
    controls = {}
    if name == 'switch':
        controls.update(context_validation(sim, row))
    for prefix, d, table in sim.records:
        x = sim.destination(prefix)[0]
        gold, _ = audit_table(sim.go, sim.back, x, d)
        assert table == gold
    # Repeat the entire acquisition with independently permuted station IDs.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sim.go))
    edges = np.empty_like(e)
    orders = np.empty_like(order)
    edges[:, perm] = perm[e]
    orders[perm] = order
    other = instrument(edges, perm[o], orders)
    for prefix, d, table in sim.records:
        assert other.census(prefix, d) == table
    other.recover()
    assert other.bill == sim.bill
    # Literal marker verification for every small census, and the switch.
    full = instrument(e, o, order, direct=True)
    for prefix, d, table in sim.records:
        if d == 2 or name == 'switch':
            assert full.census(prefix, d) == table
    full.recover()
    volumes = balls(e, start)
    actual, direct = audit_table(sim.go, sim.back, start, 10)
    assert len(actual) == volumes[10]
    del actual
    exact, fresh = [], []
    for r in range(7, 11):
        gold, _ = audit_table(sim.go, sim.back, start, r)
        prev, _ = audit_table(sim.go, sim.back, start, r-1)
        fresh.append(len(prev)+open_exits(prev))
        exact.append(gold == saved[r] if r in saved else None)
    higher = long_paths(sim, saved, sim.bill['max_depth'], np.random.default_rng(282200+seed))
    sim.recover()
    sizes = row.get('sizes', [])
    late = [round(log2(volumes[2*i]/volumes[i]), 8) for i in (8, 16)]
    cubic = all(abs(x-3) <= .25 for x in late)
    forecast = sizes == volumes[6:33]
    prediction = len(sizes) == 27 and [round(log2(sizes[2*i-6]/sizes[i-6]), 8)
                                       for i in (8, 16)]
    out = dict(name=name, exact=exact, actual=volumes, fresh=fresh,
               direct10=direct, literal=full.bill, long=higher, switch=controls,
               measured_d=late, predicted_d=prediction, cubic=cubic,
               full=forecast, passed=forecast and cubic and all(exact))
    return expected, out


def main():
    assert __debug__
    frozen = json.loads((BASE/'compose.json').read_text())
    rows = []
    for k, (name, e, o, order) in enumerate(panels()):
        pred, result = audit(name, e, o, order, 282310+k)
        assert frozen[k] == json.loads(json.dumps(pred))
        rows.append(result)
        print(name, result['exact'], result['full'], result['cubic'],
              result['long']['covered'], result['long']['correct'], flush=True)
    assert len(rows) == len(frozen) == 31
    data = json.dumps(rows, separators=(',', ':'))+'\n'
    path = BASE/'compose_audit.json'
    if '--write' in sys.argv:
        path.write_text(data)
    else:
        assert path.read_text() == data
    print('All acquisition, accounting and independent checks passed')


if __name__ == '__main__':
    main()
