"""Induce context changes and route composition from endpoint observations.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B compose.py --verify
"""
from collections import Counter
import json
import sys
import numpy as np
from overlap import BASE, anchor, fabric, graphs, machine


def switch():
    side = 17
    n = side**3
    xyz = np.array(np.unravel_index(np.arange(n), (side,)*3))
    e = np.empty((5, 4*n), np.int32)
    for k, extra in enumerate([(1, 1, 0), (0, 0, 1)]):
        b = 2*n*k
        for j, v in enumerate([(0, 0, 0), (1, 0, 0), (0, 1, 0), extra]):
            x = np.ravel_multi_index((xyz+np.array(v)[:, None]) % side, (side,)*3)
            e[j, b:b+n] = b+n+x
            e[j, b+n+x] = b+np.arange(n)
    e[4] = (np.arange(4*n)+2*n) % (4*n)
    return e


def panels():
    hidden = ['cal-3', 'layer-3', 'switch', 'anonymous-4-282142']
    subset = {}
    def stream():
        yield from graphs()
        for j, (arm, p) in enumerate([('anonymous', 3), ('anonymous', 4), ('squares', 4)]):
            seed = 282141+j
            yield f'{arm}-{p}-{seed}', fabric(196608, p, arm, np.random.default_rng(seed)), 0
        yield 'switch', switch(), 0
    for name, e, origin in stream():
        if name in hidden:
            subset[name] = e, origin
        yield name, e, origin, np.broadcast_to(np.arange(len(e), dtype=np.int8), e.T.shape)
    rng = np.random.default_rng(282144)
    for name in hidden:
        e, origin = subset[name]
        order = rng.permuted(np.broadcast_to(np.arange(len(e), dtype=np.int8), e.T.shape), axis=1)
        yield name+'-shuffled', e, origin, order


def walk(go, back, x, word):
    path = []
    for a in word:
        path.append(int(back[x, a]))
        x = int(go[x, a])
    return x, tuple(path)


class Listener:
    """Simulator of a serial census. Fast path aggregates all failed comparisons."""
    def __init__(self, go, back, origin, place, direct=False):
        self.go, self.back, self.home = go, back, origin
        self.m, self.undo = walk(go, back, origin, place)
        assert self.m != origin
        self.p = go.shape[1]
        self.bill = Counter(hops=4, outward=2, placements=1, retrievals=1)
        self.direct = direct
        self.records = []

    def destination(self, u):
        return walk(self.go, self.back, self.m, u)

    def census(self, prefix, depth):
        # A returned row contains only local class indices and ingress ports.
        p = self.p
        endpoints = {}
        routes = [prefix]
        first, rev = self.destination(prefix)
        endpoints[first] = 0
        lengths = [0, len(prefix)]
        self.bill['censuses'] += 1
        self.bill['max_depth'] = max(self.bill['max_depth'], len(prefix)+depth)
        if prefix:
            self.bill.update(discoveries=1, hops=2*len(prefix))
        table = [[-1]*p]
        i = 0
        while i < len(routes) and len(routes[i]) < len(prefix)+depth:
            for a in range(p):
                if table[i][a] >= 0:
                    continue
                u = routes[i]+(a,)
                target, arriving = self.destination(u)
                b = arriving[-1]
                if self.direct:
                    # Audit by spending each paired-port marker query literally.
                    from compose_check import match
                    j = next((k for k, v in enumerate(routes) if match(self, u, v)),
                             len(routes))
                    assert j == endpoints.get(target, len(routes))
                else:
                    j = endpoints.get(target, len(routes))
                q = min(j+1, len(routes))
                # Compare u to each representative until the first match.
                hops = 2*(len(u)*(q+1)+lengths[q])
                self.bill.update(discoveries=1, reads=q, hops=hops,
                                 checks=lengths[q], matched=int(j < len(routes)))
                if j == len(routes):
                    endpoints[target] = j
                    routes.append(u)
                    lengths.append(lengths[-1]+len(u))
                    table.append([-1]*p)
                assert table[j][b] < 0
                table[i][a], table[j][b] = j*p+b, i*p+a
            i += 1
        self.bill['largest_census'] = max(self.bill['largest_census'], len(routes))
        self.bill['route_symbols'] = max(self.bill['route_symbols'], lengths[-1])
        result = tuple(map(tuple, table))
        self.records.append((prefix, depth, result))
        return result

    def recover(self):
        assert walk(self.go, self.back, self.m, self.undo[::-1])[0] == self.home
        self.bill['outward'] = self.bill['hops']//2
        self.m = None


def learn(census, p):
    examples, signatures, delta = [], {}, []
    def state(u):
        key = census(u, 2)
        if key not in signatures:
            signatures[key] = len(examples)
            examples.append(u)
        return signatures[key]
    state(())
    for u in examples:
        row = []
        for a in range(p):
            row.append(state(u+(a,)))
            if len(examples) > 16:
                return examples, delta, []
        delta.append(row)
    return examples, delta, [census(u, 6) for u in examples]


class Conflict(Exception):
    pass


def extend(base, branches, depth, work):
    # Each branch is an independently numbered table. Union equal sites.
    # A known departure must still have a unique arrival after each union.
    p = len(branches)
    rows, starts = [], []
    for tab in [base]+branches:
        offset = len(rows)
        starts.append(offset)
        rows.extend([[x+p*offset if x >= 0 else -1 for x in row] for row in tab])
    work['copied_sites'] += len(rows)
    work['peak_join'] = max(work['peak_join'], len(rows))
    parent = list(range(len(rows)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pending = [(starts[a+1], base[0][a]//p) for a in range(p)]
    while pending:
        work['peak_queue'] = max(work['peak_queue'], len(pending))
        i, j = pending.pop()
        u, v = root(i), root(j)
        work['pops'] += 1
        if u == v:
            continue
        if u > v:
            u, v = v, u
        parent[v] = u
        work['unions'] += 1
        for a, y in enumerate(rows[v]):
            x = rows[u][a]
            if x < 0:
                rows[u][a] = y
            elif y >= 0:
                if x % p != y % p:
                    raise Conflict('return port')
                pending.append((x//p, y//p))

    # Canonical first-shortest-route numbering. Retain replies at the frontier.
    order = [(root(0), 0)]
    index = {root(0): 0}
    out = [[-1]*p]
    for i, (u, r) in enumerate(order):
        if r >= depth:
            break
        for a, val in enumerate(rows[u]):
            if val < 0:
                raise Conflict('unfilled exit')
            v, b = root(val//p), val % p
            if v not in index:
                index[v] = len(order)
                order.append((v, r+1))
                out.append([-1]*p)
            j = index[v]
            if j == i or out[j][b] not in (-1, i*p+a):
                raise Conflict('reciprocity')
            out[i][a], out[j][b] = j*p+b, i*p+a
        if len({x//p for x in out[i]}) != p:
            raise Conflict('duplicate edge')
    if len(out) < len(base) or any(x != y for old, new in zip(base, out)
                                  for x, y in zip(old, new) if x >= 0):
        raise Conflict('revised observation')
    return tuple(map(tuple, out))


def predict(tables, delta, limit=32, keep=False):
    work = Counter()
    saved = {}
    sizes = [len(tables[0])]
    total = [sum(map(len, tables))]
    stop = 'horizon'
    for radius in range(7, limit+1):
        if total[-1] > 65536 or (radius == 11 and sizes[-1] > 4096):
            stop = 'size cap'
            break
        try:
            nxt = [extend(t, [tables[k] for k in delta[i]], radius, work)
                   for i, t in enumerate(tables)]
        except Conflict as problem:
            stop = str(problem)
            break
        tables = nxt
        sizes.append(len(tables[0]))
        total.append(sum(map(len, tables)))
        if keep and radius <= 10:
            saved[radius] = tables[0]
    return dict(sizes=sizes, combined=total, stop=stop, work=work), saved


def run(listener, keep=False):
    examples, delta, tables = learn(listener.census, listener.p)
    listener.recover()
    row = dict(ports=listener.p, examples=examples, transitions=delta, cost=listener.bill)
    if not tables:
        row['stop'] = 'state cap'
        return row, {}
    result, saved = predict(tables, delta, keep=keep)
    row.update(result)
    if len(tables) > 1:
        row['collapsed'] = predict([tables[0]], [[0]*listener.p], 10)[0]
    return row, saved


def instrument(e, o, order, direct=False):
    placement = [int(np.flatnonzero(order[x] == a)[0]) for x, a in [(o,0), (e[0,o],1)]]
    sim = Listener(*machine(e, order), o, placement, direct)
    assert sim.m == anchor(e, o)
    return sim


def main():
    assert __debug__
    results = []
    for name, e, o, order in panels():
        row, _ = run(instrument(e, o, order))
        row['name'] = name
        results.append(row)
        print(name, len(row['examples']), row['stop'], row.get('sizes', [])[:5],
              row.get('sizes', [])[-1:], row['cost']['hops'], flush=True)
    path = BASE/'compose.json'
    content = json.dumps(results, separators=(',', ':'))+'\n'
    if '--verify' in sys.argv:
        assert path.read_text() == content
        print('Predictions reproduced')
    else:
        path.write_text(content)


if __name__ == '__main__':
    main()
