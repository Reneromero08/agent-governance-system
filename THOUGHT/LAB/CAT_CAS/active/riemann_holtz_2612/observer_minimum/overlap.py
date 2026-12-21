"""Local alignment using overlap counts, with reversible port-pair checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B overlap.py --verify
"""
from collections import Counter
from itertools import permutations, product
from math import factorial
import json
import sys

import numpy as np
from sympy import Matrix
from route import BASE, panels, anchor
from marked import fabric


def graphs():
    yield from panels()
    for j, (arm, p) in enumerate([('anonymous', 3), ('anonymous', 4), ('squares', 4)]):
        seed = 282131+j
        yield f'{arm}-{p}-{seed}', fabric(196608, p, arm, np.random.default_rng(seed)), 0
    dims = (17, 17, 7)
    n = int(np.prod(dims))
    xyz = np.array(np.unravel_index(np.arange(n), dims))
    e = np.empty((5, 2*n), np.int32)
    for j, v in enumerate([(0,0,0), (1,0,0), (0,1,0), (0,0,1), (1,1,0)]):
        q = np.ravel_multi_index((xyz+np.array(v)[:, None]) % np.array(dims)[:, None], dims)
        e[j, :n] = n+q
        e[j, n+q] = np.arange(n)
    yield 'short-period', e, 0


def machine(e, order):
    # Simulator only. Per station, order lists its links in LOCAL port order.
    links = np.take_along_axis(e.T, order, axis=1)
    reverse = order.argsort(axis=1)[links, order]
    return links, reverse.astype(np.int8)


class Probe:
    def __init__(self, links, reverse, origin, placement):
        self.go, self.back = links, reverse
        self.p = links.shape[1]
        self.origin = origin
        self.bill = Counter(hops=4, ingress=2, drops=1, pickups=1)
        self.m, self.placement_back = self.follow(origin, placement)
        assert self.m != origin
        self.reports = []

    def follow(self, x, path):
        back = []
        for port in path:
            back.append(int(self.back[x, port]))
            x = self.go[x, port]
        return int(x), tuple(back)

    def catalog(self, prefix, final):
        # Enumerate from the marker. Each branch excludes its actual back port.
        paths = []
        def visit(u, blocked):
            if final == 0 or len(u) == final:
                return
            for a in range(self.p):
                if a == blocked:
                    continue
                v = u+(a,)
                x, back = self.follow(self.m, prefix+v)
                assert self.follow(x, back[::-1])[0] == self.m
                self.bill.update(catalog=1, hops=2*len(back), ingress=len(back))
                paths.append((v, back))
                visit(v, back[-1])
        center, returning = self.follow(self.m, prefix)
        assert self.follow(center, returning[::-1])[0] == self.m
        if prefix:
            self.bill.update(catalog=1, hops=2*len(prefix), ingress=len(prefix))
        paths.append(((), returning))
        visit((), -1)
        return sorted(paths, key=lambda pair: (len(pair[0]), pair[0]))

    def ask(self, prefix=(), challenge=False, disabled=False):
        k = 4 if challenge else 3
        paths = self.catalog(prefix, k)
        if challenge:
            paths = [(u,b) for u,b in paths if len(u) == k]
        words = [u for u, _ in paths]
        w = k+len(prefix)
        # Artificial port p is zero-cost padding. Inactive lanes do not travel.
        out = np.full((len(words), w), self.p, np.int8)
        back = out.copy()
        for a, (u, v) in enumerate(paths):
            out[a, :len(v)] = prefix+u
            back[a, :len(v)] = v
        i, j = np.triu_indices(len(words), 1)
        if challenge:
            mask = out[i, 0] != out[j, 0]
            i, j = i[mask], j[mask]
        n = len(i)
        here = np.full(n, self.m, np.int32)
        log = []
        def step(port):
            live = port != self.p
            x, y = here[live], port[live]
            got = np.full(n, self.p, np.int8)
            got[live] = self.back[x, y]
            here[live] = self.go[x, y]
            return got
        for s in range(w):
            log.append(step(out[i, s]))
        ok = np.ones(n, bool)
        for s in reversed(range(w)):
            got = step(back[j, s])
            ok &= got == out[j, s]
            log.append(got)
        touch = here == self.m
        hit = ok & touch & (not disabled)
        for v in reversed(log):
            step(v)
        assert np.all(here == self.m)
        lengths = (out != self.p).sum(axis=1)
        outward = int(lengths[i].sum()+lengths[j].sum())
        self.bill.update(readings=n, hops=2*outward, ingress=outward,
                         port_checks=int(lengths[j].sum()), false_touches=int((touch & ~ok).sum()))
        self.reports.append((prefix, words, i, j, hit))
        if challenge:
            return words, i, j, hit
        tags = np.arange(len(words))
        np.minimum.at(tags, j[hit], i[hit])
        assert np.array_equal(tags[i] == tags[j], hit)
        return {u: (int(tag), b[-1] if u else -1)
                for tag, (u, b) in zip(tags, paths)}

    def recover(self):
        assert self.follow(self.m, self.placement_back[::-1])[0] == self.origin
        self.m = None


def patch(p, data):
    # Anonymize the third layer. Only overlap counts go to the alignment solver.
    layers = [set() for _ in range(2)]
    neighbors = {}
    for u, (x, back) in data.items():
        layers[len(u)%2].add(x)
        if u:
            y = data[u[:-1]][0]
            neighbors.setdefault(y, {})[u[-1]] = x
            neighbors.setdefault(x, {})[back] = y
    if layers[0] & layers[1]:
        return None
    h = data[()][0]
    near = [data[(j,)][0] for j in range(p)]
    def common(a, b):
        return len(set(neighbors[a].values()) & set(neighbors[b].values()))
    m = [[common(a, b) for b in near] for a in near]
    c = {(a, b): common(a, b) for a in layers[0] for b in layers[0]}
    rows = [tuple(neighbors[a][i] for i in range(p)) for a in near]
    return h, rows, m, c


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def projection(p, x, c):
    # x[a,b] is the site at displacement e_a-e_b. Learn all equalities.
    eye = np.eye(p, dtype=int)
    first, rel = {}, []
    for a, b in product(range(p), repeat=2):
        v = eye[a]-eye[b]
        r = v-first.setdefault(x[a][b], v)
        if r.any():
            rel.append(r.tolist())
    basis = Matrix(rel or [[0]*p]).nullspace()
    cols = [[int(t*int(np.lcm.reduce([int(q.q) for q in v]))) for t in v]
            for v in basis]
    shift = tuple(zip(*cols))
    coords = {}
    values = Counter()
    for a, b in product(range(p), repeat=2):
        v = sub(shift[a], shift[b])
        if coords.setdefault(x[a][b], v) != v:
            return None
        values[v] += 1
    if len(set(coords.values())) != len(coords):
        return None
    for (a, b), count in c.items():
        if values[sub(coords[a], coords[b])] != count:
            return None
    return shift


def solve(p, data, bill):
    info = patch(p, data)
    if info is None:
        return []
    h, rows, m, c = info
    opts = []
    for a in range(p):
        good = []
        for f in permutations(range(p)):
            if rows[a][f[a]] != h:
                continue
            bill['row_options'] += 1
            v = tuple(rows[a][s] for s in f)
            if all(c[h, v[b]] == m[a][b] for b in range(p)):
                good.append((f, v))
        opts.append(good)
    found = []
    def visit(frames, x):
        a = len(x)
        if a == p:
            bill['linear_solves'] += 1
            shift = projection(p, x, c)
            if shift:
                found.append((frames, shift))
            return
        for f, v in opts[a]:
            bill['partial'] += 1
            if all(c[v[b], x[j][b]] == m[a][j] for j in range(a) for b in range(p)):
                visit(frames+(f,), x+(v,))
    visit((), ())
    return found


def canonical(shift, frame):
    s = [shift[a] for a in frame]
    return Matrix([sub(v, s[0]) for v in s]).T.rref()[0].tolist()


def volumes(shift):
    current = {(0,)*len(shift[0])}
    v = [1]
    for k in range(6):
        current = {sub(a, b) for a in shift for b in current}
        v.append(len(current)+(1 if k == 0 else len(prev)))
        prev = current
    return v


def expect(words, frames, tags, shift):
    coords = []
    for word in words:
        x = (0,)*len(shift[0])
        for j, a in enumerate(word):
            fr = frames[tags[word[:j]][0]]
            x = sub(shift[fr.index(a)], x)
        coords.append(x)
    return np.array(coords)


def trial(probe):
    p = probe.p
    name = tuple(range(p))
    tags = probe.ask()
    bill = probe.bill
    bill['patches'] = 1
    candidates = solve(p, tags, bill)
    result = dict(solutions=len(candidates), bill=bill, ranks=sorted(set(
        len(s[0])-1 for _, s in candidates)), choices=factorial(p-1)**p,
        local_classes=len(set(x for x, _ in tags.values())))
    if len(candidates) != 1:
        return result
    rot, shift = candidates[0]
    q = canonical(shift, name)
    result.update(root=rot, vectors=shift, volumes=volumes(shift))
    frames = {tags[()][0]: name}
    visited = set()
    checks, disagreements = 0, 0
    for u, (a, _) in tags.items():
        if len(u) > 2 or a in visited:
            continue
        visited.add(a)
        if u:
            local = probe.ask(u)
            bill['patches'] += 1
            fits = solve(p, local, bill)
            if len(fits) != 1:
                result['failed_extension'] = len(fits)
                return result
            rows, steps = fits[0]
        else:
            rows, steps = rot, shift
        f = frames[a]
        disagreements += int(canonical(steps, f) != q)
        for j in range(p):
            v = u[:-1] if u and j == tags[u][1] else u+(j,)
            target = tags[v][0]
            child = tuple(rows[j][k] for k in f)
            checks += int(target in frames)
            disagreements += int(frames.setdefault(target, child) != child)
    result.update(loop_checks=checks, disagreements=disagreements, frames=len(frames),
                  nonidentity=sum(f != name for f in frames.values()),
                  learned=sorted(frames.items()))
    if disagreements:
        return result
    words, i, j, truth = probe.ask(challenge=True)
    def score(maps):
        x = expect(words, maps, tags, shift)
        pred = (x[i] == x[j]).all(axis=1)
        return [int((pred & ~truth).sum()), int((~pred & truth).sum())]
    result.update(pairs=len(i), meetings=int(truth.sum()), errors=score(frames),
                  raw_errors=score(dict.fromkeys(frames, name)))
    return result


def verify_oracle(probe):
    # Audit only. Never send raw endpoint IDs to trial().
    for prefix, words, i, j, hit in probe.reports:
        end = np.array([probe.follow(probe.m, prefix+u)[0] for u in words])
        assert np.array_equal(hit, end[i] == end[j])


def make(e, o, order):
    a = int(np.flatnonzero(order[o] == 0)[0])
    b = int(np.flatnonzero(order[e[0, o]] == 1)[0])
    probe = Probe(*machine(e, order), o, (a, b))
    assert probe.m == anchor(e, o)
    return probe


def experiments():
    rng = np.random.default_rng(282130)
    for key, e, o in graphs():
        original = np.broadcast_to(np.arange(len(e), dtype=np.int8), e.T.shape)
        for variant in ['original', 'local']:
            order = original if variant == 'original' else rng.permuted(original, axis=1)
            yield key, e, o, variant, order


def main():
    assert __debug__
    data = []
    for key, e, o, variant, order in experiments():
        probe = make(e, o, order)
        result = trial(probe)
        verify_oracle(probe)
        probe.recover()
        result.update(name=key, labels=variant, ports=len(e))
        print(key, variant, result['solutions'], result['ranks'], result.get('volumes'),
              result.get('errors'), result.get('raw_errors'), result['bill']['hops'],
              flush=True)
        data.append(result)
    out = BASE/'overlap.json'
    encoded = json.dumps(data, separators=(',', ':'))+'\n'
    if '--verify' in sys.argv:
        assert out.read_text() == encoded
        print('Overlap records reproduced')
    else:
        out.write_text(encoded)


if __name__ == '__main__':
    main()
