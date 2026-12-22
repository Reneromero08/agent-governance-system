"""Build a forecast from the consequences of stopping at each position.

FRAME: readout
OFF-FRAME: anonymous streaming syntax repair on two software parsers
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_suture.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use corrections as experiments behind an earlier failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software syntax channels, no hardware claim
"""
from collections import Counter
from itertools import product, permutations
from random import Random


def mismatch(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), len(a))


def forecast(distribution, n, modal):
    # Costs count ordered pairs including self. Predicting b sends the
    # opposite subtree to a single terminal bucket and lets b continue.
    def walk(group, pos, size):
        if pos == n:
            return size*size, ()
        branches = [{w: v for w, v in group.items() if w[pos] == b} for b in (0, 1)]
        counts = [sum(d.values()) for d in branches]
        choices = [int(counts[1] > counts[0])] if modal else [0, 1]
        options = []
        for b in choices:
            if counts[b]:
                value, tail = walk(branches[b], pos+1, counts[b])
                options.append((counts[1-b]**2+value, (b,)+tail))
            else:
                options.append((size*size, (0,)*(n-pos)))
        return min(options)
    return walk(distribution, 0, sum(distribution.values()))


class Bench:
    def __init__(self, n, errors):
        self.n = n
        self.errors = errors
        self.routes = tuple(permutations(range(n)))
        self.words = tuple(product(range(2), repeat=n))
        self.payloads = self.words[1:1 << (n-1)]
        self.address = [tuple((i >> j) & 1 for i in range(n))
                        for j in reversed(range((n-1).bit_length()))]
        balanced = [w for w in self.payloads if abs(2*sum(w)-n) <= 1]
        other = [w for w in self.payloads if w not in balanced]
        rng = Random(641700+n)
        rng.shuffle(balanced)
        rng.shuffle(other)
        self.order = balanced+other
        self.routing = {x: [tuple(x[i] for i in r) for r in self.routes]
                        for x in self.payloads}

    def choose(self, mode, ids):
        if mode == 'bisect':
            for i in range(self.n):
                possible = sorted({self.routes[r][i] for r in ids})
                if len(possible) > 1:
                    first = possible[:len(possible)//2]
                    menu = [tuple(int((j in first) != (0 in first)) for j in range(self.n))]
                    break
        elif mode == 'address':
            menu = self.address
        elif mode == 'blind':
            menu = self.order
        else:
            assert mode in ('live', 'modal')
            menu = self.payloads
        options = []
        for k, x in enumerate(menu, 1):
            dist = Counter(self.routing[x][i] for i in ids)
            if len(dist) < 2:
                continue
            loss, y = forecast(dist, self.n, mode != 'live')
            if loss < len(ids)**2:
                options.append((loss, x, y))
                if mode not in ('live', 'modal'):
                    break
        return min(options), k

    def split(self, ids, x, y):
        out = {}
        for i in ids:
            e = self.errors[self.routing[x][i], y]
            out.setdefault(e, []).append(i)
        return {e: tuple(out[e]) for e in sorted(out)}


def grow(bench, mode):
    events, leaves = [], []
    def visit(ids, history):
        if len(ids) == 1:
            leaves.append((ids[0], history))
            return
        assert len(history) < 40
        (loss, x, y), work = bench.choose(mode, ids)
        children = bench.split(ids, x, y)
        assert len(children) > 1 and sum(len(g)**2 for g in children.values()) == loss
        at = len(events)
        events.append((x, y, work, len(ids), loss))
        for e, group in children.items():
            visit(group, history+[(at, e)])
    visit(tuple(range(len(bench.routes))), [])
    return dict(events=events, traces=[t for _, t in sorted(leaves)])
