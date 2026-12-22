"""Compile separating recipes and recurse on their predicted outcomes.

FRAME: readout
OFF-FRAME: simulated sample exchange with real quantized image operations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_interlock.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, causal order of discoveries in coupled processes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from collections import Counter
from itertools import product

ARMS = ('live', 'short', 'forecast', 'direct')
LIMIT = 6


def choices(surfaces, known, stock, meter):
    tiles = sorted(stock)
    meter['predicted_cells'] += 2*len(surfaces)*len(tiles)**2
    for i, (left, right) in enumerate(surfaces):
        if known[i] >= 0:
            left = right = surfaces[i][known[i]]
        for x, y in product(tiles, repeat=2):
            addr = x*256+y
            yield (i, x, y), left[addr], right[addr]


def recipe(q, derivation, stock):
    steps = []
    ready = set(stock)
    def need(tile):
        if tile not in ready:
            maker = derivation[tile]
            need(maker[1])
            need(maker[2])
            steps.append(maker)
            ready.add(tile)
    need(q[1])
    need(q[2])
    return tuple(steps+[q]), ready


def boundary(surfaces, known, stock, meter):
    # Compute the algebra of preparations with a common prediction.
    # A split enters the menu only at its first available layer.
    found, derived = {}, {}
    tiles = set(stock)
    while len(found) < known.count(-1):
        new, candidates = {}, {}
        for q, lo, hi in choices(surfaces, known, tiles, meter):
            i = q[0]
            if lo == hi:
                if lo not in tiles:
                    new.setdefault(lo, q)
            elif i not in found:
                program, ready = recipe(q, derived, stock)
                rank = len(program), -sum(v not in ready for v in (lo, hi)), q
                if i not in candidates or rank < candidates[i][0]:
                    candidates[i] = (rank, program, frozenset(ready), (lo, hi))
        found.update(candidates)
        if not new:
            break
        derived.update(new)
        tiles.update(new)
    return list(found.values())


def greedy(surfaces, known, stock, meter, direct):
    actions = [(q, a, b) for q, a, b in choices(surfaces, known, stock, meter)
               if a != b or a not in stock]
    if not actions:
        return ()
    cache = {}
    def openings(tile):
        if tile not in cache:
            cache[tile] = {q[0] for q, a, b in choices(surfaces, known, stock | {tile}, meter)
                           if a != b}
        return cache[tile]
    def rank(entry):
        q, a, b = entry
        resolved = {q[0]} if a != b else set()
        gain = 0 if direct else sum(len(openings(v)-resolved) for v in (a, b))
        return a != b, gain
    return (max(actions, key=rank)[0],)


class Compiler:
    def __init__(self, surfaces, arm):
        self.surfaces = surfaces
        self.arm = arm
        self.cache = {}
        self.meter = Counter()

    def plan(self, known, stock, left):
        # Value counts new certificates only. A split with r deadlines
        # left pays r, plus mean marginal value of its two continuations.
        if left <= 0 or -1 not in known:
            return 0, ()
        key = known, stock, left
        if key in self.cache:
            return self.cache[key]
        self.meter['states'] += 1
        best, selected = None, ()
        if self.arm in ('direct', 'forecast'):
            selected = greedy(self.surfaces, known, stock, self.meter, self.arm == 'direct')
        else:
            for _, steps, ready, replies in boundary(self.surfaces, known, stock, self.meter):
                r = left-len(steps)
                if r < 0:
                    continue
                value = r+1
                if self.arm == 'live':
                    i = steps[-1][0]
                    for j, v in enumerate(replies):
                        revised = known[:i]+(j,)+known[i+1:]
                        value += self.plan(revised, ready | {v}, r)[0]/2
                rank = -value, len(steps), steps[-1]
                if best is None or rank < best:
                    best, selected = rank, steps
        self.cache[key] = (-best[0] if best else 0), selected
        return self.cache[key]

    def run(self, initial, read):
        known, stock, log = (-1, -1, -1), initial, []
        while len(log) < LIMIT:
            _, program = self.plan(known, stock, LIMIT-len(log))
            if not program:
                break
            for pos, (i, x, y) in enumerate(program):
                assert {x, y} <= stock
                v = read(i, x, y)
                stock = stock | {v}
                log.append([i, x, y, v])
                if known[i] == -1:
                    predicted = [op[256*x+y] for op in self.surfaces[i]]
                    if predicted[0] != predicted[1]:
                        assert pos == len(program)-1
                        known = known[:i]+(predicted.index(v),)+known[i+1:]
        return log
