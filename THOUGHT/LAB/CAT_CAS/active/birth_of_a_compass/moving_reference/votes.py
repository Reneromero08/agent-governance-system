"""Test a level with disjoint old words and a paid current hit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B vote_trials.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from functools import lru_cache
from typing import NamedTuple

import align


class Question(NamedTuple):
    prefix: int
    words: tuple
    threshold: int

    def price(self):
        return self.prefix*len(self.words) + sum(map(len, self.words))


def tickets(effects, target, count):
    """Partition x and target-x, then split cheap orbits if more voters are needed."""
    m = len(effects)
    if sorted(effects) != list(range(m)) or not 0 < target < m or count < 1:
        raise ValueError("Invalid archive or request")
    inverse = {v: i for i, v in enumerate(effects)}

    def single(x):
        for k in range(1, m):
            if k*x % m == target:
                return (inverse[x],)*k
        return None

    bundle = []
    splits = []
    for x in range(m):
        y = (target-x) % m
        if x > y:
            continue
        if x == 0:
            bundle.append(((inverse[y],),))
        else:
            if x < y:
                a, b = single(x), single(y)
                if a and b:
                    splits.append((len(a)+len(b), len(bundle), (a, b)))
            bundle.append(((inverse[x], inverse[y]),))
    for _, pos, replacement in sorted(splits)[:max(0, count-len(bundle))]:
        bundle[pos] = replacement
    words = tuple(sorted((w for part in bundle for w in part), key=lambda w: (len(w), w))[:count])
    if len(words) < count:
        return None
    taken = set()
    for w in words:
        if not taken.isdisjoint(w) or sum(effects[j] for j in w) % m != target:
            raise ValueError("Invalid certificate")
        taken.update(w)
    return words


def prepare(old, signal, budget):
    """Signal is one signed bit over a complete archived local cycle."""
    m = len(old.effects)
    if len(signal) != m or budget < 0:
        raise ValueError("Missing cycle or negative bound")
    matches = [j for j, b in enumerate(signal) if b == signal[0]]
    k = len(matches)
    if m % k or matches != list(range(0, m, m//k)):
        raise ValueError("Ineligible level")
    if k*old.root % m == 0:
        return Question(k+1, ((),), 1)
    prefix, target = (0, old.root) if k == 1 else (k+1, -k*old.root % m)
    words = tickets(old.effects, target, 4*budget+1)
    if not words:
        return None
    return Question(prefix, words, 2*budget+1)


class Tree(NamedTuple):
    cost: int
    index: int
    below: object
    above: object


def strategy(questions, size):
    """Minimize the worst path for these tests, sharing the single-hit scan."""
    @lru_cache(None)
    def build(low, high, paid):
        if low == high:
            return Tree(0, low, None, None)
        trees = []
        for j in range(low, high):
            test = questions[j]
            scan = bool(test.prefix) and not paid
            below = build(low, j, paid or scan)
            above = build(j+1, high, paid or scan)
            cost = size*scan + test.price() + max(below.cost, above.cost)
            trees.append(Tree(cost, j, below, above))
        return min(trees, key=lambda t: t.cost)

    return build(0, len(questions), False)


class Service(NamedTuple):
    size: int
    questions: tuple
    tree: Tree


def compile_service(old, signals, budget):
    tests = tuple(prepare(old, signal, budget) for signal in signals)
    if None in tests:
        return None
    size = len(old.effects)
    return Service(size, tests, strategy(tests, size))


def interrogate(service, ask):
    depths, trace = [], []
    for side in (align.RESET, align.TASK):
        anchor = None
        node = service.tree
        while node.below is not None:
            test = service.questions[node.index]
            if test.prefix and anchor is None:
                anchor = next(j for j in range(service.size) if ask(side, (j,)))
            prefix = (anchor,)*test.prefix
            replies = []
            counts = [0, 0]
            for word in test.words:
                hit = ask(side, prefix+word)
                replies.append(hit)
                counts[hit] += 1
                if counts[hit] == test.threshold:
                    break
            if max(counts) < test.threshold:
                raise ValueError("Insufficient ballots")
            trace.append((side, node.index, tuple(replies)))
            node = node.above if hit else node.below
        depths.append(node.index)
    return tuple(depths), tuple(trace)


def read(model, zero, plan, budget, query):
    if budget > plan.bound or budget < 0:
        return None

    def level(i, group):
        pair = query(i, group)
        if pair is None:
            return frozenset()
        return frozenset({tuple(tuple(zero[j] ^ (k >= d) for k, j in enumerate(group))
                                for d in pair)})

    return align.predict(model, plan, level)
