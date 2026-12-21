"""Induce questions and compile a conditional prediction program from observations.

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: python3 -B audit_questions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choosing informative experiments to recover a measurement partition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from functools import lru_cache
from itertools import combinations
from math import comb

STATES = range(16)
ALL = (1 << 15) - 1
POOL = [(a, b) for n in (1, 2) for a, b in combinations(list(combinations(STATES, n)), 2)]


def columns(tables):
    # A column is a bit mask over source possibilities, never a device ID.
    seen = set()
    for i, word in enumerate(zip(*tables)):
        for a, b in POOL:
            if len(a) == 1:
                mask = sum((t[a[0]] != t[b[0]]) << j for j, t in enumerate(word))
            else:
                x, y = a
                z, v = b
                mask = sum((not ((t[x] == t[z] and t[y] == t[v]) or
                                 (t[x] == t[v] and t[y] == t[z]))) << j
                           for j, t in enumerate(word))
            key = min(mask, ALL ^ mask)
            if key and key not in seen:
                seen.add(key)
                yield mask, [i, list(a), list(b)]


def fixed(cuts):
    m = min(5, len(cuts))
    n = comb(len(cuts), m)
    if n > 5000000:
        raise ValueError('fixed questionnaire cap')
    best, choice = 0, None
    for subset in combinations(range(len(cuts)), m):
        cells = [ALL]
        for i in subset:
            cells = [part for group in cells for part in (group & cuts[i], group & ~cuts[i])
                     if part]
        if len(cells) > best:
            best, choice = len(cells), list(subset)
    return dict(maximum=best, indices=choice, sets=n)


def plan(tables):
    tests = list(columns(tables))
    # Retain the first singleton representative even if an earlier
    # two-member comparison happened to induce the same cut.
    singles = {}
    for i, word in enumerate(zip(*tables)):
        for a, b in combinations(STATES, 2):
            mask = sum((t[a] != t[b]) << j for j, t in enumerate(word))
            if mask and mask != ALL:
                singles.setdefault(min(mask, ALL ^ mask), (mask, [i, [a], [b]]))
    direct = []
    for a, b in combinations((1, 2, 4, 8), 2):
        mask = sum((t[0][a] != t[0][b]) << j for j, t in enumerate(tables))
        direct.append((mask, [0, [a], [b]]))

    def terminal(group):
        return dict(output=list(tables[group.bit_length()-1][0]) if group.bit_count() == 1 else None)

    def exact(menu):
        @lru_cache(None)
        def solve(group, remaining):
            size = group.bit_count()
            if size == 1:
                return 0, terminal(group)
            if size > 1 << remaining:
                return None
            best = None
            for mask, q in menu:
                yes = group & mask
                if not yes or yes == group:
                    continue
                left = solve(group ^ yes, remaining-1)
                if left is None:
                    continue
                right = solve(yes, remaining-1)
                if right is None:
                    continue
                cost = size + left[0] + right[0]
                if best is None or cost < best[0]:
                    best = cost, dict(q=q, branches=[left[1], right[1]])
            return best
        for depth in range(4, 15):
            result = solve(ALL, depth)
            if result is not None:
                return result[1], dict(depth=depth, total=result[0], subproblems=solve.cache_info().currsize)
        return terminal(ALL), None

    def greedy(group, menu, balance):
        valid = [(m, q) for m, q in menu if 0 < group & m < group]
        if not valid:
            return terminal(group)
        m, q = min(valid, key=lambda e: abs(2*(e[0] & group).bit_count()-group.bit_count())
                   if balance else 0)
        return dict(q=q, branches=[greedy(g, menu, balance) for g in (group & ~m, group & m)])

    def static(group, chosen):
        if not chosen:
            return terminal(group)
        m, q = chosen[0]
        return dict(q=q, branches=[static(g, chosen[1:]) for g in (group & ~m, group & m)])

    cuts = [m for m, q in tests]
    oracle = fixed(cuts)
    live, meta = exact(tests)
    single, smeta = exact(list(singles.values()))
    policies = dict(live=live, fixed=static(ALL, [tests[i] for i in oracle['indices']]),
                    singleton=single, greedy=greedy(ALL, tests, True),
                    direct=greedy(ALL, direct, False))
    return policies, dict(cuts=cuts, oracle=oracle, live=meta, singleton=smeta)


def predict(tree, ask, budget):
    for _ in range(budget):
        if 'output' in tree:
            break
        tree = tree['branches'][ask(*tree['q'])]
    return tree.get('output')
