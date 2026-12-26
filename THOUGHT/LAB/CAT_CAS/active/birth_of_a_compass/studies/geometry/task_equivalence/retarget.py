"""Adapt a ten-reply address tree to commands using only calibrated local alphabets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routing.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from functools import cache
from itertools import combinations
from math import gcd
from typing import NamedTuple


ADDRESSES = tuple(x for x in range(64) if x % 32 != 31)
PAIRS = tuple(combinations(range(4), 2))


class Patch(NamedTuple):
    queries: dict
    stops: dict


class Template(NamedTuple):
    nodes: dict
    groups: dict
    patches: dict


class Chart(NamedTuple):
    columns: dict
    tokens: dict
    letters: dict


def align(g):
    """Embed the anonymous splits into a binary hierarchy and verify every letter."""
    families = frozenset(range(31))
    if len(g.pairs) != 31 or len(g.symbols) != 62:
        raise ValueError("Unexpected geometry")
    sets = {frozenset([p]) for p in families}
    for p, q in combinations(families, 2):
        a, b = (g.symbols[g.pairs[j][0]] for j in (p, q))
        sets.add(frozenset(j for j in families if a[j] != b[j]))

    columns = {}

    def assign(group, slots):
        if len(group) != len(slots):
            raise ValueError("Wrong split size")
        if len(slots) == 1:
            columns[slots[0]], = group
            return
        parts = [a for a in sets if a < group and not any(a < b < group for b in sets)]
        if len(parts) != 2 or parts[0] & parts[1] or parts[0] | parts[1] != group:
            raise ValueError("Missing binary split")
        for side, part in enumerate(sorted(parts, key=lambda s: (-len(s), min(s)))):
            assign(part, slots[side::2])

    assign(families, range(31))
    tokens = {x: g.pairs[columns[x % 32]][x//32] for x in ADDRESSES}
    letters = {}
    for p, column in columns.items():
        code = {}
        for x, token in tokens.items():
            level = gcd(64, x-p).bit_length()-1
            value = g.symbols[token][column]
            if code.setdefault(level, value) != value:
                raise ValueError("Inconsistent symbol")
        if len(set(code.values())) != len(code):
            raise ValueError("Aliased symbols")
        # The unpaired pivot never observes level four on a valid address.
        unused = sorted(set(range(7))-set(code.values()))
        code.update(zip(sorted(set(range(7))-code.keys()), unused, strict=True))
        letters[p] = tuple(code[j] for j in range(7))
    return Chart(columns, tokens, letters)


def options(i, old):
    """Keep the four low bits of the predicate unchanged outside this quartet."""
    yield old
    for side in range(2):
        for high in range(8):
            code = (old[1] & 15) | high << 4
            query = i+16*side, code
            if 0 < code < 127 and query != old:
                yield query


def patch(i, pair, nodes, groups):
    """Track only the four local settings, counting copies even on outside paths."""
    local = tuple(i+16*r for r in range(4))
    answers = tuple(local[pair[0]] if r in pair else x for r, x in enumerate(local))

    @cache
    def visit(path, lives, counts):
        # 2 = clean, 1 = used the error, 0 = impossible.
        live = {a for a, n in zip(answers, lives) if n}
        if live and i not in groups[path]:
            return None
        if len(live) <= 1 and groups[path] == {i}:
            return Patch({}, {path: next(iter(live), i)})
        node = nodes[path]
        if isinstance(node, int):
            return None if live else Patch({}, {})
        own = node[0] % 16 == i
        for p, code in options(i, node) if own else (node,):
            left = list(counts)
            if own:
                if not left[p//16]:
                    continue
                left[p//16] -= 1
            qs, stops = {}, {}
            if (p, code) != node:
                qs[path] = (p, code)
            flags = tuple(int(bool(code & gcd(64, x-p))) for x in local)
            for b in (0, 1):
                remaining = tuple(max(0, n-(flag != b)) for n, flag in zip(lives, flags))
                child = visit(path+str(b), remaining, tuple(left))
                if child is None:
                    break
                qs.update(child.queries)
                stops.update(child.stops)
            else:
                return Patch(qs, stops)
        return None

    result = visit("", (2,)*4, (3, 3))
    visit.cache_clear()
    if result is None:
        raise ValueError(("Failed local search", i, pair))
    return result


def build(tree):
    nodes, groups = {}, {}

    def index(path, node, live):
        groups[path] = frozenset(x % 16 for x in live)
        if isinstance(node, int):
            nodes[path] = node
            return
        t, code, *children = node
        p = t+15
        nodes[path] = p, code
        for bit, child in enumerate(children):
            costs = {x: n + (bool(code & gcd(64, x-p)) != bit) for x, n in live.items()}
            index(path+str(bit), child, {x: n for x, n in costs.items() if n <= 1})

    index("", tree, dict.fromkeys(ADDRESSES, 0))
    patches = {(i, pair): patch(i, pair, nodes, groups) for i in range(15) for pair in PAIRS}
    return Template(nodes, groups, patches)


def route(template, chart, plan):
    """Only the controller's witnessed choices and the calibrated chart enter here."""
    inverse = {token: x for x, token in chart.tokens.items()}
    shared = {}
    for a, b in plan.shared:
        x, y = inverse[a], inverse[b]
        i = x % 16
        if i != y % 16 or i in shared or i == 15 or plan.answers[a] != plan.answers[b]:
            raise ValueError("Invalid merge")
        shared[i] = tuple(sorted((x//16, y//16)))
    if set(plan.additions) != {chart.columns[i] for i in range(15) if i not in shared}:
        raise ValueError("Inventory disagrees with the chosen pairs")
    queries, stops = {}, {}
    for i, pair in shared.items():
        edit = template.patches[i, pair]
        queries.update(edit.queries)
        stops.update(edit.stops)

    def emit(path, counts):
        node = stops.get(path, queries.get(path, template.nodes[path]))
        if isinstance(node, int):
            return plan.answers[chart.tokens[node]]
        p, code = node
        q = chart.columns[p]
        mask = sum(1 << j for k, j in enumerate(chart.letters[p]) if code >> k & 1)
        j = counts[q]
        if j >= 3+int(q in plan.additions):
            raise ValueError("Exhausted inventory")
        counts[q] += 1
        children = [emit(path+b, counts) for b in "01"]
        counts[q] -= 1
        return (q, j, mask, *children)

    return emit("", [0]*31)



def shorten(tree, symbols, yes):
    """Stop as soon as one measured command works at every surviving token."""
    def visit(node, live):
        if isinstance(node, int) or not live:
            return node
        common = -1
        for x in live:
            common &= yes[x]
            if not common:
                break
        if common:
            return (common & -common).bit_length()-1
        p, j, code, *children = node
        bits = {x: code >> symbols[x][p] & 1 for x in live}
        tail = []
        for b, child in enumerate(children):
            candidates = {x: n-(bits[x] != b) for x, n in live.items() if n > (bits[x] != b)}
            tail.append(visit(child, candidates))
        return (p, j, code, *tail)

    return visit(tree, dict.fromkeys(range(len(yes)), 2))
