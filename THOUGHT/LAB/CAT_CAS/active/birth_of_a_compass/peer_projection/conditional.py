"""A deferred coordinate code and matching purchase for reciprocal full supports.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer adaptive measurements when signals have no shared reference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous synthetic panels with calibrated supports and private markers
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from project import check, partition
from planner import finish


@dataclass
class Grid:
    f: int
    stock: list
    first: int
    second: int
    peers: list
    words: list
    columns: list
    routes: list


def encode(items, width, private=False):
    masks = [2 if private else 0]*width
    for letter, word in items:
        for b in range(width):
            if word >> b & 1:
                masks[b] |= letter
    return masks


def signal(masks, letter):
    return sum(1 << b for b, test in enumerate(masks) if test & letter)


def design(table, f, loan):
    axes, peers = partition(table)
    check(f >= 1 and len(axes) == 2 and len(peers) >= 3, "Outside the square model")
    check(len({tuple(table[p][i] for p in axes) for i in peers}) == len(peers),
          "Repeated location")
    size = (1 << (f+1))+1
    for p, q in (axes, axes[::-1]):
        check(table[p][q].bit_count() == size and
              all(table[p][q] & table[p][i] for i in peers), "Incomplete support")
    # Select the first observer whose delayed signal needs fewer bits.
    degree, p, q = min((max(Counter(table[q][i] for i in peers).values()), p, q)
                       for p, q in (axes, axes[::-1]))
    width = 2*f+2
    stock = [width-1]*len(table)
    stock[p], stock[q] = width+int(degree == size), width
    masks = (sum(1 << b for b in positions)
             for positions in combinations(range(width), f+1))
    tags = [(y, next(masks)) for y in sorted({table[q][i] for i in peers})]
    columns = encode(tags, width, True)
    routes = []
    for y, code in tags:
        available = sorted(table[p][i] for i in peers if table[q][i] == y)
        routes.append([code, encode(((x, j) for j, x in enumerate(available)), stock[p]-f-1)])
    words = [[table[p][i], signal(columns, table[q][i])] for i in peers]
    return Grid(*loan.carry((f, stock, p, q, peers, words, columns, routes)))


def respond(plan, answer):
    f, p, q = plan.f, plan.first, plan.second
    for r in range(f+1):
        if answer(p, 3):
            live = [(p, f-r)]+[(i, f-1) for i in [q]+plan.peers]
            return finish(answer, live, p)
    code = sum(answer(q, mask) << j for j, mask in enumerate(plan.columns))
    h = code.bit_count()
    cost = min(h, len(plan.columns)-h)
    if cost <= f:
        label = 2*q+int(h > f)
        if cost == 0:
            return label
        return finish(answer, [(i, cost-1) for i in plan.peers], q, label, f-cost)
    tests = dict(plan.routes).get(code, [])
    bits = sum(answer(p, mask) << j for j, mask in enumerate(tests))
    live = []
    for i, (x, word) in zip(plan.peers, plan.words, strict=True):
        d = (word ^ code).bit_count() + (signal(tests, x) ^ bits).bit_count()
        if d <= f:
            live.append((i, f-d))
    check(live, "Unreachable transcript")
    return finish(answer, live, max(live, key=lambda t: t[1])[0])
