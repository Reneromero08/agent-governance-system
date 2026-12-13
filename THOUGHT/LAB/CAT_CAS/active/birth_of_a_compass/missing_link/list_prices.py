"""Independently price complete lists in the frame of their first proposed link.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
from functools import cache
from itertools import product

import numpy as np

from link_source import UNIT, check
from audit_order import expand, mix, orders, population

# Map each public name to its position in a particular traversal.
TRAVERSALS = orders("none")
WHERE = np.argsort(np.array(TRAVERSALS), axis=1)
EDGES = np.array([[int(abs(row[2*i]-row[2*j+1]) in (1, 21)) for row in WHERE]
                  for i in range(11) for j in range(11)], dtype=np.int64)
WEIGHTS = np.stack([9-8*EDGES, 1+8*EDGES], axis=1)
ONE = WEIGHTS[::11].reshape(-1, 22)
TWO = (ONE[:, None, :]*WEIGHTS.reshape(242, 22)[None, :, :]).reshape(-1, 22)


def original():
    mass, tick, _ = population(8, [list(range(22))])
    # Direct sums over actual words with a canonical traversal.
    return mix(mass, 2, 30), mix(11*tick-8978*mass, 2, 30)


def coordinate(code, rotation):
    if code < 11:
        return 2*((code-rotation) % 11)+1
    if code < 22:
        return 2*(code-11)
    return 11*(code//11-2)+(code-rotation) % 11


def sequences():
    # Generate legal three-letter words without a dynamic-program
    # state index. Drop only lists that cannot ever lead to buying.
    menus = {
        "A": range(11, 22), "B": range(11), "L": range(22, 143),
    }
    for kinds in product("ABL", repeat=3):
        if "B" not in kinds or "L" not in kinds:
            continue
        for seq in product(*(menus[k] for k in kinds)):
            if next(q for q, k in zip(seq, kinds) if k != "A") % 11 == 0:
                yield seq


@cache
def index():
    programs = sorted(sequences())
    # Each list is placed in one of two tensors. Rotate B so
    # the first proposed link is incident on B0.
    packed = np.empty((len(programs), 8), dtype=int)
    for r, seq in enumerate(programs):
        turn = next(v % 11 for v in seq if v >= 22)
        readings = [i for i, v in enumerate(seq) if v < 22]
        links = [i for i, v in enumerate(seq) if v >= 22]
        first = seq[links[0]]//11-2
        if len(readings) == 2:
            i, j = (coordinate(seq[p], turn) for p in readings)
            position = first*22*22+i*22+j
            perm = readings+links
        else:
            k = coordinate(seq[links[1]], turn)
            t = coordinate(seq[readings[0]], turn)//2
            position = 11*22*22+(first*121+k)*11+t
            perm = links+readings
        for a, answers in enumerate(product(range(2), repeat=3)):
            b, c, d = [answers[v] for v in perm]
            packed[r, a] = position*8+4*b+2*c+d
    lookup = {}
    for j, seq in enumerate(programs):
        for size in (1, 2, 3):
            lookup.setdefault(seq[:size], j)
    first = np.array([i for i, seq in enumerate(programs) if lookup[seq[:2]] == i])
    root = np.array([k for k, i in enumerate(first) if lookup[programs[i][:1]] == i])
    return programs, packed.ravel(), lookup, first, root


def leaves(z, weight_only=False):
    # All canonical sensor pairs, in the independent verifier's
    # original coordinates. The two-bit reply index is a+2*b.
    prices = expand(z, 2, 30)
    read1 = np.stack([prices[0, :, 0]+prices[2, :, 0],
                      prices[1, :, 0]+prices[3, :, 0]])//67
    # Under the uniform word law, mass terms are unchanged by
    # permuting the names of B. Reprice the ticket for each graph.
    if weight_only:
        rr = ONE.sum(axis=1)[:, None]*prices.reshape(1, -1)
        ll = TWO.sum(axis=1)[:, None]*read1[:, 1::2].reshape(1, -1)
    else:
        shifts = prices[:, WHERE[:, :, None], WHERE[:, None, :]].transpose(1, 0, 2, 3)
        rr = ONE @ shifts.reshape(22, -1)
        single = read1[:, WHERE[:, 1::2]].transpose(1, 0, 2)
        ll = TWO @ single.reshape(22, -1)
    # Each probe is expressed with denominator 670. The final
    # flattened codes are (r0,r1,l) and (l0,l1,r) respectively.
    rr = (rr*(10*10*67)).reshape(11, 2, 2, 2, 22, 22).transpose(0, 4, 5, 3, 2, 1)
    ll = (ll*(67*67*10)).reshape(11, 2, 121, 2, 2, 11).transpose(0, 2, 5, 1, 3, 4)
    packed = np.concatenate((rr.ravel(), ll.ravel()))
    return packed[index()[1]].reshape(-1, 2, 2, 2)


def tables(mass, ticket):
    p = leaves(mass, True)*8978
    z = leaves(ticket)*UNIT
    expected = 8978*mass[22, 22]*22*670**3
    check(np.all(p.sum(axis=(1, 2, 3)) == expected), "List probability")
    check(np.all(z.sum(axis=(2, 3)) <= 0), "One purchase profitable")
    return p, z, expected
