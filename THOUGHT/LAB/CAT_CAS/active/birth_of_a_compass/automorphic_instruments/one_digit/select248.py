"""Select a pre-measurement set of observers by exhaustive joint coverage.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh select248.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""
from itertools import combinations, product
from math import comb

from bound235 import pins
from design248 import design
from peel227 import encoded, mode, need, save

FAMILIES = ("single", "xor", "ordered", "union")
WIDTH = 14
ACTIVE = (0, 1, 2)  # abstract slots, transported after the selection
PLAN = "selected248.json"
INPUTS = ("PLAN248.md", "select248.py", "design248.py", "join248.py")


def monotone():
    for values in product((0, 1), repeat=7):
        f = (0,) + values
        if all(not f[a] or f[a | b] for a in range(8) for b in (1, 2, 4)):
            yield f


def gates():
    spare = [1 << i for i in range(3, WIDTH)]
    for a in spare:
        yield "single", a, 0
    for a, b in combinations(spare, 2):
        yield "xor", a, b
        yield "ordered", a, b
        yield "ordered", b, a


def trigger(kind, u, v, m):
    if kind == "xor":
        return bool(m & u) != bool(m & v)
    return bool(m & u) and not (m & v)


def requirements(library):
    # Store groups of observer pairs. At least one pair per group must be
    # selected together. Single observers only see incomparable requests.
    masks = [m for block in library for m in block]
    n = len(masks)
    need(len(set(masks)) == n, "Duplicated probe")
    links = [(1 << i, 1 << j, (1 << (i//3)) | (1 << (j//3)))
             for i, x in enumerate(masks) for j, y in enumerate(masks)
             if x != y and x & y == x]
    need(all(k.bit_count() == 2 for _, _, k in links), "Comparable local probes")
    clean = {f: sum(f[m & 7] << i for i, m in enumerate(masks)) for f in monotone()}
    covers = {}
    rules = {g: set() for g in FAMILIES}
    for kind, u, v in gates():
        for a in (1, 2, 4):
            flip = sum(1 << j for j, m in enumerate(masks)
                       if m & 7 == a and trigger(kind, u, v, m))
            for f, raw in clean.items():
                # A replacement has only one other possible reply at this
                # anchor. A gain can reverse on a second spare or a failed pair.
                if not any(f):
                    continue
                if not f[a] and kind == "single" and all(f[a | b] for b in (1, 2, 4) if b != a):
                    continue
                y = raw ^ flip
                if y not in covers:
                    covers[y] = frozenset(k for lo, hi, k in links if lo & y and not hi & y)
                need(covers[y], "Library misses a possible reversal")
                rules[kind].add(covers[y])
                rules["union"].add(covers[y])
    return rules


def lower(family):
    # Nonminimal singleton probes must turn on every allowed fault.
    n = WIDTH - 3
    if family == "single":
        return 3 * 2 + 3
    if family == "xor":
        k = (n-1).bit_length()
        need(n-1 > 2**(k-1), "The unique-maximum argument needs more addresses")
    else:
        k = 1
        while comb(k, k//2) < n:
            k += 1
    return 3 * (k+2) + (3 if family == "union" else 0)


def select():
    library = sorted({tuple(sorted(group)) for g in FAMILIES
                      for group in design(WIDTH, ACTIVE, g)})
    need(all(len(group) == 3 for group in library), "Wrong observer capacity")
    rules = requirements(library)
    pairsets = set().union(*rules.values())
    # Use one integer bit per requirement. Combine only pairs with both
    # endpoints in the team. Two individually useless logs can be sufficient.
    edges = {}
    targets = dict.fromkeys(FAMILIES, 0)
    for i, clause in enumerate(sorted(pairsets, key=lambda c: tuple(sorted(c)))):
        for p in clause:
            edges[p] = edges.get(p, 0) | (1 << i)
        for g in FAMILIES:
            if clause in rules[g]:
                targets[g] |= 1 << i
    best = {}
    counts = dict.fromkeys(FAMILIES, 0)
    costs = [sum(m.bit_count() for m in block) for block in library]
    for s in range(1 << len(library)):
        hit = 0
        for pair, cover in edges.items():
            if pair & s == pair:
                hit |= cover
        for g in FAMILIES:
            if hit & targets[g] != targets[g]:
                continue
            counts[g] += 1
            ids = tuple(i for i in range(len(library)) if s >> i & 1)
            key = (len(ids), sum(costs[i] for i in ids), ids)
            if g not in best or key < best[g]:
                best[g] = key
    teams = {}
    for g, (size, presses, ids) in best.items():
        need(3*size == lower(g), "Library fails to attain independent floor")
        teams[g] = dict(ids=ids, questions=3*size, presses=presses,
                        sufficient_teams=counts[g], requirements=len(rules[g]),
                        lower=lower(g))
    need(set(teams) == set(FAMILIES), "No solution")
    return dict(inputs=pins(*INPUTS), width=WIDTH, library=library, teams=teams,
                tested=1 << len(library), profiles=len(list(monotone())))


if __name__ == "__main__":
    write = mode()
    result = select()
    print(result["tested"], result["teams"])
    save(PLAN, encoded(result), write)
