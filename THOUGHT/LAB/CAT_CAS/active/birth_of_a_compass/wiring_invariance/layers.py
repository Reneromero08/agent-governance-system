"""Extend a no-error policy with layers of private tests for any fault allowance.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations

from traces import repair, switching
from wire import Answer, bits, calibration_leaves, insist


def noiseless(p, worlds, stock):
    """Construct a shared tree. For each live label keep only unanimous questions."""
    rows = [[p.readings(w, x//2, x%2) for w in bits(worlds)] for x in range(16)]
    questions = []
    for j in p.names:
        for mask in range(2, 32, 2):
            yes, no = 0, 0
            for x, copies in enumerate(rows):
                signs = {mask >> row[j] & 1 for row in copies}
                if signs == {0}:
                    no |= 1 << x
                if signs == {1}:
                    yes |= 1 << x
            questions.append((j, mask, no, yes))

    @lru_cache(None)
    def search(live, bank, d):
        if live.bit_count() == 1:
            return bytes([128+live.bit_length()-1])
        actions = []
        for j, mask, no, yes in questions:
            a, b = no & live, yes & live
            size = max(a.bit_count(), b.bit_count())
            if bank[j] and a and b and (a | b) == live and size <= 1 << (d-1):
                actions.append((size, j, mask, a, b))
        for _, j, mask, a, b in sorted(actions):
            rest = bank[:j]+(bank[j]-1,)+bank[j+1:]
            left = search(a, rest, d-1)
            if left:
                right = search(b, rest, d-1)
                if right:
                    return bytes((j, mask))+left+right
        return None

    code = search(65535, stock, 5)
    search.cache_clear()
    insist(code, "Missing five-reply base case")
    return code


def decode(code, stock):
    words = iter(code)

    def visit(bank, depth):
        j = next(words)
        if j >= 128:
            return Answer(j-128, 1, 1)
        mask = next(words)
        insist(j < 8 and 0 < mask < 31 and bank[j] and depth, "Base program overrun")
        rest = bank[:j]+(bank[j]-1,)+bank[j+1:]
        return j, stock[j]-bank[j], mask, visit(rest, depth-1), visit(rest, depth-1)

    tree = visit(stock, 5)
    insist(next(words, None) is None, "Trailing program")
    return tree


def markers(f):
    """All private marker blocks have the same layout in every wiring."""
    expected = [sum(1 << (16*r+x) for r in range(f)) for x in range(16)]
    counts = Counter()
    for x, base in enumerate(expected):
        for n in range(f+1):
            for flips in combinations(range(16*f), n):
                received = base ^ sum(1 << j for j in flips)
                total = received.bit_count()
                hits = [(received & block).bit_count() for block in expected]
                d = [total+f-2*h for h in hits]
                insist(d[x] == n, "Wrong discrepancy")
                near = [i for i, cost in enumerate(d) if cost < f]
                if near:
                    insist(near == [x], "Incorrect early answer")
                    counts["early"] += 1
                else:
                    insist(n == f, "Fault remains at fallback")
                    counts["fallback"] += 1
    return counts


def extend(p, lab, tree, original):
    repaired = repair(p, tree)
    digest, summary = sha256(), Counter()
    for w, _ in calibration_leaves(p, repaired, lab):
        bank, = {original[k][1] for k in bits(w)}
        stock = tuple(n-2 for n in bank)
        insist(sum(stock) == 12 and min(stock) == 1, "Wrong base stock")
        code, = lab.rig.store((noiseless(p, w, stock),))
        digest.update(bytes(stock)+code)
        policy = decode(code, stock)
        charts = [lab.charts[k] for k in bits(w)]
        for x in range(16):
            for row in (chart[x] for chart in charts):
                active = [2*i+u for i in p.names for u in (0, 1) if row[i] == u]
                insist(active == [x], "Markers reveal something else")
            cases = list(switching(policy, charts, x, None))
            insist(len(cases) == 1 and cases[0][1] == x, "Base tree is not invariant")
            summary[len(cases[0][0])] += len(charts)
    insist(sum(summary.values()) == 5040, "Incomplete base")
    return dict(depths=summary, sha256=digest.hexdigest(), markers={f: markers(f) for f in range(4)})
