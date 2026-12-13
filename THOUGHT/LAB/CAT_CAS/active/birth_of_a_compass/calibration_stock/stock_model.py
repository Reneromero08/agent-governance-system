"""Build a conflict graph and a deployment policy using only calibrated supports.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 trade reliable calibration for installed copies while leaving the wiring hidden
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"wiring_invariance"
sys.path.insert(0, str(PRIOR))
from wire import (Bench, Calibration, Instruments, Panel, bench, bits,
                  calibration_leaves, compiler, insist, pop, synthesize)


def supports(p, worlds):
    """Entry [q][i] is a mask of possible letters of i at q, 0 and 1 private."""
    edge = [sum(4 << k for k, size in enumerate(masks) if worlds & size)
            for masks in p.levels]
    return tuple(tuple(3 if i == q else edge[p.index[i, q]] for i in p.names)
                 for q in p.names)


def links(table):
    """Edges here are the *complement* of conflicts. Store every witness."""
    result = {}
    for i, j in combinations(range(len(table)), 2):
        witnesses = tuple(q for q, row in enumerate(table)
                          if q not in (i, j) and not row[i] & row[j])
        if witnesses:
            result[i, j] = witnesses
    return result


def independent(edge, names, size):
    return (group for group in combinations(names, size)
            if all(pair in edge for pair in combinations(group, 2)))


def choose(table, old=None, fixed=False):
    """Maximize the number kept at base stock, then minimize relocations."""
    edge = links(table)
    names = tuple(range(len(table)))
    keep = old if old is not None else names
    for r in range(len(names)//2, 0, -1):
        candidates = independent(edge, keep if fixed else names, r)
        best = min(candidates, key=lambda group: sum(i not in keep for i in group), default=None)
        if best is not None:
            return best
    raise ValueError("Empty roster")


def build(table, low, *, equal=True, width=None):
    """Eliminate families with a spare copy, then use at most one test per receiver.

    The small policy format uses a single byte for a receiver or answer
    (128 plus the label). Query bytes are followed by a predicate mask
    and the two child programs, in order of increasing reply bit.
    """
    n = len(table)
    insist(0 < n <= 64 and low and len(set(low)) == len(low), "Invalid placement")
    width = width or n
    insist(n % width == 0 and width & (width-1) == 0, "Expected perfect blocks")

    def answer(label):
        return bytes([128+label])

    def ask(q, mask, zero, one):
        return bytes([q, mask])+zero+one

    def private(i):
        return ask(i, 2, answer(2*i), answer(2*i+1))

    @lru_cache(None)
    def narrow(live, free):
        # Each setting is a bit. A previously queried low family
        # has at most one of its two settings left on this branch.
        if len(live) == 1:
            return answer(live[0])
        groups = sorted({x//2 for x in live})
        if len(groups) == 1:
            i, = groups
            return private(i) if free >> i & 1 else None
        options = []
        for q in bits(free):
            if q//width != groups[0]//width:
                continue
            ext = [i for i in groups if i != q]
            if len(ext) < 2:
                continue
            # On four external sizes we may need two versus two.
            for m in range(1, 1 << (width.bit_length()-2)):
                test = m << 2
                yes, no = [], []
                for i in ext:
                    allowed = table[q][i]
                    if allowed & test:
                        yes.append(i)
                    if allowed & ~test:
                        no.append(i)
                if len(no) == len(ext) or len(yes) == len(ext):
                    continue
                if equal and len(no)+len(yes) != len(ext):
                    continue
                # Private tokens go their separate ways if q is low.
                a = tuple(x for x in live if x == 2*q or x//2 in no)
                b = tuple(x for x in live if x == 2*q+1 or x//2 in yes)
                options.append((max(len(a), len(b)), q, test | 2, a, b))
        for _, q, mask, a, b in sorted(options):
            rest = free ^ (1 << q)
            left = narrow(a, rest)
            if left:
                right = narrow(b, rest)
                if right:
                    return ask(q, mask, left, right)
        return None

    groups = [tuple(x for i in low if i//width == g for x in (2*i, 2*i+1))
              for g in range(n//width)]
    full = (1 << n)-1
    code = narrow(groups[-1], full)
    for g in reversed(range(len(groups)-1)):
        # In the repeated example receiver 6 is outside both triangles.
        # Its unused copy can identify its block before any local tests.
        q = width*g+6
        insist(q not in low, "Missing routing spare")
        local = narrow(groups[g], full ^ (1 << q))
        if not local or not code:
            return None
        code = ask(q, (1 << (width.bit_length()+1))-4, code, local)
    narrow.cache_clear()
    if not code:
        return None
    for i in reversed(range(n)):
        if i not in low:
            code = ask(i, 3, code, private(i))
    return code
