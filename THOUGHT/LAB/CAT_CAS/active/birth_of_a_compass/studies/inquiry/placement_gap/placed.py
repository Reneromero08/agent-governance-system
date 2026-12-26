"""Anonymous calibration, constructive purchases and separate pair witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 distinguish knowing the price from knowing where to pay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting
"""
from functools import reduce
from operator import or_
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"blind_supports"))
from evidence import (SYMBOLS, Ledger, Loan, Purchase, bench, check, packed, parts,
                      intervals, paths, sample, verify)
from controls import physical
from resolve import solve


def fixture(m, seed, loan):
    """A fixed transcript. There is no probabilistic model for these readings."""
    check(m >= 4 and m % 2 == 0 and m+1 <= SYMBOLS, "Size")
    rng = Random(seed)
    names = rng.sample(range(2, m+2), m)
    a, b = (rng.sample(range(SYMBOLS), m+1) for _ in range(2))
    replies = []
    for x, i in enumerate(names, 1):
        for symbol in (a[x-1], a[x]):
            replies.extend([(0, i, symbol)]*2)
        replies.extend([(1, i, b[x % 2])]*2)
        if x in (1, m):
            replies.extend([(1, i, b[2])]*2)
        else:
            replies.append((1, i, b[x+1]))
    rng.shuffle(replies)
    ledger = Ledger(m, 1)
    for p, i, x in loan.carry(replies):
        ledger.add(p, i, x)
    check(len(replies) == 7*m+2, "Calibration size")
    return ledger


def order(ledger):
    lines = paths(ledger.table(0), 0, ledger.peers)
    check(len(lines) == 1, "Expected one observed path")
    return lines[0]


def repeat(ledger, name, loan):
    """Favorable continuation, one more copy of the singly seen symbol."""
    counts = ledger.cells[1, name]
    rare, = [x for x in counts if counts[x] == 1]
    ledger.add(*loan.carry([1, name, rare]))


def baseline(ledger):
    """The unique zero-substitution explanation in this family."""
    table = ledger.table(0)
    for i in ledger.peers:
        table[1][i] = sum(4 << x for x in ledger.cells[1, i])
    return table


def replace(table, i, support):
    row = table[1].copy()
    row[i] = support
    return [table[0], row, *table[2:]]


def witness(ledger, edge):
    """One actual world forces this pair, independently of the other pairs."""
    table = baseline(ledger)
    i, j = edge
    if i not in ledger.unresolved(1):
        i, j = j, i
    check(i in ledger.unresolved(1), "No changeable endpoint")
    common = ledger.envelope[1, j][0]
    fixed = ledger.envelope[1, i][0]
    check(fixed.bit_count() == 1 and common, "No forced neighbor letter")
    alternative = fixed | (common & -common)
    missed = sum(count for x, count in ledger.cells[1, i].items()
                 if not (4 << x) & alternative)
    check(missed == 1, "Incompatible witness")
    changed = replace(table, i, alternative)
    check(all(row[i] & row[j] for p, row in enumerate(changed) if p not in edge),
          "Missing pair conflict")
    return i, alternative


def install(table, f, paid, blocks, root, loan):
    low = sorted(set(range(2, len(table)))-set(paid))
    screens = list(paid)+[0, 1]
    stock = [2*f+1+int(i in screens) for i in range(len(table))]
    letters = [[table[p][i] for i in low] if p < 2 else [] for p in range(len(table))]
    plan = Purchase(*loan.carry((f, stock, 0, 1, screens, low, root, letters)))
    proof = dict(excluded=paid, disjoint=blocks)
    depth = verify(table, plan, proof)
    return plan, depth


def construct(table, f, line, paid, blocks, loan):
    """One paid vertex, or first h even vertices of the observed path."""
    def ask(p, no, yes, child):
        if not no or not yes:
            return child(no or yes)
        mask = reduce(or_, (table[p][i] for i in yes))
        return [p, mask, child(no), child(yes)]

    def encode(group):
        if len(group) == 1:
            return ["peer", group[0]]
        cut = len(group)//2
        return ask(0, group[:cut], group[cut:], encode)

    def parity(group):
        # The isolated prefix in a shared purchase needs no B reply.
        if len(parts(table[0], group)) == len(group):
            return encode(group)
        classes = parts(table[1], group)
        check(len(classes) <= 2, "More than two parity components")
        return ask(1, classes[0], [] if len(classes) == 1 else classes[1], encode)

    cut = line.index(paid[-1])
    prefix = [i for i in line[:cut] if i not in paid]
    suffix = line[cut+1:]
    return install(table, f, paid, blocks, ask(0, prefix, suffix, parity), loan)


def common(ledger, f, loan):
    line = order(ledger)
    u = len(ledger.unresolved(1))
    check(set(ledger.unresolved(1)) == set(line[1:u+1]), "Confirmations outside suffix")
    h = 1+u//2
    paid = line[1:2*h:2]
    blocks = [line[j:j+2] for j in range(0, 2*h, 2)] if u else [line]
    witnesses = [witness(ledger, b) for b in blocks] if u else []
    plan, depth = construct(ledger.table(1), f, line, paid, blocks, loan)
    return plan, dict(blocks=blocks, witnesses=witnesses, depth=depth, paid=paid)


def arbitrary(ledger, f, loan):
    """Any confirmation mask. Fit a dyadic prefix per surviving A component."""
    table, line = ledger.table(1), order(ledger)
    unclear = set(ledger.unresolved(1))
    blocks = []
    for i, j in zip(line, line[1:]):
        if blocks and i == blocks[-1][-1]:
            continue
        if i in unclear or j in unclear:
            blocks.append([i, j])
    if not blocks:
        blocks = [line]
    check(blocks == packed(table[1], intervals([line])), "Packing cross-check")
    examples = [witness(ledger, b) for b in blocks] if unclear else []
    paid = [group[-1] for group in blocks]
    kept = [i for i in line if i not in paid]
    groups = parts(table[0], kept)
    layout = []
    for group in groups:
        check(len(group) == 1 or unclear.isdisjoint(group), "Unscreened edge")
        # One B reply inside the component splits the parities.
        need = ((len(group)-1)//2).bit_length()
        layout.append((1 << need, group))
    words, offsets = 0, {}
    for size, group in sorted(layout, reverse=True):
        check(words % size == 0 and size <= len(group), "Alignment")
        for i in group:
            offsets[i] = words
        words += size
    check(words <= 1 << (f+1), "Prefix budget")

    def node(p, yes, left, right):
        return [p, reduce(or_, (table[p][i] for i in yes)), left, right]

    def inner(pool):
        if len(pool) == 1:
            return ["peer", pool[0]]
        cut = len(pool)//2
        return node(0, pool[cut:], inner(pool[:cut]), inner(pool[cut:]))

    def outer(pool, bits):
        if len({offsets[i] for i in pool}) == 1:
            if len(pool) == 1:
                return inner(pool)
            odd, even = parts(table[1], pool)
            return node(1, even, inner(odd), inner(even))
        check(bits > 0, "Components collided")
        hi = [i for i in pool if offsets[i] >> (bits-1) & 1]
        lo = [i for i in pool if i not in hi]
        if not hi or not lo:
            return outer(hi or lo, bits-1)
        return node(0, hi, outer(lo, bits-1), outer(hi, bits-1))

    plan, depth = install(table, f, paid, blocks, outer(kept, f+1), loan)
    return plan, dict(depth=depth, blocks=blocks, witnesses=examples, paid=paid)
