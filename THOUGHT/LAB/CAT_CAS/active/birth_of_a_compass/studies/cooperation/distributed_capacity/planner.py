"""Infer coordinate receivers and schedule their predicates under faults.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn the order and cost of using complementary observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"observer_capacity"))
from capacity import capacity, check


@dataclass
class Record:
    axes: tuple
    peers: tuple
    alphabets: dict
    origin: tuple
    edges: set


def infer(table):
    """Return a public witness or decline. No generator metadata is passed."""
    n = len(table)
    axes = []
    for p, row in enumerate(table):
        if len(row) != n or row[p] != 3:
            return None
        outside = {value for i, value in enumerate(row) if i != p}
        if any(v <= 0 or v & 3 for v in outside):
            return None
        if len(outside) > 1:
            axes.append(p)
        elif not outside or next(iter(outside)).bit_count() != 1:
            return None
    peers = tuple(i for i in range(n) if i not in axes)
    if len(axes) < 2 or not peers:
        return None
    words = {tuple(table[p][i] for p in axes) for i in peers}
    if len(words) != len(peers):
        return None
    alphabets, edges, fixed = {}, set(), {}
    for p in axes:
        alphabet = sorted({table[p][i] for i in peers})
        if len(alphabet) % 2 or any(v.bit_count() != 1 for v in alphabet):
            return None
        alphabets[p] = alphabet
        for q in axes:
            if p == q:
                continue
            value = table[p][q]
            if value == sum(alphabet):
                edges.add((q, p))
            elif value not in alphabet or fixed.setdefault(p, value) != value:
                return None

    def change(word, j, v):
        return word[:j]+(v,)+word[j+1:]

    # Every allowed origin differs at exactly one position from some peer.
    for word in sorted(words):
        for j, p in enumerate(axes):
            for v in alphabets[p]:
                if v == word[j]:
                    continue
                origin = change(word, j, v)
                if any(q in fixed and origin[t] != fixed[q] for t, q in enumerate(axes)):
                    continue
                if all(change(origin, t, w) in words for t, q in enumerate(axes)
                       for w in alphabets[q] if w != origin[t]):
                    return Record(tuple(axes), peers, alphabets, origin, edges)
    return None


@cache
def widths(k, f):
    b = 2*f+2
    while capacity(b, f) < k:
        b += 1
    h = max(2*f+2, f+1+(k-1).bit_length())
    check(b <= h, "Screening was cheaper")
    return b, h


def schedule(record, f):
    """Choose a minimum weight feedback vertex set by subset enumeration."""
    axes = record.axes
    preds = {i: {q for q, j in record.edges if i == j} for i in axes}
    charge = {}
    for i in axes:
        b, h = widths(len(record.alphabets[i]), f)
        charge[i] = h-b
    candidates = (s for d in range(len(axes)+1) for s in combinations(axes, d))
    for screen in sorted(candidates, key=lambda s: sum(charge[i] for i in s)):
        left = set(axes)-set(screen)
        order = []
        while left:
            first = next((p for p in sorted(left) if not preds[p] & left), None)
            if first is None:
                break
            order.append(first)
            left.remove(first)
        if not left:
            return screen, tuple(order)
    raise ValueError("No schedule")


@dataclass
class Policy:
    f: int
    stock: list
    peers: list
    screen: list
    order: list
    tests: list    # per receiver, masks of the non-membership predicates
    words: list    # per ordinary peer, signature in order then screen order


def design(table, record, f, loan):
    """The transmitted policy needs no geometry or hidden labels at run time."""
    screen, order = schedule(record, f)
    stock = [2*f+1]*len(table)
    tests = [[] for _ in table]
    for p in order+screen:
        letters = record.alphabets[p]
        stock[p] = widths(len(letters), f)[p in screen]
        length = stock[p]-(f+1 if p in screen else 0)
        choices = (w for w in range(1 << length)
                   if p in screen or f < w.bit_count() < length-f)
        masks = [0 if p in screen else 2]*length
        for letter in letters:
            number = next(choices)
            for j in range(length):
                if number >> j & 1:
                    masks[j] |= letter
        tests[p] = masks
    words = [sum(int(bool(table[p][i] & mask)) << j for j, (p, mask) in
                 enumerate((p, mask) for p in order+screen for mask in tests[p]))
             for i in record.peers]
    return Policy(*loan.carry((f, stock, record.peers, screen, order, tests, words)))


def finish(answer, live, last, fixed=None, delta=0):
    """Ask separate private indicators, then finish any exhausted tie honestly."""
    total, scores = 0, []
    for i, e in live:
        for x in (0, 1):
            ones = sum(answer(i, 1 << x) for _ in range(e+delta))
            scores.append((ones, 2*i+x))
            total += ones
    if fixed is not None and total < delta:
        return fixed
    for ones, label in scores:
        if 2*ones > total+delta:
            return label
    for i, _ in live:
        if i != last and answer(i, 3):
            return 2*i+answer(i, 2)
    if fixed is not None:
        return fixed
    return 2*last+answer(last, 2)


def respond(plan, answer):
    f = plan.f
    # Eliminate selected blockers before using any coordinate.
    for j, p in enumerate(plan.screen):
        for r in range(f+1):
            if answer(p, 3):
                others = plan.screen[j+1:]+plan.order+plan.peers
                live = [(p, f-r)]+[(i, f-1) for i in others if f]
                return finish(answer, live, p)

    received = offset = 0
    for j, p in enumerate(plan.order+plan.screen):
        masks = plan.tests[p]
        y = sum(answer(p, mask) << k for k, mask in enumerate(masks))
        received |= y << offset
        offset += len(masks)
        if p in plan.screen:
            continue
        w = y.bit_count()
        error = min(w, len(masks)-w)
        if error <= f:
            # The owner could be the target. Every other viable family
            # had to spend at least f+1-error flips on this block alone.
            fixed = 2*p+int(w > f)
            if not error:
                return fixed
            rest = plan.order[j+1:]+plan.peers
            return finish(answer, [(i, error-1) for i in rest], p, fixed, f-error)

    # Only ordinary families survive. At most one retains the full budget.
    live = [(i, f-(received ^ code).bit_count())
            for i, code in zip(plan.peers, plan.words, strict=True)
            if (received ^ code).bit_count() <= f]
    check(live, "Inconsistent transcript")
    last = max(live, key=lambda x: x[1])[0]
    return finish(answer, live, last)
