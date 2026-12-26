"""Learn an order and a binary question tree under partial overlaps.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price complementary measurements under partial overlap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"distributed_capacity"))
from planner import capacity, check, finish


@dataclass
class Shape:
    axes: tuple
    peers: tuple
    alphabets: dict
    origin: dict
    anchored: bool


def infer(table):
    """Find an anchor from its single-coordinate neighbors. No metadata enters."""
    axes = []
    for p, row in enumerate(table):
        if len(row) != len(table) or row[p] != 3:
            return None
        letters = {value for i, value in enumerate(row) if i != p}
        if not letters or any(v <= 0 or v & 3 for v in letters):
            return None
        if len(letters) > 1:
            axes.append(p)
        elif next(iter(letters)).bit_count() != 1:
            return None
    peers = tuple(i for i in range(len(table)) if i not in axes)
    if len(axes) < 2 or not peers:
        return None
    cells = {tuple(table[p][i] for p in axes) for i in peers}
    if len(cells) != len(peers):
        return None
    alphabets, choices = {}, {}
    for p in axes:
        symbols = sorted({table[p][i] for i in peers})
        if len(symbols) < 2 or any(x.bit_count() != 1 for x in symbols):
            return None
        alphabets[p] = symbols
        common = sum(symbols)
        for q in axes:
            if q != p:
                if table[p][q] & ~sum(symbols):
                    return None
                common &= table[p][q]
        if not common:
            return None
        choices[p] = common

    def change(cell, t, value):
        return cell[:t]+(value,)+cell[t+1:]

    for cell in sorted(cells):
        for j, p in enumerate(axes):
            for symbol in alphabets[p]:
                if symbol == cell[j]:
                    continue
                root = change(cell, j, symbol)
                if any(not x & choices[q] for x, q in zip(root, axes)):
                    continue
                anchored = root in cells
                if not anchored and len(cells) != sum(len(a)-1 for a in alphabets.values()):
                    continue
                if all(change(root, t, v) in cells for t, q in enumerate(axes)
                       for v in alphabets[q] if v != root[t]):
                    return Shape(tuple(axes), peers, alphabets, dict(zip(axes, root)), anchored)
    return None


@cache
def width(k, tied, f):
    c = 2*f+2
    while capacity(c, f) < k or (1 << (c-f-1)) < tied:
        c += 1
    return c


def tied_at(table, shape, p, left):
    common = shape.origin[p]
    for q in left:
        if q != p:
            common |= table[p][q]
    return common


def best_order(table, shape, f, permit_merge=True):
    """Choose a receiver next. At most one axis may merge a pair of letters."""
    @cache
    def solve(left, spare):
        if not left:
            return 0, ()
        choices = []
        for p in left:
            k = len(shape.alphabets[p])
            t = tied_at(table, shape, p, left).bit_count()
            tail = tuple(i for i in left if i != p)
            for use in range(int(spare)+1):
                c = width(k-use, max(1, t-use), f)
                cost, steps = solve(tail, spare and not use)
                choices.append((c+cost, ((p, c, use),)+steps))
        return min(choices)
    result = solve(shape.axes, permit_merge and not shape.anchored)
    solve.cache_clear()
    return result


def encode(groups, codes, d, owner):
    masks = [2 if owner else 0]*d
    for letter, code in zip(groups, codes, strict=True):
        for bit in range(d):
            if code >> bit & 1:
                masks[bit] |= letter
    return masks


def block(alphabet, origin, tied, c, f, merge):
    """One branch for each position of the first yes, plus an all-no branch."""
    letters = list(alphabet)
    joined = 0
    if merge:
        other = min((x for x in letters if x != origin), key=lambda x: (not x & tied, x))
        joined = origin | other
        letters = [joined]+[x for x in letters if not x & joined]
    delayed = [v for v in letters if v & tied]
    free = [v for v in letters if not v & tied]
    slots = 1 << (c-f-1)
    check(len(delayed) <= slots, "Too many tied letters")
    while free and len(delayed) < slots:
        delayed.append(free.pop())
    polls, branches = [], []
    for r in range(f+1):
        d, g = c-r-1, f-r
        # Honest yes after r negatives. Its suffix stays outside both
        # private balls for g faults. Take only as many words as needed.
        codes = []
        for number in range(1 << d):
            if len(codes) == len(free):
                break
            if g < number.bit_count() < d-g:
                codes.append(number)
        assigned = free[:len(codes)]
        free = free[len(codes):]
        polls.append(3 | sum(assigned))
        # Other exterior signals paid at least one inversion before
        # this suffix, so distance g from each private word suffices.
        rest = sum(alphabet) ^ sum(assigned)
        branches.append(encode(assigned+[rest], codes+[(1 << g)-1], d, True))
    check(not free, "Insufficient exterior words")
    suffix = encode(delayed, range(len(delayed)), c-f-1, False)
    return [polls, branches, suffix, joined]


@dataclass
class Plan:
    f: int
    stock: list
    order: list
    peers: list
    blocks: list
    symbols: list


def design(table, shape, f, loan):
    cost, steps = best_order(table, shape, f)
    order = [p for p, _, _ in steps]
    blocks, symbols = [], []
    bank = [2*f+1]*len(table)
    for j, (p, c, use) in enumerate(steps):
        bank[p] = c
        tied = tied_at(table, shape, p, order[j:])
        blocks.append(block(shape.alphabets[p], shape.origin[p], tied, c, f, use))
        symbols.append([table[p][i] for i in shape.peers])
    check(sum(bank) == cost+len(shape.peers)*(2*f+1), "Accounting")
    return Plan(*loan.carry((f, bank, order, shape.peers, blocks, symbols)))


def respond(plan, answer):
    """Read only the transmitted plan and predicate answers."""
    f = plan.f
    transcripts, delayed = [], []
    for j, p in enumerate(plan.order):
        polls, branches, suffix, _ = plan.blocks[j]
        path = []
        transcripts.append(path)
        for r, mask in enumerate(polls):
            bit = answer(p, mask)
            path.append((mask, bit))
            if not bit:
                continue
            hits = 0
            for test in branches[r]:
                y = answer(p, test)
                path.append((test, y))
                hits += y
            errors = r+min(hits, len(branches[r])-hits)
            if errors <= f:
                label = 2*p+int(hits > f-r)
                if not errors:
                    return label
                rest = plan.order[j+1:]+plan.peers
                return finish(answer, [(i, errors-1) for i in rest], p, label, f-errors)
            break
        else:
            delayed.append((p, path, suffix))

    # All coordinate owners are impossible now. Read deferred distinctions.
    for p, path, suffix in delayed:
        for test in suffix:
            path.append((test, answer(p, test)))
    live = []
    for k, i in enumerate(plan.peers):
        spent = 0
        for path, signals in zip(transcripts, plan.symbols, strict=True):
            v = signals[k]
            spent += sum(bool(v & test) != bit for test, bit in path)
            if spent > f:
                break
        if spent <= f:
            live.append((i, f-spent))
    check(live, "No viable target")
    last = max(live, key=lambda x: x[1])[0]
    return finish(answer, live, last)
