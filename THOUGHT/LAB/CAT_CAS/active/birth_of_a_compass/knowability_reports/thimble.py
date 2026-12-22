"""Choose a repeated register update by replaying self-generated deployments.

FRAME: readout
OFF-FRAME: exact rational recovery of mixed vector measurements
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_thimble.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a reusable measurement update by replaying partial histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical sensor and software decoders, no hardware claim
"""
from fractions import Fraction as F
from itertools import permutations, product


def terms(n, divided):
    orders = range(-2 if divided else 0, 3)
    table = [(0,)+(0,)*n]
    for degree in range(3):
        for powers in product(orders, repeat=n):
            if sum(map(abs, powers)) == degree:
                table.extend((s,)+powers for s in (1, -1))
    return table


def programs(divided):
    one, two = terms(1, divided), terms(2, divided)
    noop = (0, one[1], two[1], two[0])
    yield noop
    pool = product(range(4), one, two, two)
    for program in sorted(pool, key=lambda p: sum(abs(k) for term in p[1:] for k in term[1:])):
        if program != noop:
            yield program


def identity(n):
    return [[F(i == j) for j in range(n)] for i in range(n)]


def sizes(rows):
    return max(max(abs(x.numerator).bit_length(), x.denominator.bit_length())
               for row in rows for x in row)


def execute(program, matrix, trace=False):
    mask, (f, t), (h, r, s), (j, u, v) = program
    nr, nc = len(matrix), len(matrix[0])
    rows = [list(map(F, row)) for row in matrix]
    if trace:
        rows = [row+account for row, account in zip(rows, identity(nr), strict=True)]
    peak = sizes(rows) if trace else 0
    used = set()
    events = []
    for col in range(nc):
        anchor = next((i for i in range(nr) if i not in used and rows[i][col]), None)
        if anchor is None:
            continue
        p = rows[anchor]
        a = p[col]
        updated = rows[:]
        updated[anchor] = [f*(a**t)*x for x in p]
        touched = []
        for idx, row in enumerate(rows):
            b = row[col]
            if idx == anchor or not b or not (mask & (2 if idx in used else 1)):
                continue
            alpha, beta = h*(a**r)*(b**s), j*(a**u)*(b**v)
            updated[idx] = [alpha*y+beta*x for x, y in zip(p, row, strict=True)]
            touched.append(idx)
        used.add(anchor)
        rows = updated
        if trace:
            peak = max(peak, sizes(rows))
            events.append([col, anchor, touched])
    result = [r[:nc] for r in rows]
    if trace:
        return result, [r[nc:] for r in rows], events, peak
    return result


def hit(program, rows):
    after = execute(program, rows)
    return ([1, 0] in after) and ([0, 1] in after)


def learn(memory, live, limited, divided):
    pairs = live if limited else list(permutations(range(len(memory)), 2))
    library = list(programs(divided))
    candidates = library
    corrections = []
    checked = 0
    while candidates:
        proposal = candidates[0]
        for i, j in pairs:
            rows = [memory[i], memory[j]]
            checked += 1
            if not hit(proposal, rows):
                candidates = [p for p in candidates if hit(p, rows)]
                corrections.append(dict(selection=[i, j], inputs=rows,
                                        failed=proposal, remaining=len(candidates)))
                break
        else:
            break
    # Forget the selected rule and all transient search state.
    rebuilt = [p for p in library if all(hit(p, e['inputs']) for e in corrections)]
    assert candidates == rebuilt
    return dict(winner=candidates[0] if candidates else None, hypotheses=len(library),
                proposed=len(corrections)+int(bool(candidates)), checked=checked,
                survivors=len(candidates), corrections=corrections, available=len(pairs))
