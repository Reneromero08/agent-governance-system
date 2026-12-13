"""Search all useful binary predicates directly on small deterministic panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting
"""
from functools import cache

from capacity import check


def options(t, groups):
    """Each observer sees both private choices. Only observer zero sees a group."""
    all_labels = set(range(2*t+2))
    for i in range(t+1):
        cells = [{2*i}, {2*i+1}]
        if i:
            cells.append(all_labels-{2*i, 2*i+1})
        else:
            cells.extend({x for j, g in enumerate(groups, 1) if g == k
                          for x in (2*j, 2*j+1)} for k in sorted(set(groups)))
        # Remove complements by fixing the first private choice to no.
        for mask in range(1, 1 << (len(cells)-1)):
            yes = set().union(*(cell for k, cell in enumerate(cells[1:]) if mask >> k & 1))
            yield i, tuple(int(x in yes) for x in range(len(all_labels)))


def search(groups, f, price):
    """Independent exact search at each stock total up to the first success."""
    t = len(groups)
    questions = tuple(options(t, groups))
    blocks = [tuple(i for i, g in enumerate(groups, 1) if g == k)
              for k in sorted(set(groups))]
    check(blocks == sorted(blocks, key=len, reverse=True)
          and sum(blocks, ()) == tuple(range(1, t+1)), "Use contiguous largest groups first")

    def canonical(lives, stock):
        # Permute peers within each group and exchange equal-size groups.
        # A dead peer other than the pivot gives only the exterior answer.
        rows = [(s if i == 0 or any(lives[2*i:2*i+2]) else 0, *sorted(lives[2*i:2*i+2]))
                for i, s in enumerate(stock)]
        classes = [sorted(rows[i] for i in block) for block in blocks]
        classes.sort(key=lambda group: (-len(group), group))
        return (rows[0],)+tuple(item for group in classes for item in group)

    @cache
    def solve(rows):
        stock = tuple(v[0] for v in rows)
        live = tuple(x for v in rows for x in v[1:])
        if sum(x > 0 for x in live) <= 1:
            return True
        if any(a and b and a+b > s+1 for s, a, b in rows):
            return False  # prior two-private-settings bound
        if not sum(stock):
            return False
        moves = set()
        for p, yes in questions:
            if not stock[p]:
                continue
            if len({bit for x, bit in zip(live, yes) if x}) < 2:
                continue
            paid = list(stock)
            paid[p] -= 1
            pair = tuple(sorted(canonical(
                [max(0, x-(bit != b)) for x, bit in zip(live, yes)], paid) for b in (0, 1)))
            moves.add(pair)
        def score(pair):
            return max(sum(a+b for _, a, b in v) for v in pair)
        return any(solve(a) and solve(b) for a, b in sorted(moves, key=lambda x: (score(x), x)))

    def banks(size, k):
        minimum = 2*f+1
        if k == 1:
            yield (size,)
        else:
            for c in range(minimum, size-(k-1)*minimum+1):
                for tail in banks(size-c, k-1):
                    yield (c,)+tail

    bills = []
    for total in range((t+1)*(2*f+1), price+1):
        accepted = [bank for bank in banks(total, t+1)
                    if solve(canonical((f+1,)*(2*t+2), bank))]
        bills.append(len(accepted))
        check(bool(accepted) == (total == price), ("Bellman price", groups, f, total, accepted))
    info = solve.cache_info()
    solve.cache_clear()
    return dict(groups=list(groups), faults=f, minimum=price, winning_banks=bills,
                states=info.misses, predicates=len(questions))


def independent():
    rows = []
    for groups in ((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3), (0, 0, 1), (0, 0, 1, 2)):
        for f in (0, 1):
            t = len(set(groups))
            # Only an upper limit on how far to search. Try every cheaper total.
            expected = (2*f+2)*len(groups) + ((t+1).bit_length() if not f else 4) - t
            rows.append(search(groups, f, expected))
    return rows
