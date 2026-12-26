"""Cross-check tiny panels by searching adaptive questions from the raw supports.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn the order and cost of using complementary observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from functools import cache


def search(table, f):
    """Optimize over stocks and support-constant questions, with no graph rule."""
    n = len(table)
    menus = []
    for p, row in enumerate(table):
        cells = [s for i, v in enumerate(row) for s in ((1, 2) if p == i else (v, v))]
        bits = max(cells).bit_length()
        # Complementing a test just swaps its subtrees.
        menus.append({tuple(0 if not m & x else 1 if m & x == x else 2 for x in cells)
                      for m in range(2, 1 << bits, 2)})

    def normalize(rows):
        return tuple((c, min(a, b), max(a, b)) for c, a, b in rows)

    @cache
    def solve(rows):
        lives = [x for _, a, b in rows for x in (a, b)]
        if sum(x > 0 for x in lives) <= 1:
            return True
        # The earlier local necessary bound. Only this receiver distinguishes
        # these two labels. One inversion here reduces one allowance by one.
        if any(a and b and a+b > c+1 for c, a, b in rows):
            return False
        branches = set()
        for p, tests in enumerate(menus):
            if not rows[p][0]:
                continue
            for test in sorted(tests):
                if {m for v, m in zip(lives, test) if v} != {0, 1}:
                    continue
                children = []
                for y in (0, 1):
                    v = [max(0, x-int(y != m)) for x, m in zip(lives, test)]
                    children.append(normalize((c-int(i == p), v[2*i], v[2*i+1])
                                              for i, (c, _, _) in enumerate(rows)))
                branches.add(tuple(sorted(children)))

        def priority(pair):
            return max(sum(a+b for _, a, b in state) for state in pair), pair
        return any(solve(a) and solve(b) for a, b in sorted(branches, key=priority))

    def banks(extra, k):
        if k == 1:
            yield (extra,)
            return
        for z in range(extra+1):
            for tail in banks(extra-z, k-1):
                yield (z,)+tail

    levels = []
    for extra in range(n+1):
        tried = won = 0
        for over in banks(extra, n):
            tried += 1
            won += solve(tuple((2*f+1+x, f+1, f+1) for x in over))
        levels.append((tried, won))
        if won:
            result = dict(minimum=n*(2*f+1)+extra, states=solve.cache_info().currsize,
                          levels=levels)
            solve.cache_clear()
            return result
    raise ValueError("Universal scan failed")
