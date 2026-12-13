"""Direct physical minimax for the matched controls. No projection or path test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a common decision through ambiguous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated anonymous finite panels, private markers and faulty replies
OFF-FRAME: resolves the addressed private setting
"""
from functools import cache
from itertools import combinations, combinations_with_replacement


def direct(table, f):
    n = len(table)
    conflict = [(i, j) for i, j in combinations(range(n), 2)
                if all(p in (i, j) or row[i] & row[j] for p, row in enumerate(table))]

    def options(p, active):
        # Assign bits to the actual surviving supports. Reject any
        # assignment which gives two values to the same letter.
        cells = [(1 << x if i == p else table[p][i]) if active >> (2*i+x) & 1 else 0
                 for i in range(n) for x in range(2)]
        letters = sorted(set(cells)-{0})
        for k in range(1, 1 << (len(letters)-1)):
            one = zero = 0
            for j, value in enumerate(letters):
                if k >> j & 1:
                    one |= value
                else:
                    zero |= value
            if not one & zero:
                yield tuple(int(bool(s & one)) for s in cells)

    @cache
    def moves(p, active):
        return tuple(options(p, active))

    @cache
    def triple(w, a, b):
        return w, min(a, b), max(a, b)

    @cache
    def win(rows):
        lives = tuple(x for _, a, b in rows for x in (a, b))
        active = sum(1 << i for i, v in enumerate(lives) if v)
        if active.bit_count() <= 1:
            return True
        if any(a and a+b > w+1 for w, a, b in rows):
            return False
        # Inventory.obstruction, restricted to just two families.
        short = [a+b > w for w, a, b in rows]
        if any(short[i] and short[j] for i, j in conflict):
            return False
        trials = []
        for p, (w, _, _) in enumerate(rows):
            if not w:
                continue
            for reply in moves(p, active):
                imbalance = abs(sum((1-2*b)*v for v, b in zip(lives, reply)))
                trials.append((imbalance, -w, p, reply))
        for _, _, p, reply in sorted(trials):
            # Try the reply that preserves more tight families first.
            # This changes branch order only. Both still have to win.
            bias = sum(2*reply[2*i+1]-1 for i in range(n)
                       if short[i] and i != p)
            for b in ((1, 0) if bias > 0 else (0, 1)):
                out = []
                for i, (w, a, d) in enumerate(rows):
                    x = max(0, a-(reply[2*i] != b))
                    y = max(0, d-(reply[2*i+1] != b))
                    out.append(triple(w-(p == i), x, y))
                if not win(tuple(out)):
                    break
            else:
                return True
        return False

    for extra in range(n):
        banks = combinations_with_replacement(range(n), extra)
        for paid in sorted(banks, key=lambda t: -len(set(t))):
            if win(tuple((2*f+1+paid.count(i), f+1, f+1) for i in range(n))):
                result = dict(minimum=n*(2*f+1)+extra, states=win.cache_info().currsize)
                win.cache_clear()
                moves.cache_clear()
                triple.cache_clear()
                return result
    raise ValueError("No purchase")
