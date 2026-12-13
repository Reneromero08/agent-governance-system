"""Buy the cheapest feasible projected tree, then add physical recovery.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize fault recovery from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with calibrated supports and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import cache
from itertools import combinations

from deploy import Plan, allocations, ball, check, compile_plan, partition


def conflicts(table):
    """At least one endpoint of each edge needs an extra copy."""
    return [(p, q) for p, q in combinations(range(len(table)), 2)
            if all(row[p] & row[q] for i, row in enumerate(table) if i != p and i != q)]


def solve(table, f, loan):
    check(f >= 0, "Negative fault allowance")
    axes, peers = partition(table)
    n, r = len(table), len(axes)
    floor = 2*f+1
    disputed = conflicts(table)
    # Keep one representative per location. Every duplicate outside
    # this list is screened, since it would take the same honest edge.
    unique = {}
    for i in peers:
        unique.setdefault(tuple(table[p][i] for p in axes), i)
    cells, reps = tuple(unique), tuple(unique.values())
    m = len(reps)
    rows, lines = [], []
    for a, p in enumerate(axes):
        rows.append(tuple(letter for q in axes for letter in
                          ((1, 2) if p == q else (table[p][q],)*2)))
        by_point = {}
        for j, w in enumerate(cells):
            rest = w[:a]+w[a+1:]
            by_point[rest] = by_point.get(rest, 0) | (1 << j)
        lines.append([(bits, all(v & table[q][p] for v, q in
                                 zip(key, axes[:a]+axes[a+1:])))
                      for key, bits in by_point.items()])

    stats = Counter()
    # Lives count unused errors plus one. A zero setting has been ruled out.
    def bound(width, lives, pool):
        top = pool.bit_count()
        for a, w in enumerate(width):
            available = 1 << w
            free = available-ball(w, lives[2*a])-ball(w, lives[2*a+1])
            if free < 0:
                return -1
            if top > free:
                top = min(top, sum(min(free if matched else available, (pool & bits).bit_count())
                                   for bits, matched in lines[a]))
        return top

    @cache
    def partitions(a, active, pool):
        # Equal replies propagate through intersecting supports.
        slots = {s for j, s in enumerate(rows[a]) if active >> j & 1}
        slots.update(w[a] for j, w in enumerate(cells) if pool >> j & 1)
        groups = []
        for x in sorted(slots):
            same = [s for s in groups if s & x]
            for s in same:
                x |= s
                groups.remove(s)
            groups.append(x)
        # Leave the first component out to quotient by complement.
        options = []
        for code in range(1, 1 << max(0, len(groups)-1)):
            mask = sum(s for k, s in enumerate(groups[1:]) if code >> k & 1)
            subset = sum(1 << j for j, w in enumerate(cells)
                         if (pool >> j & 1) and (mask & w[a]))
            options.append((mask, tuple(int(bool(mask & s)) for s in rows[a]), subset))
        return options

    @cache
    def attempt(width, lives, pool, want):
        """Retain at least want peer leaves, allowing any others to be screened."""
        stats["states"] += 1
        active = sum(1 << i for i, v in enumerate(lives) if v)
        if active.bit_count()+want <= 1:
            if active:
                i, x = divmod(active.bit_length()-1, 2)
                return ["label", 2*axes[i]+x]
            if not want:
                return ["empty"]
            return ["peer", reps[(pool & -pool).bit_length()-1]]
        moves = []
        for a, p in enumerate(axes):
            if not width[a]:
                continue
            smaller = width[:a]+(width[a]-1,)+width[a+1:]
            for mask, hits, yes in partitions(a, active, pool):
                children = []
                for b in (0, 1):
                    counts = tuple(max(0, v-int(h != b)) for v, h in zip(lives, hits))
                    eligible = yes if b else pool ^ yes
                    cap = bound(smaller, counts, eligible)
                    if cap < 0:
                        break
                    children.append((cap, counts, eligible))
                if len(children) != 2 or sum(t[0] for t in children) < want:
                    continue
                balance = max(sum(v)+g.bit_count() for _, v, g in children)
                # A tie favors an informative membership question. It
                # often releases an entire exterior alphabet at once.
                moves.append((balance, (mask & 3) not in (0, 3), p, mask,
                              smaller, children))
        for _, _, p, mask, smaller, branches in sorted(moves):
            first = int(branches[0][0] > branches[1][0])
            l, u, x = branches[first]
            h, v, y = branches[1-first]
            for demand in range(min(want, l), max(0, want-h)-1, -1):
                left = attempt(smaller, u, x if demand else 0, demand)
                if left is None:
                    continue
                right = attempt(smaller, v, y if want-demand else 0, want-demand)
                if right is not None:
                    return [p, mask, right, left] if first else [p, mask, left, right]
                # Further splits would demand still more from this second child.
                break
        return None

    def kept(tree):
        if tree[0] == "peer":
            yield tree[1]
        elif isinstance(tree[0], int):
            yield from kept(tree[2])
            yield from kept(tree[3])

    def buy():
        initial = (f+1,)*(2*r)
        for extra in range(n+1):
            for paid in range(extra, -1, -1):
                want = max(0, len(peers)+paid-extra)
                if want > m:
                    continue
                for inc in allocations(r, paid):
                    stats["considered"] += 1
                    low_axes = {i for i, x in zip(axes, inc) if not x}
                    if any(i in low_axes and j in low_axes for i, j in disputed):
                        continue
                    excluded = {i for pair in disputed if low_axes.intersection(pair)
                                for i in pair}
                    pool = sum(1 << j for j, i in enumerate(reps) if i not in excluded)
                    width = tuple(floor+x for x in inc)
                    if bound(width, initial, pool) < want:
                        continue
                    stats["entered"] += 1
                    tree = attempt(width, initial, pool if want else 0, want)
                    if tree is not None:
                        low = sorted(kept(tree))
                        screened = sorted(set(peers)-set(low))
                        stock = [floor+int(i in screened) for i in range(n)]
                        for i, w in zip(axes, width):
                            stock[i] = w
                        check(len(set(low)) == want and sum(stock) == n*floor+extra,
                              "Unpriced leaf")
                        return Plan(f, stock, list(axes), screened, low, tree)
        raise ValueError("No purchase below the universal ceiling")

    plan = buy()
    attempt.cache_clear()
    partitions.cache_clear()
    return compile_plan(table, plan, loan), dict(stats)
