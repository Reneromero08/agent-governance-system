"""Choose stable questions with live ambiguous peers, then resolve disagreements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a common decision through ambiguous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated anonymous finite panels, private markers and faulty replies
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import cache
from itertools import combinations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recovery_vote"))
from deploy import Controller
from project import allocations, ball, check
from purchase import conflicts


def roles(table):
    """An exterior clique has one forced bit on any live subset."""
    n = len(table)
    check(n > 0, "Empty panel")
    axes, peers = [], []
    for p, row in enumerate(table):
        check(len(row) == n and row[p] == 3, "Private markers")
        outside = [v for i, v in enumerate(row) if i != p]
        check(all(x > 0 and not x & 3 for x in outside), "Exterior support")
        (peers if all(x & y for x, y in combinations(outside, 2)) else axes).append(p)
    return axes, peers


def components(cells):
    groups = []
    for x in sorted(set(cells)):
        same = [s for s in groups if s & x]
        for s in same:
            x |= s
            groups.remove(s)
        groups.append(x)
    return groups


def solve(table, f, loan):
    """Fix the low set before forming components. Screening can remove a bridge."""
    check(f >= 0, "Negative fault allowance")
    axes, peers = roles(table)
    n, r, m = len(table), len(axes), len(peers)
    floor = 2*f+1
    stats = Counter()
    disputed = conflicts(table)
    rows = [tuple(x for q in axes for x in
                  ((1, 2) if p == q else (table[p][q],)*2)) for p in axes]

    @cache
    def menus(a, active, pool):
        row = rows[a]
        other = table[axes[a]]
        groups = components([x for j, x in enumerate(row) if active >> j & 1]
                            + [other[i] for i in pool])
        # Only nonconstant tests, up to branch exchange.
        moves = []
        for k in range(1, 1 << max(0, len(groups)-1)):
            mask = sum(x for j, x in enumerate(groups[1:]) if k >> j & 1)
            replies = tuple(int(bool(x & mask)) for x in row)
            parts = tuple(tuple(i for i in pool if bool(other[i] & mask) == b)
                          for b in (0, 1))
            moves.append((mask, replies, parts))
        return moves

    def fits(width, lives):
        return all(ball(w, lives[2*j])+ball(w, lives[2*j+1]) <= 1 << w
                   for j, w in enumerate(width))

    @cache
    def build(width, lives, pool):
        stats["states"] += 1
        active = sum(1 << j for j, v in enumerate(lives) if v)
        if active.bit_count()+len(pool) <= 1:
            if active:
                j, x = divmod(active.bit_length()-1, 2)
                return ["label", 2*axes[j]+x]
            return ["peer", pool[0]] if pool else ["empty"]
        moves = []
        for a, p in enumerate(axes):
            if not width[a]:
                continue
            left = width[:a]+(width[a]-1,)+width[a+1:]
            for mask, replies, groups in menus(a, active, pool):
                branches = []
                for b in (0, 1):
                    vs = tuple(max(0, v-(h != b)) for v, h in zip(lives, replies))
                    if not fits(left, vs):
                        break
                    branches.append((vs, groups[b]))
                else:
                    balance = max(sum(v)+len(g) for v, g in branches)
                    moves.append((balance, (mask & 3) not in (0, 3), p, mask, left, branches))
        for _, _, p, mask, left, branches in sorted(moves):
            children = [None, None]
            for b in sorted(range(2), key=lambda b: -len(branches[b][1])):
                children[b] = build(left, *branches[b])
                if children[b] is None:
                    break
            else:
                return [p, mask, *children]
        return None

    def purchase():
        for extra in range(n):
            for paid in range(extra, max(-1, extra-m-1), -1):
                for inc in allocations(r, paid):
                    bank = tuple(floor+x for x in inc)
                    for low in combinations(peers, m-extra+paid):
                        stats["banks"] += 1
                        thin = set(low) | {i for i, x in zip(axes, inc) if not x}
                        if any(i in thin and j in thin for i, j in disputed):
                            continue
                        stats["searched"] += 1
                        tree = build(bank, (f+1,)*(2*r), low)
                        if tree is None:
                            continue
                        high = sorted(set(peers)-set(low))
                        stock = [floor+int(i in high) for i in range(n)]
                        signals = [[] for _ in table]
                        for p, w in zip(axes, bank):
                            stock[p] = w
                            signals[p] = [table[p][i] for i in low]
                        check(sum(stock) == n*floor+extra, "Price")
                        return Controller(*loan.carry((f, stock, axes, high, low, tree, signals)))
        raise ValueError("Universal membership bound failed")

    plan = purchase()
    build.cache_clear()
    menus.cache_clear()
    return plan, stats


def respond(plan, answer, log=None):
    """Spend an opponent's stock only while it can still be the target."""
    def emit(*event):
        if log is not None:
            log.append(event)

    def private(i, lives):
        zero = one = lives
        while zero and one:
            if answer(i, 2):
                zero -= 1
            else:
                one -= 1
        return 2*i+int(one > 0)

    def membership(live, i):
        yes = answer(i, 3)
        for j in list(live):
            if (i == j) != yes:
                live[j] -= 1
                if not live[j]:
                    del live[j]
        return yes

    live = dict.fromkeys(range(len(plan.stock)), plan.f+1)
    for i in plan.screened:
        while i in live:
            if membership(live, i):
                default = i
                while len(live) > 1:
                    j = next(q for q in live if q != default)
                    if membership(live, j):
                        default = j
                last, = live
                return private(last, live[last])

    # From here only ordinary peers need physical counters. The tree
    # already budgets for every informative setting on its chosen branch.
    live = {i: live[i] for i in plan.low}
    node = plan.tree
    while isinstance(node[0], int):
        p, mask = node[:2]
        hit = {i: int(bool(v & mask)) for i, v in zip(plan.low, plan.letters[p])
               if i in live}
        raw = vote = answer(p, mask)
        for i in list(live):
            if hit[i] != raw:
                live[i] -= 1
                if not live[i]:
                    del live[i]
        while True:
            i = next((i for i in live if hit[i] != vote), None)
            if i is None:
                break
            yes = membership(live, i)
            emit("check", i, yes)
            vote ^= yes
        emit("edge", p, raw, vote)
        node = node[2+vote]
    if node[0] == "label":
        check(not live, "Live competitor")
        return node[1]
    check(node[0] == "peer" and list(live) == node[1:], "Missing peer")
    return private(node[1], live[node[1]])
