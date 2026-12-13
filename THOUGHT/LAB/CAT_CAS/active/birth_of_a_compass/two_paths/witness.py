"""Check disjoint lower witnesses and fitted upper trees without the planner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 find the smallest group that blocks a common decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two ordered overlap graphs with calibrated supports and faulty replies
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256
from itertools import accumulate, combinations
from random import Random

from cover import check, respond


def verify(table, plan, cert):
    axes = [plan.first, plan.second]
    check(len(set(axes)) == 2, "Duplicate receiver")
    n, f = len(table), plan.f
    peers = set(range(n))-set(axes)
    for p in peers:
        row = [table[p][i] for i in range(n) if i != p]
        check(all(x & y for x, y in combinations(row, 2)), "Not ordinary")
    for a, b in (axes, axes[::-1]):
        check(all(table[a][i] & table[a][b] for i in peers), "Owner conflict")
        check(plan.letters[a] == [table[a][i] for i in plan.low], "Support transfer")
    high, blocks = cert["excluded"], cert["disjoint"]
    check(plan.screened == high+axes and plan.low == sorted(peers-set(high)), "Coverage")
    check(plan.stock == [2*f+1+(i in plan.screened) for i in range(n)], "Stock")
    check(len(high) == len(set(high)) == len(blocks) and plan.low, "Size")
    check(sum(plan.stock) == n*(2*f+1)+2+len(blocks), "Price")
    seen = set()
    for block, chosen in zip(blocks, high):
        group = set(block)
        check(len(group) >= 2 and group <= peers-seen and chosen in group, "Packing")
        seen.update(group)
        for p in axes:
            reached = {chosen}
            while True:
                new = {i for i in group if any(table[p][i] & table[p][j] for j in reached)}
                if new == reached:
                    break
                reached = new
            check(group == reached, "Disconnected witness")

    def audit(t, pool, left):
        if len(pool) == 1:
            check(t == ["peer", min(pool)], "Leaf")
            return 0
        p, mask, zero, one = t
        check(p in left and left[p] > 0, "Post-screening width")
        room = left.copy()
        room[p] -= 1
        yes = {i for i in pool if mask & table[p][i]}
        check(yes and pool-yes, "Redundant test")
        check(all(table[p][i] & mask == table[p][i] for i in yes), "Hidden-wiring leak")
        return 1+max(audit(zero, pool-yes, room), audit(one, yes, room))

    return audit(plan.tree, set(plan.low), dict.fromkeys(axes, f+1))


def sample(table, plan, seed):
    """Use arbitrary-width masks. Include boundary faults and uniform serial sets."""
    rng = Random(seed)
    digest = sha256()
    starts = list(accumulate(plan.stock, initial=0))
    cases = longest = 0
    for target in range(2*len(table)):
        i, x = divmod(target, 2)
        for k in range(plan.f+1):
            sets = {tuple(range(starts[j], starts[j]+k)) for j in
                    (i, plan.first, plan.second, plan.screened[0])}
            sets.update(tuple(sorted(rng.sample(range(starts[-1]), k))) for _ in range(4))
            for bad in sorted(sets):
                used, trace = [0]*len(table), []

                def answer(p, test):
                    cell = 1 << x if i == p else table[p][i]
                    check(cell & test in (0, cell), "Unstable question")
                    serial = starts[p]+used[p]
                    used[p] += 1
                    check(used[p] <= plan.stock[p], "Serial reused")
                    b = int(bool(cell & test)) ^ (serial in bad)
                    trace.append((serial, test, b))
                    return b

                check(respond(plan, answer) == target, "Wrong label")
                digest.update(repr((target, bad, trace)).encode("ascii"))
                cases += 1
                longest = max(longest, len(trace))
    return dict(assignments=cases, maximum=longest, digest=digest.hexdigest(),
                seed=seed, exhaustive=False)
