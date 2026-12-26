"""Find exact zero-error query costs with an ideal mode-revealing sensor.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
from collections import Counter
from functools import cache
from itertools import product
from math import comb, prod

from cadence_source import HOME, HALF, POP, check, profile, seal, source_hashes

EMPTY = (0, 0, 0)


def add(n, w, delta):
    return tuple(a+delta*(i == w) for i, a in enumerate(n))


@cache
def decided(n, r, need):
    # Bounds on the contribution of r high bits to the remaining
    # sum. All assignments with this cardinality are still legal.
    check(0 <= r <= sum(n), "Cardinality")
    low = max(0, r-n[0])+max(0, r-n[0]-n[1])
    high = min(r, n[1]+n[2])+min(r, n[2])
    return need <= low or need > high


@cache
def adaptive(n, r, need):
    if decided(n, r, need):
        return 0, 0, None
    count = comb(sum(n), r)
    options = []
    for w, size in enumerate(n):
        if size == 0:
            continue
        rest = add(n, w, -1)
        no, yes = adaptive(rest, r, need), adaptive(rest, r-1, need-w)
        options.append((count+no[0]+yes[0], 1+max(no[1], yes[1]), w))
    return min(options)[0], min(c[1] for c in options), min(options)[2]


@cache
def unresolved(n, r, seen):
    # Number of worlds still needing another question for this set
    # of visited slots, regardless of the order of that prefix.
    rest = tuple(a-b for a, b in zip(n, seen))
    left = 0
    for hits in product(*(range(v+1) for v in seen)):
        k = r-sum(hits)
        if 0 <= k <= sum(rest) and not decided(rest, k, 3-hits[1]-2*hits[2]):
            ways = prod(comb(a, b) for a, b in zip(seen, hits))
            left += ways*comb(sum(rest), k)
    return left


@cache
def planned(n, r, seen=EMPTY):
    pending = unresolved(n, r, seen)
    if pending == 0:
        return 0, 0, ()
    candidates = []
    for w in range(3):
        if n[w] == seen[w]:
            continue
        c, worst, tail = planned(n, r, add(seen, w, 1))
        candidates.append((pending+c, 1+worst, (w,)+tail))
    return min(candidates)[0], min(c[1] for c in candidates), min(candidates)[2]


def ordered(n, r, order):
    seen, total, depth = EMPTY, 0, 0
    for w in order:
        k = unresolved(n, r, seen)
        if not k:
            break
        total += k
        depth += 1
        seen = add(seen, w, 1)
    check(unresolved(n, r, seen) == 0, "Fixed order incomplete")
    return total, depth


@cache
def learn(n, r):
    # Every ordering has the same split for the full-word task.
    if r in (0, n):
        return 0, 0
    u, v = learn(n-1, r), learn(n-1, r-1)
    return comb(n, r)+u[0]+v[0], 1+max(u[1], v[1])


def run(write=False):
    stats, rows = Counter(), []
    for s in range(9):
        groups = {}
        for e in range(1 << HALF):
            if e.bit_count() != s:
                continue
            w = profile(e)
            n = tuple(w.count(k) for k in range(3))
            groups.setdefault(n, []).append(w[-1:]+w[:-1])
        for n, orders in sorted(groups.items()):
            r = 8-s
            a, b, g = adaptive(n, r, 3), planned(n, r), learn(11, r)
            c = [ordered(n, r, order) for order in orders]
            check(ordered(n, r, b[2])[0] == b[0], "Planned policy")
            check(a[0] <= b[0] <= min(z[0] for z in c) and
                  a[1] <= b[1] <= min(z[1] for z in c), "Adaptive bound")
            blind = not decided(n, r, 3)
            count, mult = comb(11, r), len(orders)
            stats["patterns"] += mult
            stats["worlds"] += mult*count
            stats["blind_patterns"] += mult*blind
            stats["blind_worlds"] += mult*count*blind
            stats["feedback_worlds"] += mult*count*(a[0] < b[0])
            stats["chronological"] += sum(z[0] for z in c)
            stats["worst_chronological"] = max(stats["worst_chronological"], max(z[1] for z in c))
            for k, v in (("adaptive", a), ("planned", b), ("learn", g)):
                stats[k] += mult*v[0]
                stats["worst_"+k] = max(stats["worst_"+k], v[1])
            rows.append(dict(even_high=s, weights=n, odd_high=r, patterns=mult, each=count,
                             blind=blind, adaptive=a, planned=b, full=g,
                             chronological=sum(z[0] for z in c)))
    check(stats["worlds"] == POP and stats["patterns"] == sum(comb(11, j) for j in range(9)),
          "Missing aligned clock")
    out = dict(hashes=source_hashes(HOME, ["PROTOCOL.md", "cadence_source.py", "mode_cost.py"]),
               totals=dict(stats), profiles=rows)
    seal("ideal.json", out, write)
    print("Ideal mode sensor", out["totals"])
    return out
