"""Post-score falsifier. Four explicit series with identical coefficient magnitudes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from fractions import Fraction as F
from itertools import combinations, product
from flint import ctx, arb
from arcs271 import angle, basis, ball, times, enclosure
from grade254 import load
from peel227 import need, save, mode, encoded

U = 10**12
P = 12*U//1000
ORDERS = tuple(range(4, 65, 4))
WORLDS = list(product((1, -1), repeat=2))
PAIRS = list(combinations(range(4), 2))
ALL = (1 << len(PAIRS))-1


def ambiguity_bound():
    # For one sign of W32, its angular contribution y is positive.
    # Worst-case range over EVERY allowed full turn at that order.
    x = F(239, 20000)
    y = F(1, 50)
    for k in ORDERS:
        den = angle((2, 1), k)[1]
        need(abs(angle((3, 1), k)[1]/den) == 1, "Norm ten")
        need(0 < abs(angle((3, 2), k)[1]/den)*F(1, 40)*F(5, 13)**2 < y,
             "Norm thirteen")
    ratio = ((1+x)**2-y*y)/((1-x)**2-y*y)
    # Compare with exp(4p) using a rational lower bound.
    r = F(4*P, U)
    need(ratio < 1+r+r*r/2+r**3/6, "No universal overlap")
    return enclosure(ball(ratio).log(), U)


def logs():
    inst = load("design272.json")["winner"]
    t = times()
    sites = [t[0]]+[s["n"]*t[j+2] for j, s in enumerate(inst["sites"])]
    readings, direction = {}, {}
    for k in ORDERS:
        for j, z in enumerate(sites):
            a, b, c = basis([(2, 1), (3, 1), (3, 2)], k, 4, z)
            readings[k, j] = [abs(a + b*r*239/5000 + c*s/40).log() for r, s in WORLDS]
            if j == 0:
                direction[k] = [1 if v.real > 0 else -1 for v in (b, c)]
    return readings, direction


def fixed(raw):
    # Each pair of sites within a gain block tests whether the two
    # observation intervals can have a common additive shift.
    keys = list(raw)
    def mask(i, j):
        out = 0
        for bit, (u, v) in enumerate(PAIRS):
            spread = abs((raw[i][u]-raw[j][u])-(raw[i][v]-raw[j][v]))
            if spread > arb(4*P)/U:
                out |= 1 << bit
            else:
                need(spread < arb(4*P)/U, "Mask undecided")
        return out
    masks = {(i, j): mask(i, j) for i, j in combinations(keys, 2)}
    # With separate gains take a union of per-order distinctions.
    # A state is the mask of pairs already split. Keep the cheapest plan.
    dp = {0: ()}
    for k in ORDERS:
        block = [(k, j) for j in range(3)]
        nxt = dp.copy()
        for size in (2, 3):
            for query in combinations(block, size):
                bits = 0
                for edge in combinations(query, 2):
                    bits |= masks[edge]
                need(bits != ALL, "One order separated all signs")
                for m, plan in dp.items():
                    new = plan+query
                    if m | bits not in nxt or len(new) < len(nxt[m | bits]):
                        nxt[m | bits] = new
        dp = nxt
    # Common gain across orders as a sensitivity control. Any pair
    # of readings can then separate. Enumerate up to the first win.
    shared = None
    counts = {}
    for n in range(2, len(dp[ALL])+1):
        successes = 0
        for query in combinations(keys, n):
            bits = 0
            for edge in combinations(query, 2):
                bits |= masks[edge]
            if bits == ALL:
                successes += 1
                if shared is None:
                    shared = query
        counts[str(n)] = successes
        if successes:
            break
    return dict(separate=dp[ALL], common=shared, common_counts=counts,
                most_pairs_by_budget=[max(m.bit_count() for m, plan in dp.items()
                                           if len(plan) <= j) for j in range(6)])


def route(raw, direction):
    # Choose a sign to read, its order, then one order per first reply.
    # Score each phase contrast against its maximum additive error.
    def margin(k, j, ids):
        vals = [WORLDS[i][j]*direction[k][j]*(raw[k, 0][i]-raw[k, j+1][i]) for i in ids]
        return min(enclosure(v, U)[0] for v in vals)
    tables = {}
    options = []
    for j in (0, 1):
        first = {k: margin(k, j, range(4)) for k in ORDERS}
        arms = [{k: margin(k, 1-j, [i for i, w in enumerate(WORLDS) if w[j] == s])
                 for k in ORDERS} for s in (1, -1)]
        valid = lambda row: [k for k, v in row.items() if v > 2*P]
        tables[str((10, 13)[j])] = dict(first=valid(first), branches=list(map(valid, arms)))
        for k, left, right in product(valid(first), valid(arms[0]), valid(arms[1])):
            costs = [3+int(k != h) for h in (left, right)]
            least = min(first[k], arms[0][left], arms[1][right])
            options.append((max(costs), sum(costs), -least, j, k, left, right))
    cost, total, neg, j, k, left, right = min(options)
    checks = 0
    for i, w in enumerate(WORLDS):
        h = left if w[j] == 1 else right
        queries = sorted({(k, 0), (k, j+1), (h, 0), (h, 2-j)})
        for offsets in product((-2, 3), repeat=len({k, h})):
            gain = dict(zip(sorted({k, h}), offsets, strict=True))
            for corner in product((-P, P), repeat=len(queries)):
                values = {q: raw[q][i]+gain[q[0]]+arb(e)/U
                          for q, e in zip(queries, corner, strict=True)}
                def read(m, target):
                    v = (values[m, 0]-values[m, target+1])*direction[m][target]
                    need(abs(v)>0, "Tie")
                    return 1 if v > 0 else -1
                first = read(k, j)
                other = read(left if first == 1 else right, 1-j)
                need(first == w[j] and other == w[1-j], "False adaptive answer")
                checks += 1
    return dict(first_target=(10, 13)[j], first_order=k, positive_order=left,
                negative_order=right, worst=cost, branch_sum=total,
                min_margin=-neg, corners=checks, routes=tables)


def run():
    ctx.prec, ctx.threads = 192, 1
    bound = ambiguity_bound()
    raw, direction = logs()
    answer = dict(unit=U, noise=P, abs_coefficients=["239/5000", "1/40"],
                  all_times_spread_upper=bound[1], signs=WORLDS, fixed=fixed(raw),
                  adaptive=route(raw, direction))
    print(answer)
    return answer


if __name__ == "__main__":
    save("switch272.json", encoded(run()), mode())
