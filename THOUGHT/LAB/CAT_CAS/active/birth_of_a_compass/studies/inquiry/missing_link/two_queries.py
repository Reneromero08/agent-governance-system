"""Price every mixed pair and both possible orders of adaptive questioning.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
from collections import Counter
from fractions import Fraction
from functools import cache

from link_source import (HOME, PINS, SCALE, SETTING, bits, check, histories, seal,
                         source_hashes)
from edge_moments import account

NOISE = ((0, 1), (1, 20), (1, 10), (1, 4), (1, 2))


def stencil(h):
    x = bits(h)
    return tuple(x[i-1]+2*x[i]+x[(i+1) % 11] for i in range(11))


@cache
def single(m):
    n, total = account(SETTING, 1, m, 0, 0, 0, 0, 0)
    g = 11*total-32*n
    check(g <= 0, "Profitable A record")
    def hit(b):
        count, weight = account(SETTING, 1, m, 0, 0, 1, b, 0)
        return 2*g+28*(11*weight-32*count)
    base = hit(0)
    slope = hit(1)-base
    check(hit(2) == base+2*slope, "Nonlinear gap")
    return n, ((67*g-base, -slope), (base, slope))


@cache
def corners(m, a, d):
    # For B0 and test (i,j), t is the total count of warm
    # hit neighbors of B0 among the four graphs satisfying (i,j).
    _, coefs = single(m)
    signed, pre, reading, test = [], [], [], []
    for t in range(9):
        cells = []
        for base, slope in coefs:
            adjacent = 4*base+t*slope
            all_cases = 22*base+4*m*slope
            check(all_cases <= 0, "Reading profitable alone")
            yes = a*all_cases+(d-2*a)*adjacent
            cells.append((d*all_cases-yes, yes))
        signed.append(tuple(cells))
        z = [[max(x, 0) for x in row] for row in cells]
        pre.append(sum(map(sum, z)))
        reading.append(tuple(map(sum, z)))
        test.append(tuple(map(sum, zip(*z))))
    for col in (pre, *zip(*reading), *zip(*test)):
        check(all(2*col[j] <= col[j-1]+col[j+1] for j in range(1, 8)), "Convexity")
    return signed, pre, reading, test


def solve(h, a, d):
    m, w = h.bit_count(), stencil(h)
    signed, pre, reading, test = corners(m, a, d)
    # By a B rotation the reading can always be named B0.
    # For a test-first plan the test can instead be named (i,0).
    cells = [[w[(i-j) % 11]+w[(i+j) % 11] for j in range(11)] for i in range(11)]
    fixed = [pre[t] for t in cells[0]]
    total = sum(pre[t] for row in cells for t in row)
    plan = max(pre[t] for row in cells for t in row)
    read_first = sum(max(reading[t][s] for row in cells for t in row) for s in (0, 1))
    link_first = max(sum(max(test[t][u] for t in row) for u in (0, 1)) for row in cells)
    extreme = {2*min(w), 2*max(w)}
    check(plan == max(pre[t] for t in extreme) and
          read_first == sum(max(reading[t][s] for t in extreme) for s in (0, 1)), "Local rule")
    check(read_first >= plan and link_first >= plan, "Adaptive dominance")
    best = max(read_first, link_first)
    return dict(direct=pre[2*w[0]], planned=plan, read_first=read_first,
                link_first=link_first, best=best), total, fixed


def run(write=False):
    keys, _, tape = histories()
    rows = []
    for a, d in NOISE:
        sums, freq = Counter(), Counter()
        expected = 0
        fixed = [0]*11
        for h in keys:
            score, uniform_sum, pre = solve(h, a, d)
            sums.update(score)
            expected += uniform_sum
            for j, x in enumerate(pre):
                fixed[j] += x
            n = single(h.bit_count())[0]
            for key, b in (("useful", score["best"] > 0),
                           ("strict", score["best"] > score["planned"]),
                           ("must_read", score["read_first"] > score["link_first"]),
                           ("must_link", score["read_first"] < score["link_first"]),
                           ("beats_direct", score["planned"] > score["direct"])):
                freq[key] += b*n
        check(fixed[0] == sums["direct"] and sum(fixed)*11 == expected, "Fixed offset totals")
        denom = SCALE*22*67*d*8978
        sums["fixed"] = max(fixed)
        gains = {k: Fraction(196*v, denom) for k, v in sums.items()}
        gains["uniform"] = Fraction(196*expected, 121*denom)
        if 2*a == d:
            check(not any(gains.values()), "Random labels carry information")
        result = dict(noise=[a, d], fixed_sums=fixed, denominator=denom, sums=dict(sums),
                      exact={k: str(v) for k, v in gains.items()}, frequency_mass=dict(freq),
                      gain={k: float(v) for k, v in gains.items()},
                      chance={k: v/SCALE for k, v in freq.items()})
        rows.append(result)
        print("Noise", a, d, result["gain"], flush=True)
    out = dict(hashes=source_hashes(HOME, [*PINS, "link_source.py", "two_queries.py"]),
               prefix_denominator=SCALE, tape=tape, cases=rows)
    seal("pair.json", out, write)
    return out
