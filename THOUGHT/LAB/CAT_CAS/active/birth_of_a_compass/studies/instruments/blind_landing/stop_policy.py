"""Stop when even full alignment cannot pay for another 16 pairs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from functools import cache

from landing_source import BLOCK, FEE_SCALE, TIMES, check
from motion import ID
from use_landing import DENOM, choose, realized

HORIZONS = (1, 100, 1000)
WARM = 11*(DENOM//FEE_SCALE)
COST = 2*BLOCK*(DENOM//FEE_SCALE)


@cache
def known(graph):
    return choose([int(k == graph) for k in range(22)])


def values(plan):
    return [realized(plan, k)[0]-WARM for k in range(22)]


REWARD = tuple(values(known(g)) for g in range(22))
TOP = REWARD[0][0]
check(TOP > 0 and all(row[g] == TOP == max(row) for g, row in enumerate(REWARD)),
      "Common ceiling")


def combine(weight):
    p = [0]*22
    for g, w in zip(ID, weight):
        p[g] += w
    return p


def mean_numerator(row, weight):
    return sum(r*w for r, w in zip(row, weight))


def option(p):
    index = p.index(max(p))
    value = mean_numerator(REWARD[index], p)
    return (value, index) if value > 0 else (0, -1)


def certify(found, directed, size, path, fallback=None):
    # The posterior is over persistent graphs. No observations from
    # future deployments are used. Code -1 declines and -2 means cap.
    if len(found) == len(HORIZONS):
        return
    p = combine(directed)
    n = sum(p)
    value, best = option(p)
    for h in HORIZONS:
        if h in found:
            continue
        locked = h*(TOP*n-value) <= COST*n
        if not locked and size < TIMES[-1]:
            continue
        if locked:
            score, action = value, best
        else:
            at_cap = mean_numerator(values(choose(fallback)), p)
            score, action = (at_cap, -2) if at_cap > 0 else (0, -1)
        check(0 <= score <= TOP*n, "Implementation bound")
        found[h] = dict(h=h, size=size, certified=locked, action=action, path=path,
                        expected_floor=score*10**12//(n*DENOM))


def implement(stop, last):
    code = stop["action"]
    if code == -1:
        return None
    if code == -2:
        check(stop["size"] == TIMES[-1] and not stop["certified"], "Premature fallback")
        return choose(last)
    check(0 <= code < 22 and stop["certified"], "Unknown policy code")
    return known(code)
