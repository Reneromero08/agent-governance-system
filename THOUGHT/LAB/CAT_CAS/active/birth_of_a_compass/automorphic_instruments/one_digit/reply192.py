"""Determine the smallest single-coordinate alphabet that guarantees a factor of 1.005.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reply192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from budget192 import budget, prime_list, ticks, width
from digitbase import check, finish, options, pins, require


def run(write):
    src = pins("reply192.py", "budget192.py", "prime_budget.json", "PrimeBudget.lean")
    summary, (lo, hi) = budget(2, prime_list())
    previous = check("prime_budget.json")
    require(summary == previous["series"]["2"] and summary["counts"]["200"]["count"] == 13,
            "Inconsistent product interval")
    target = Q(201, 200)**2
    w = width(41, 2)
    # D_p = p^(5/2)+p^(-5/2)-(p+1)/sqrt(p) >= 7/2 on all prime axes.
    # At p=2 use 21/(4 sqrt(2)) > 7/2. For larger p use (p^2-1)sqrt(p)-1/sqrt(p).
    require(21**2 > (4*Q(7,2))**2*2 and 8-1 > Q(7,2), "Denominator margin")
    rounded = 1+Q(1, 3500000)
    require(rounded < w, "Largest remaining coordinate is 41")
    results = {}
    for m in range(1, 13):
        # Best possible code uses equal log cells. Compare after clearing the m-th root.
        fail = lo**m > target**m*w**(m-1)
        # Construction with equal cells in the weight itself (simpler to implement).
        left = lo*(m-1+w)/(m*w)
        right = hi*rounded**12*(m-1+w)/(m*w)
        require(fail == (m <= 11) and (right <= target) == (m == 12), "Undecided threshold")
        results[str(m)] = dict(even_optimal_fails_exact=fail, uniform_passes_rounded=right <= target,
                               uniform_excess_ticks=ticks((left, right)))
    print("Message counts", {m: results[str(m)] for m in (10,11,12)})
    finish("reply_budget.json", src, write, scale=previous["scale"], records=results,
           scope="One coordinate only, at real s=5/2. Independent intervals, twelve weights through 37.")


if __name__ == "__main__":
    run(options(__doc__).write)
