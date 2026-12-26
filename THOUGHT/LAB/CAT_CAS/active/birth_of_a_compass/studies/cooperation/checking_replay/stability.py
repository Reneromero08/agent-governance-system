"""Price the number of protected seven-command purchases separately from attempts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
from collections import Counter
from functools import cache
from itertools import product

from wiring import HOME, POPULATIONS, check, digest, encode, seal, source_hashes
from certificates import attainable, cheapest, menus
from evidence import ALL, POSITIVE, covers

PIN = "911dd6f1b81f743695206a149d7fa9fbd637ae9e1b9749f3845ebef4a92a63e6"


def minimum(j, prices):
    # Allow unlimited cheap measurements. Eliminate every opponent
    # excluded by at least one free observation before buying stability.
    others = (ALL ^ POSITIVE) if POSITIVE >> j & 1 else POSITIVE
    paid = []
    for f, cost in prices.items():
        if covers(f) >> j & 1:
            if cost:
                paid.append((cost, covers(f)))
            else:
                others &= covers(f)

    @cache
    def solve(rest):
        if not rest:
            return 0
        rival = rest & -rest
        return min(price+solve(rest & accept) for price, accept in paid if not rival & accept)

    out = solve(others)
    solve.cache_clear()
    return out


def report(write=False):
    check(digest("certificates.json") == PIN, "Different cost records")
    cheap = menus(6)
    for width in (7, 8):
        check(menus(width).keys()-cheap.keys() == {1}, "Unknown protected outcome")
    check(all(a & b in cheap or not a & b for a, b in product(cheap, repeat=2)), "Free intersection")
    faces = attainable(8)
    prices = {f: sum(c >= 7 for c, _, _ in packets) for f, (_, packets) in faces.items()}
    # Enumerate ALL choices to ensure no face has a cheaper realization
    # in this currency. Only the perfect-only type requires protection.
    from wiring import library
    masks, groups = library()
    for types in product(menus(8), repeat=3):
        f = 0
        for x, group in enumerate(groups):
            for m in group:
                if all((1 << (v.bit_count()//2)) & t for v, t in zip(masks[m], types)):
                    f |= 1 << x
                    break
        check(not f or prices[f] <= types.count(1), "Cheaper realization")
    cases = []
    for j, support in enumerate(POPULATIONS):
        attempts, witness = cheapest(j, faces)
        needed = minimum(j, prices)
        check(sum(prices[f] for f in witness) == needed, "Trade-off in the minima")
        cases.append(dict(support=support, attempts=attempts, protected=needed, witness=witness))
    counts = Counter((c["protected"], c["attempts"]) for c in cases)
    summary = [[k, c, n] for (k, c), n in sorted(counts.items())]
    record = dict(hashes=source_hashes(HOME, ["certificates.json", "stability.py"]),
                  prices=prices, counts=summary, cases=cases)
    seal("stability.json", encode(record), write)
    print("Protected purchases, attempts, populations", summary)
    return record
