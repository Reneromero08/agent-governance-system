"""Construct whole-panel ambiguities at the midpoint of a change in coordinates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B swaps.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from functools import lru_cache
from math import gcd

from lab import require
from oracle import lift


def swaps(before, goal):
    """Independently sort by moving a desired value into its final position."""
    working = list(before)
    for j, value in enumerate(goal):
        if working[j] != value:
            k = working.index(value, j+1)
            working[j], working[k] = working[k], working[j]
            yield j, k
    require(tuple(working) == tuple(goal), "Incomplete path")


def split(law, unit):
    m = len(law)
    scaled = tuple(unit*x % m for x in law)
    path = tuple(swaps(law, scaled))
    midpoint = list(law)
    for i, j in path[:len(path)//2]:
        midpoint[i], midpoint[j] = midpoint[j], midpoint[i]
    inv = pow(unit, -1, m)
    left = tuple(inv*x % m for x in midpoint)
    right = tuple(midpoint)
    d1, d2 = len(tuple(swaps(law, left))), len(tuple(swaps(law, right)))
    require(d1+d2 == len(path) and 0 <= d1-d2 <= 1, "Not a shortest midpoint")
    return left, right, d1, d2


@lru_cache(None)
def price(m, unit):
    return len(tuple(swaps(range(m), tuple(unit*x % m for x in range(m)))))


def closest(device, live):
    """Try every change isolated to one maximal prime-power coordinate."""
    period, z = device.period, device.origin
    sizes = {len(device.laws[i]) for i in live}
    # A maximal composite can also be coprime with its complement,
    # for example if all its prime valuations are maximal. Compute
    # the elementary components independently before lifting.
    from lab import pop
    powers = pop.powers(sizes)
    maximal = [max(m for m in powers if powers[m] == p) for p in sorted(set(powers.values()))]
    trials = []
    for m in maximal:
        for v in range(1, m):
            if gcd(m, v) != 1 or (v-1)*z % m == 0:
                continue
            u = lift(period, m, v)
            bound = max(price(n, u % n) for n in sizes)
            trials.append((bound, m, v, u))
    return min(trials)


def worlds(device, live):
    price_max, size, scale, u = closest(device, live)
    left, right = list(device.laws), list(device.laws)
    radii = [0, 0]
    for i in live:
        a, b, r, s = split(device.laws[i], u)
        left[i], right[i] = a, b
        radii[0], radii[1] = max(radii[0], r), max(radii[1], s)
        m = len(a)
        require(all((v*u-w) % m == 0 for v, w in zip(a, b, strict=True)), "Word leak")
    z, period = device.origin, device.period
    first = (1, 0)
    second = tuple((z+u*(x-z)) % period for x in first)
    a, b, _ = device.row
    for x, y in zip(first, second, strict=True):
        require((b+a*y-u*(b+a*x)) % period == 0, "Preparation leak")
    different = [m for m in device.live.widths if second[1] % m]
    require(different and max(radii) == (price_max+1)//2, "Failed obstruction")
    report = dict(component=size, scale=scale, unit=u, distance=price_max,
                  radii=radii, second=second, different=sorted(different))
    return report, ((first, tuple(left)), (second, tuple(right)))
