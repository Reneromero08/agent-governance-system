"""Prior chance of unanimity, with no frame enumeration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Forecast:
    images: tuple
    rank: int
    consistent: bool

    @property
    def probability(self):
        return Fraction(int(self.consistent), 1 << self.rank)


def eliminate(images, i, j):
    """Reduce binary rows, preserving coefficient rank even on contradiction."""
    pivots = {}
    consistent = True
    for a, b, sign in images:
        bits = (1 << i) ^ (1 << j) ^ (1 << a) ^ (1 << b)
        while bits:
            top = bits.bit_length() - 1
            if top not in pivots:
                pivots[top] = bits, sign
                break
            used, rhs = pivots[top]
            bits ^= used
            sign ^= rhs
        else:
            if sign:
                consistent = False
    return Forecast(images, len(pivots), consistent)


def extend(routes, origin, start):
    """Force the commuting map on the component of origin, or reject a seed."""
    wiring = {origin: start + 1}
    used = {start}
    live = [origin]
    while live:
        p = live.pop()
        v = wiring[p]
        for route in routes:
            u = abs(route[p]) - 1
            dest = route[abs(v)-1] * (1 if (route[p] > 0) == (v > 0) else -1)
            if u in wiring:
                if wiring[u] != dest:
                    return None
            elif abs(dest)-1 in used:
                return None
            else:
                wiring[u] = dest
                used.add(abs(dest)-1)
                live.append(u)
    return wiring


def forecast(routes, i, j):
    """Routes use signed 1-based ports. Query positions are zero-based."""
    if not routes:
        raise ValueError("Supply at least one route (use identity for no information)")
    n = len(routes[0])
    if not (0 <= i < n and 0 <= j < n):
        raise ValueError("Unknown port")
    if any(sorted(map(abs, a)) != list(range(1, n+1)) for a in routes):
        raise ValueError("Expected signed permutations of equal size")
    images = set()
    for start in range(n):
        wiring = extend(routes, i, start)
        if wiring is None:
            continue
        if j not in wiring:
            # The identity and one whole-component reversal are sufficient
            # witnesses of impossibility. Return just that contradiction.
            lo, hi = sorted((i, j))
            return eliminate(((lo, hi, 0), (lo, hi, 1)), i, j)
        a, b = wiring[i], wiring[j]
        lo, hi = sorted((abs(a)-1, abs(b)-1))
        images.add((lo, hi, int(a*b < 0)))
    if not images:
        raise ArithmeticError("Identity missing")
    return eliminate(tuple(sorted(images)), i, j)
