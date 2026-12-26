"""Carry switch and lag hypotheses using only the ordered command and sign stream.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B timescale.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning the time separation of informative interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from functools import lru_cache
from math import prod
from typing import NamedTuple

LOOKS = (64, 128, 256, 512)
DELAYS = tuple(range(1, 129))
SUBSETS = tuple(range(8))
RULES = ("joint", "repeat", "adjacent")
CUTOFF, RATIO, ONE_STEP = 204800, 25600, 1600
PARITY = tuple(bytes((x & h).bit_count() % 2 for x in SUBSETS) for h in SUBSETS)
POW3 = tuple(3**i for i in range(max(LOOKS)+1))
# Four independent sign flips with probability 1/25.
DEN = 25**4
MISS = (DEN - 23**4)//2
HIT = DEN - MISS
STEP = 16*DEN


class Choice(NamedTuple):
    mask: int | None
    delay: int | None
    readings: int
    cost: int
    masks_above: int
    delays_left: int | None


def residuals(trace):
    """Pack time from the low bit up. The output and the three commands suffice."""
    xs = [0]*3
    y = 0
    for i, (x, bit) in enumerate(trace):
        if x not in SUBSETS or bit not in (0, 1):
            raise ValueError("Invalid command or sign")
        y |= bit << i
        for k in range(3):
            xs[k] |= ((x >> k) & 1) << i
    words = [y]
    for column in xs:
        words += [word ^ column for word in words]
    return words


def scores(word, n):
    """Common denominator 2**n, including the first j unscored signs."""
    return tuple(POW3[n-j-((word ^ (word >> j)) & ((1 << (n-j))-1)).bit_count()] << j
                 for j in range(1, min(n, len(DELAYS))+1)) + (1 << n,)*max(0, len(DELAYS)-n)


def lane_mass(bits):
    """Forward sum over both hidden signs, with denominator STEP**len(bits)."""
    if not bits:
        return 1
    a, b = 8*HIT, 8*MISS
    if bits[0]:
        a, b = b, a
    for sign in bits[1:]:
        u, v = 15*a+b, a+15*b
        if sign:
            a, b = u*MISS, v*HIT
        else:
            a, b = u*HIT, v*MISS
    return a+b


short_lane = lru_cache(maxsize=8192)(lane_mass)


def weights(word, n):
    """All 128 likelihoods share STEP**n. Each column is an independent chain."""
    z = bytes((word >> t) & 1 for t in range(n))
    mass = []
    for d in DELAYS[:n-1]:
        lane = short_lane if n <= 12*d else lane_mass
        mass.append(prod(lane(z[offset::d]) for offset in range(d)))
    return tuple(mass) + ((STEP//2)**n,)*(len(DELAYS)-len(mass))


def survivors(word, n):
    mass = weights(word, n)
    top = max(mass)
    return tuple(d for d, value in zip(DELAYS, mass, strict=True) if RATIO*value > top)


def checkpoint(trace, pending=RULES):
    n = len(trace)
    if n not in LOOKS:
        raise ValueError("Unknown checkpoint")
    cost = n + sum(x.bit_count() for x, _ in trace)
    words = residuals(trace)
    table = [scores(word, n) for word in words]
    peaks = [max(row) for row in table]
    eligible = [k for k in SUBSETS if peaks[k] >= CUTOFF << n]
    choices = {}
    if "joint" in pending:
        h = eligible[0] if len(eligible) == 1 else None
        keep = survivors(words[h], n) if h is not None else None
        d = keep[0] if keep and len(keep) == 1 else None
        choices["joint"] = Choice(h, d, n, cost, len(eligible), len(keep) if keep else None)
    if "repeat" in pending:
        best = max(peaks)
        winners = [(k, d) for k in eligible if peaks[k] == best
                   for d, value in enumerate(table[k], 1) if value == best]
        h, d = winners[0] if len(winners) == 1 else (None, None)
        choices["repeat"] = Choice(h, d, n, cost, len(eligible), None)
    if "adjacent" in pending:
        here = [k for k in SUBSETS if table[k][0] >= ONE_STEP << n]
        h = here[0] if len(here) == 1 else None
        choices["adjacent"] = Choice(h, 1 if h is not None else None, n, cost, len(here), None)
    return choices


def assess(stream, looks=LOOKS):
    """Never inspect a later reading to decide at an earlier checkpoint."""
    if not looks or looks != LOOKS[:len(looks)]:
        raise ValueError("Expected a prefix of the registered schedule")
    feed = iter(stream)
    frozen, history, trace = {}, {}, []
    for n in looks:
        pending = [rule for rule in RULES if rule not in frozen]
        if pending:
            while len(trace) < n:
                trace.append(next(feed))
            current = checkpoint(trace, pending)
            frozen.update({k: v for k, v in current.items() if v.delay is not None})
        else:
            current = {}
        history[str(n)] = {**frozen, **current}
    return history


def predict(choice, commands):
    if choice.delay is None:
        return {}
    h, d = choice.mask, choice.delay
    if len(commands) < 128+2*d:
        raise ValueError("Incomplete validation stream")
    return {label: [PARITY[h][commands[t] ^ commands[t+lag]] for t in range(128)]
            for label, lag in (("chosen", d), ("adjacent", 1), ("double", 2*d))}
