"""Choose a measurement from public limits and purchased comparisons only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize a measurement for a surviving alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a decision about shared observations
"""
from functools import lru_cache
from math import isqrt, lcm, prod
from typing import NamedTuple

POLICIES = ("Sealed", "Next", "Cascade", "Open")
MATCH, DIFFER, DARK = "match", "differ", "dark"
ZERO, UNKNOWN = "bounded_zero", "unresolved"


class Decision(NamedTuple):
    verdict: str
    period: int
    steps: tuple


def passes(stages, value):
    """A cascade exposes only one final bit. A miss closes the gate."""
    for width in stages:
        value, remainder = divmod(value, width)
        if remainder:
            return False
    return True


def prime(n):
    """Only the successive-prime baseline requires primality."""
    return n > 1 and all(n % i for i in range(2, isqrt(n)+1))


@lru_cache(None)
def programs(policy, panel, capacity):
    if policy == "Sealed":
        return ()
    if policy == "Next":
        return tuple((m,) for m in range(max(panel)+1, capacity+1) if prime(m))
    if policy not in ("Cascade", "Open"):
        raise ValueError(policy)
    words = {}

    def extend(word, first, size):
        for i in range(first, len(panel)):
            m = size*panel[i]
            if m > capacity:
                break
            steps = word+(panel[i],)
            words[m] = steps
            extend(steps, i, m)

    extend((), 0, 1)
    if policy == "Open":
        for m in range(2, capacity+1):
            words.setdefault(m, (m,))
    return tuple(words[m] for m in sorted(words))


def construct(policy, panel, capacity, witness, unavailable):
    for word in programs(policy, panel, capacity):
        width = prod(word)
        if any(width % m == 0 for m in unavailable):
            continue
        # Send the two possible shifts through the proposed instrument.
        # A known response cannot refine the surviving family.
        if passes(word, 0) != passes(word, witness):
            return word
    return None


def decide(policy, prior, bound, capacity, ask):
    panel = tuple(m for m, _ in prior)
    if any(bit == DIFFER for _, bit in prior):
        return Decision(DIFFER, 0, ())
    unavailable = {m for m, bit in prior if bit == DARK}
    period = lcm(*(m for m, bit in prior if bit == MATCH))
    paid = []
    while True:
        if bound is not None and period > bound:
            return Decision(ZERO, period, tuple(paid))
        program = construct(policy, panel, capacity, period, unavailable)
        if program is None:
            return Decision(UNKNOWN, period, tuple(paid))
        reply = ask(program)
        paid.append((period, program, reply))
        if reply == DIFFER:
            return Decision(DIFFER, period, tuple(paid))
        if reply == MATCH:
            period = lcm(period, prod(program))
        elif reply == DARK:
            unavailable.add(prod(program))
        else:
            raise ValueError(reply)
