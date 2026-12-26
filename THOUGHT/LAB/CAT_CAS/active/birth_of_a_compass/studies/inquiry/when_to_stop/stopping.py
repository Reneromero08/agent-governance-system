"""Sequential decisions from one vote at a time, with no access to simulation state.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 stopping under noisy evidence and Q34 agreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from functools import lru_cache
from math import comb
from typing import NamedTuple


LIMIT = 128
BUDGETS = (2, 4, 8, 16, 24, 32, 64, 128)
ANSWER = 200
DECLINE = 100


class Decision(NamedTuple):
    answer: int | None
    spent: int
    reason: str


@lru_cache(maxsize=None)
def boundary(n, k, cap=LIMIT):
    """k votes favor the first frozen model. The common denominator is 2^n."""
    if not 0 <= k <= n <= cap:
        raise ValueError("Invalid vote count")
    a, b, den = 3**k, 3**(n-k), 2**n
    if max(a, b) >= ANSWER * den:
        return Decision(int(b > a), n, "answer")
    if DECLINE * max(a, b) <= den:
        return Decision(None, n, "weak")
    if n == cap:
        return Decision(None, n, "cap")
    return None


def sequential(votes, cap=LIMIT):
    k = 0
    for n, vote in enumerate(votes, 1):
        if vote not in (0, 1):
            raise ValueError("Expected a binary vote")
        k += int(vote)
        decision = boundary(n, k, cap)
        if decision is not None:
            return decision
    raise ValueError("Truncated stream")


@lru_cache(maxsize=None)
def significant(n, k):
    # Exact symmetric two-sided test of p = 1/2, at a single fixed look.
    tail = sum(comb(n, t) for t in range(min(k, n-k)+1))
    return 2*100*tail <= 2**n


def fixed(votes, n, selective):
    if not 0 < n <= len(votes):
        raise ValueError("Budget unavailable")
    k = sum(votes[:n])
    if selective and not significant(n, k):
        return Decision(None, n, "budget")
    return Decision(int(2*k < n), n, "answer")
