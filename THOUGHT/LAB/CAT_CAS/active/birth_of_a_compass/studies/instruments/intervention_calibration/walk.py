"""Recover the inverse command list from hits on fresh copies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B walk_test.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 calibrate interventions on hidden primitive sums
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision
"""
from typing import NamedTuple


class Recovery(NamedTuple):
    inverse: tuple
    alarm: bool | None


def recover(p, target, ask):
    """ask(total, m, n) reads after pulse m and optional pulse n."""
    stop = Recovery((), None)

    def seek(total, first, guess):
        def hit(m):
            if first is None:
                return ask(total, m, None)
            return ask(total, first, m)
        if hit(guess):
            return guess
        for m in range(p):
            if m != guess and hit(m):
                return m
        return None

    u = seek(False, None, target)
    if u is None:
        return stop
    zero = seek(False, u, 0)
    if zero is None:
        return stop
    inverse = [zero]
    step = 1
    for k in range(1, p):
        # F(y) = r-k. Guess using affine spacing, but require the hit.
        y = seek(True, inverse[-1], (u-k*step) % p)
        if y is None:
            return stop
        if k == 1:
            step = (u-y) % p
        # F(next) = r-F(y) = k. No affine assumption in this inference.
        nxt = seek(False, y, (zero+k*step) % p)
        if nxt is None or nxt in inverse:
            return stop
        inverse.append(nxt)
    m = inverse[target]
    hit = ask(False, m, None)
    if hit != (u == m):
        return stop
    return Recovery(tuple(inverse), not hit)
