"""Carry signed explanations and possible rates of agreement with one learned rule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B trust.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import dataclass

from beliefs import Forecast, SITES, mix, predict, update

ODDS = tuple(range(1, 32, 2))
MODES = ("current", "partial", "decoy", "rate", "keep", "fair")
STATIC = ("keep", "fair")
HALF = Forecast((1,)*16, 2)


def reference(warm):
    return max(range(96), key=warm.__getitem__)


def initialize(mode, warm):
    if mode == "current":
        return warm
    if mode in STATIC:
        return ()
    if mode == "rate":
        return (1,)*16
    if mode not in ("partial", "decoy") or warm[-1] % 16:
        raise ValueError("Unknown model or indivisible fallback")
    return warm[:-1] + (warm[-1]//16,)*16


def refresh(mode, w):
    if mode == "current":
        return mix(w)
    if mode in STATIC:
        return w
    base = (8,)*16 if mode == "rate" else (1,)*96+(2,)*16
    denominator = sum(w)
    return tuple(3968*v+denominator*b for v, b in zip(w, base, strict=True))


def pattern(mode, ref):
    return (ref+32) % 96 if mode == "decoy" else ref


@dataclass(frozen=True)
class Decision:
    prediction: Forecast
    weights: tuple


def forecast(mode, w, rules, ref):
    if mode == "fair":
        return Decision(HALF, ())
    word = rules[pattern(mode, ref)]
    if mode == "keep":
        return Decision(Forecast(tuple(word >> j & 1 for j in SITES), 1), ())
    before = refresh(mode, w)
    if mode == "current":
        return Decision(predict(before, rules), before)
    signed, grid = before[:-16], before[-16:]
    yes = sum(n*b for n, b in zip(ODDS, grid, strict=True))
    no = 32*sum(grid)-yes
    nums = tuple(32*sum(weight for h, weight in enumerate(signed) if rules[h] >> j & 1)
                 + (yes if word >> j & 1 else no) for j in SITES)
    return Decision(Forecast(nums, 32*sum(before)), before)


def learn(mode, decision, rules, ref, j, y):
    if j not in SITES or y not in (0, 1):
        raise ValueError("Expected one decoded audit")
    if mode in STATIC:
        return ()
    if mode == "current":
        return update(decision.weights, rules, j, y)
    before = decision.weights
    signed = tuple(v*(127 if rules[h] >> j & 1 == y else 1)
                   for h, v in enumerate(before[:-16]))
    match = rules[pattern(mode, ref)] >> j & 1 == y
    grid = tuple(4*(n if match else 32-n)*v for n, v in zip(ODDS, before[-16:], strict=True))
    return signed+grid
