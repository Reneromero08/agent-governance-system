"""Predict fourth faces, buy one comparison and revise the distribution over rules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B revision.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing and revising learned preferences across equivalent sensor fits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import dataclass

SITES = tuple(range(16))
MASK = 65535
BASE = (1,)*96 + (32,)
MODES = ("frozen", "cumulative", "adaptive", "random")


def vote(ones):
    if not 0 <= ones <= 256:
        raise ValueError("Invalid comparison count")
    return int(ones >= 144) if max(ones, 256-ones) >= 144 else None


def visible(counts):
    if len(counts) != 48:
        raise ValueError("Only the three public faces are allowed")
    labels = [vote(n) for n in counts]
    if None in labels:
        return None
    return sum(y << z for z, y in enumerate(labels))


def translations(observed):
    # Two source bits, four translation bits and an optional output flip.
    predictions = []
    for face in range(3):
        for shift in SITES:
            word = sum(((observed >> (16*face+(j ^ shift))) & 1) << j for j in SITES)
            predictions.extend((word, word ^ MASK))
    return tuple(predictions)


def mix(weights):
    # Common denominator 32*128*total. Integer weights preserve ties.
    total = sum(weights)
    return tuple(31*128*w + total*b for w, b in zip(weights, BASE, strict=True))


def update(weights, rules, j, label):
    if label not in (0, 1) or j not in SITES:
        raise ValueError("A valid observation is required")
    return tuple(w * (127 if (word >> j & 1) == label else 1)
                 for w, word in zip(weights[:-1], rules, strict=True)) + (64*weights[-1],)


@dataclass(frozen=True)
class Forecast:
    numerators: tuple
    denominator: int

    def dispute(self):
        return min(SITES, key=lambda j: abs(2*self.numerators[j]-self.denominator))


def predict(weights, rules, answered=None):
    other, width = (1, 2) if answered is None else (8-answered, 15)
    nums = tuple(width*sum(w for w, rule in zip(weights[:-1], rules, strict=True)
                           if rule >> j & 1) + other*weights[-1] for j in SITES)
    return Forecast(nums, width*sum(weights))


def prepare(mode, weights, rules, random_site):
    if mode not in MODES:
        raise ValueError("Unknown strategy")
    before = mix(weights) if mode in ("adaptive", "random") else weights
    prior = predict(before, rules)
    ask = random_site if mode == "random" else prior.dispute()
    return before, prior, ask


def take(mode, weights, rules, random_site, buy):
    before, prior, ask = prepare(mode, weights, rules, random_site)
    n = buy(ask)
    y = vote(n)
    if y is None:
        return weights, (ask, n, prior, None, weights)
    posterior = update(before, rules, ask, y)
    after = predict(posterior, rules, y)
    carried = weights if mode == "frozen" else posterior
    return carried, (ask, n, prior, after, posterior)
