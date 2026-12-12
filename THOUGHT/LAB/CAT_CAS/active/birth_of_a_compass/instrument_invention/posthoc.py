"""Separate follow-up on program shortening and exact control probabilities.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B posthoc.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesis of reversible instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from fractions import Fraction
from itertools import permutations
from math import comb

from run import replay, require
from device import Device
from search import substitute


def compact(word):
    """Use only the first appearance order in a successful nested word."""
    chain = tuple(reversed(dict.fromkeys(word)))
    return 2 * (chain + chain[-2:0:-1])


def permutation(dev, word):
    """Full action on packed bytes, computed without learner or sensor code."""
    state = bytes(range(16 << dev.k))
    for b in word:
        state = bytes(dev.ops[b][z] for z in state)
    return state


def controls(dev, pattern):
    """An exact count for this menu, using every candidate in each layer."""
    miss = Fraction(1)
    layers = []
    for depth in range(1, dev.k+2):
        hits = total = 0
        for order in permutations(dev.buttons, depth):
            word = order[:1]
            for b in order[1:]:
                word = substitute(pattern, word, (b,))
            action = permutation(dev, word)
            # Only the target can acquire a linear dependence on other inputs.
            # Check loan return, dirt independence and antipodal separation.
            clean = all((out >> 4) == (z >> 4) for z, out in enumerate(action))
            pure = all((out & 15) == (action[z & 15] & 15) for z, out in enumerate(action))
            split = all(action[x] ^ action[x ^ 15] != 15 for x in range(8))
            hits += clean and pure and split
            total += 1
        layers.append((hits, total))
        miss *= Fraction(comb(total-hits, 6), comb(total, 6))
    return layers, 1-miss


def followup(data):
    arms = data["arms"]
    pattern = arms["one"]["sample"]["message"]
    report = {}
    for k, name in enumerate(("one", "two", "three"), 1):
        optimum = data["minimum"][str(k)]["length"]
        count = 0
        rates = set()
        for seed, word, valid, *_ in arms[name]["outcomes"]:
            dev = Device(k, seed)
            require(valid, "A failed selection cannot be shortened")
            short = compact(word)
            require(permutation(dev, word) == permutation(dev, short), "Different action")
            require(len(short) == optimum, "Compression missed minimum")
            count += 1
            if k > 1:
                layers, prob = controls(dev, pattern)
                rates.add((tuple(layers), str(prob)))
        require(len(rates) <= 1, "Control probability depends on menu")
        report[name] = dict(matched=count, length=optimum, control=next(iter(rates), None))
    return report


if __name__ == "__main__":
    print(followup(replay()))
