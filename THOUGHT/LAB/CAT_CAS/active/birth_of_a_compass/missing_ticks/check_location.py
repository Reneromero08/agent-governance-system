"""Verify exact likelihood decisions via two independent walks from each possible split.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product

from elapsed import HOME, check, read, seal, source_hashes
from location import optimal


@cache
def win(first_true, length, strict):
    # At a given true split, alternative splits farther away switch
    # one more informative position. Compare all prefixes. Earlier
    # competitors must lose strictly, later ones may tie.
    live = Counter({Fraction(1): 1})
    for i in range(length):
        fresh = Counter()
        high = first_true ^ (i % 2)
        for likelihood, n in live.items():
            for close, size in ((True, 4), (False, 7)):
                a, b = (15, 1) if close else (1, 9)
                if not high:
                    a, b = b, a
                relative = likelihood*b/a
                if relative < 1 or (relative == 1 and not strict):
                    fresh[relative] += n*size*a
        live = fresh
    return sum(live.values())


def sides(first, d):
    # Given boundary k after k pre-gap changes, walk left through
    # pre-gap observations and right through post-gap observations.
    # Both walks start in the same mode and alternate.
    return sum(win(first ^ ((k+1) % 2), k, True) *
               win(first ^ ((k+1) % 2), d-k, False) for k in range(d+1))


def brute(first, d):
    total = 0
    for hits in product((0, 1), repeat=d):
        choices = []
        for split in range(d+1):
            weight = 1
            for i, hit in enumerate(hits):
                high = first ^ (i % 2) ^ int(i >= split)
                weight *= ((60 if high else 4) if hit else (7 if high else 63))
            choices.append(weight)
        total += max(choices)
    return total


def run(write=False):
    check(source_hashes(HOME, ["location.json"])["location.json"] ==
          "fcd01e25106606dfe70cad2c77f544a2b78c339d1cad505620fc1562bc39a3f2", "Location pin")
    table = {}
    for first in (0, 1):
        for d in range(56):
            value = sides(first, d)
            check(value == optimal(first, d), "Other walk")
            if d <= 10:
                check(brute(first, d) == value, "Literal histories")
            table[first, d] = value
    for group in [read("location.json")["panel"], *read("location.json")["full"].values()]:
        check(sum(n for _, _, n, _ in group["shapes"]) == group["words"], "Wrong count")
        for first, changes, count, score in group["shapes"]:
            check(count > 0 and table[first, changes] == score, "Wrong shape")
    out = dict(hashes=source_hashes(HOME, ["location.json", "check_location.py"]),
               masses=[[b, d, v] for (b, d), v in table.items()], brute_through=10)
    seal("walks.json", out, write)
    print("Independent timestamp calculations", len(table))
    return out
