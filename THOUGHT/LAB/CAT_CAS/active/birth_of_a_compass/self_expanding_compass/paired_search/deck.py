"""Private population and reversible parity instrument, unavailable to the search worker.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
from functools import lru_cache
from random import Random

from bridge import check, digest


def wiring(round_no, offset, index):
    seed = 62000000+10000*round_no+offset+index
    r = Random(seed)
    p = r.randrange(64)
    q = p ^ (1 << r.randrange(6))
    future = r.sample([u for u in range(64) if u not in (p, q)], 2)
    key = Random(seed+9270000)
    axis = (2, 4, 1)[round_no-1] if key.randrange(4) else key.randrange(6)
    groups = ([1, 2, 4, 8, 16, 32], list(range(2, 64, 7)), list(range(8, 16)))
    shift = key.choice(groups[round_no-1]) if key.randrange(8) else key.randrange(64)
    return dict(cues=[p, q, *future], signs=[key.randrange(2) for _ in range(4)],
                axis=axis, shift=shift, absent=offset == 3000, seed=seed)


def pattern(cue, axis, shift):
    return (((cue << axis) | (cue >> (6-axis))) & 63) ^ shift


def arm(x, y, query):
    return ((x & (8 | (query & 7))).bit_count() & 1,
            (y & (8 | (query >> 3))).bit_count() & 1)


@lru_cache(None)
def deck(code, sign):
    if code is None:
        return tuple((x, y) for x in range(16) for y in range(16))
    return tuple((x, y) for x in range(16) for y in range(16)
                 if sum(arm(x, y, code)) % 2 == sign)


def measure(config, slot, query):
    check(type(query) is int and 0 <= query < 64 and type(slot) is int and 0 <= slot < 4,
          "Invalid probe")
    code = pattern(config["cues"][slot], config["axis"], config["shift"])
    pairs = deck(None if config["absent"] else code, config["signs"][slot])
    rng = Random(config["seed"]*512+64*slot+query)
    before, after = bytearray(), bytearray()
    total = 0
    for x, y in pairs:
        loan, meter = rng.getrandbits(1), 0
        before.append(loan)
        a, b = arm(x, y, query)
        for step in range(2):
            meter ^= loan
            loan ^= a
            loan ^= b
            meter ^= loan
            loan ^= b
            loan ^= a
            if not step:
                total += 1-2*meter
        after.append(loan+2*meter)
    check(before == after, "Unrestored probe")
    return total, [len(pairs), digest(before), digest(after)]
