"""Post hoc exhaustive check of double errors in a single routing trace.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B redundancy.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering shared controls and independent routes to the task
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement

from routes import (HERE, RESULT, TASK, admissible, cost, digest, distance, encode,
                    require, search, word)


EXTRA = HERE / "redundancy.json"


def retry(commands, observed, request):
    # All seven-bit strings have a unique correction under the one-error
    # hypothesis. Ask for the disputed command again before trusting it.
    mask, = admissible(commands, observed)
    template = word(commands, mask)
    if (template ^ observed).bit_count() > 1:
        template ^= (1 << len(commands))-1
    difference = template ^ observed
    if not difference:
        return mask
    require(difference.bit_count() == 1, "Ambiguous correction")
    tick = difference.bit_length()-1
    return mask if request(commands[tick]) == ((template >> tick) & 1) else None


def decode(commands, raw):
    options = admissible(commands, raw)
    if not options:
        return None
    value, = options
    return value


def census(commands, method):
    extended = commands+(7,)
    totals, rate = Counter(), Counter()
    cost_total = Fraction()
    by_errors = {str(i): Counter() for i in range(3)}
    for k in range(8):
        for bias in (0, 1):
            original = word(extended, k) ^ (255*bias)
            # The eighth error is a potential next read. Marginalize over
            # both values even when that read is never purchased.
            for flips in range(256):
                raw = (original ^ flips) & 127
                paid = cost(commands, TASK)
                used = 7

                def request(command):
                    nonlocal used, paid
                    require(used == 7, "Multiple extra observations")
                    used = 8
                    paid += 1+command.bit_count()
                    return ((k & command).bit_count() % 2) ^ bias ^ (flips >> 7)

                if method == "seven":
                    answer = decode(commands, raw)
                elif method == "eight":
                    answer = decode(extended, raw | (request(7) << 7))
                elif method == "repeat":
                    answer = retry(commands, raw, request)
                else:
                    raise ValueError(method)
                status = "invalid" if answer is None else "correct" if answer == k else "wrong"
                errors = (flips & ((1 << used)-1)).bit_count()
                if errors <= 2 and (used == 8 or flips < 128):
                    by_errors[str(errors)][status] += 1
                d = flips.bit_count()
                prob = Fraction(49**(8-d), 16*50**8)
                rate[status] += prob
                cost_total += prob*paid
                totals["worst"] = max(totals["worst"], paid)
    require(sum(rate.values()) == 1, "Probability mass")
    return dict(by_actual_errors=by_errors, maximum_cost=totals["worst"],
                expected_cost=float(cost_total),
                iid_02={k: float(rate[k]) for k in ("correct", "invalid", "wrong")})


def analyze(write=False):
    commands, _ = search()
    require(commands == tuple(range(7)), "Unexpected probe")
    full = [p for p in combinations_with_replacement(range(8), 8) if distance(p) >= 4]
    covered = sum(len(admissible(commands, x)) == 1 for x in range(128))
    evaluations = {m: census(commands, m) for m in ("seven", "eight", "repeat")}
    data = dict(covered=covered, robust_eight=full, methods=evaluations,
                primary_sha256=digest(RESULT), source_sha256=digest(HERE / "redundancy.py"))
    if write:
        EXTRA.write_bytes(encode(data))
    require(EXTRA.read_bytes() == encode(data), "Different error census")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print(analyze(parser.parse_args().write))
