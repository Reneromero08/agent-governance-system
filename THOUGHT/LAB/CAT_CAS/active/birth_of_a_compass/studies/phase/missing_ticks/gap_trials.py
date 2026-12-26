"""Pair each paid suffix with fixed, open, tracking and disclosed-interval readers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
from hashlib import sha256
from itertools import accumulate
import json
from math import log2

from elapsed import (GAPS, RULES, SCHEDULES, STEPS, cases, check, digest, encode,
                     journal, public, scenario, seal, HOME)
from filter_ticks import UNIT, observe
from reserve import evaluate


def gain(charges):
    return round(sum(log2(11*n/(67*UNIT)) for n in charges), 9)


def aligned(estimated, at):
    # Number of observations since the gap, including the observation
    # on which a third consecutive correct estimate first becomes known.
    for i in range(at+2, STEPS):
        if estimated[i-2:i+1] == bytes([1, 1, 1]):
            return i-at+1
    return None


def trial(i):
    row, fit, word = cases()[i]
    paid, receipt, skips, hidden = scenario(i)
    status = dict(i=i, tape=receipt, period=len(word), exact_word=word == fit["word"],
                  exact_chart=fit["chart"] == row["truth"])
    for s in SCHEDULES:
        steps = skips.get(s)
        data = dict(trail=sha256(encode(paid[s])).hexdigest(), steps=steps)
        for k in RULES:
            if k == "timed" and steps is None:
                continue
            record, log, charges = observe(public(row), fit, paid[s], k,
                                            steps if k == "timed" else None)
            log.update(evaluate(row, record))
            h = bytes.fromhex(log["high"])
            estimates = bytes.fromhex(log["estimated"])
            log.update(bits=gain(charges), mode_hits=sum((v*2 > UNIT) == b
                                                        for v, b in zip(h, hidden[s])),
                       squared=sum((v-UNIT*b)**2 for v, b in zip(h, hidden[s])))
            if steps is not None:
                actual = list(accumulate(steps))
                log.update(count_hits=sum(v == n for v, n in zip(estimates, actual)),
                           final_hit=estimates[-1] == actual[-1],
                           final_error=abs(estimates[-1]-actual[-1]))
            if s == "single":
                at = steps.index(1)
                check(at in GAPS, "Single-gap time")
                log["aligned"] = aligned(estimates, at)
            data[k] = log
        if s == "regular":
            check(data["fixed"] == data["timed"], "Unmatched regular")
        status[s] = data
    return status


def records():
    return [json.loads(line) for line in (HOME/"trials.jsonl").read_bytes().splitlines()]


def batch(write=False):
    out = bytearray()
    for i in range(len(cases())):
        out.extend(journal(trial(i)))
        if (i+1) % 20 == 0:
            print("Game transfers", i+1, flush=True)
    seal("trials.jsonl", bytes(out), write)
    print(digest("trials.jsonl"), flush=True)
