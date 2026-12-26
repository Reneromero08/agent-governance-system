"""Strip world assignments and connect a blind sequential replay to the scored run.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B project_observations.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
import json
from pathlib import Path

from paired_views import HERE, ARMS, RECORDS, buyer, view, digest, encode, journal, seal, require
from online import TRACE, RESULT
from beliefs import vote
from blind_replay import OBSERVED, commitment, redacted, shared
from shrinkage import UNIT, T
from paired_views import coherent, schedule

BLIND = HERE / "blind.json"


def projection():
    trace = iter(map(json.loads, TRACE.read_bytes().splitlines()))
    for row in map(json.loads, RECORDS.read_bytes().splitlines()):
        if row["i"] < 16:
            j = row["q"]
            bit = vote(buyer(row, row["truth"][0])(j))
            answers = [[j, bit]]*len(ARMS)
        else:
            item = next(trace)
            require((row["s"], row["i"]) == (item["s"], item["i"]), "Clock mismatch")
            answers = [[item["outcomes"][arm][0], vote(item["outcomes"][arm][1])] for arm in ARMS]
        yield [view(row), answers]


def check(write=False):
    seal(OBSERVED, journal(projection()), write)
    # Compare choices and the score of the actual predictions. No access to
    # simulator labels inside the blind observer or its driver.
    forecasts = list(redacted(OBSERVED.read_bytes()))
    choices = iter(forecasts)
    losses = dict.fromkeys(ARMS, 0)
    records = iter(map(json.loads, RECORDS.read_bytes().splitlines()))
    plans = {s: schedule(s) for s in range(800, 832)}
    for entry in map(json.loads, TRACE.read_bytes().splitlines()):
        row = next(records)
        while row["i"] < 16:
            row = next(records)
        ref = shared.translations(row["public"])[entry["ref"]]
        for arm in ARMS:
            actual = next(choices)
            cell = entry["outcomes"][arm]
            require(cell[2:7] == actual[:5], "Different causal output")
            # Score only after the complete blind replay has finished.
            word = row["truth"][int(not coherent(arm, row["i"], plans[row["s"]]))]
            outcomes = [int((word ^ ref) >> j & 1 == 0) for j in range(16)]
            losses[arm] += sum((p-UNIT*T*y)**2
                               for p, y in zip(actual[5:], outcomes, strict=True))
    data = json.loads(RESULT.read_bytes())
    for name in ["only_rule", "only_shuffle", "random"]:
        require(losses[name] == data["totals"][name]["online"], "Control loss differs")
    require(losses["forward"]+losses["reverse"] == data["totals"]["primary"]["online"]
            and next(choices, None) is None, "Primary loss differs")
    result = dict(choices=len(forecasts), commitment=commitment(forecasts), observed=digest(OBSERVED),
                  engine=digest(HERE / "blind_replay.py"), library=digest(Path(shared.__file__)),
                  projection=digest(HERE / "project_observations.py"), scores=digest(RESULT))
    seal(BLIND, encode(result), write)
    print("Blind forecast commitment", result["commitment"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    check(parser.parse_args().write)
