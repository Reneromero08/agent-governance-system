"""Batch the two groups without overwriting primary forecasts or changing their original match problem.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh batch210.py choices --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import contextmanager
from unittest.mock import patch

import band210
from band210 import FROZEN, check, committed, finish, options, pins, require, routed
import choose210
import four208
import reader208

SECONDARY = (3, 21, 28)
PREFIX = ("batch210.py", "retry210.py", "EDGE210.md", "retry.json", "predictions.json", "extension.json")
ALTERNATE = {"matches", "fourths", "geometry", "judge", "results"}


def union(name):
    data = check(name)
    extra = check("retry.json")
    require(tuple(v["packet"] for v in extra["rows"]) == SECONDARY, "Incomplete supplemental forecasts")
    if name == "predictions.json":
        waves = data["rows"]["fixed"]
        require(tuple(i for i, w in enumerate(waves) if w["abstained"]) == SECONDARY, "Primary status")
        for v in extra["rows"]:
            j = v["packet"]
            require(v["wave"]["fit"]["receipt"] == waves[j]["fit"]["receipt"] and
                    v["detail"]["product"] == data["details"][j]["product"] and
                    not v["wave"]["abstained"] and data["details"][j]["estimates"] is None, "Packet drift")
            waves[j], data["details"][j] = v["wave"], v["detail"]
    elif name == "extension.json":
        for v in extra["rows"]:
            j = v["packet"]
            require(data["rows"][j] is None, "Original extension would be replaced")
            data["rows"][j] = v["extension"]
    else:
        raise ValueError("Wrong union")
    return data


def alt(name):
    return "extra_"+name if name.removesuffix(".json") in ALTERNATE else name


def both(name):
    if name in ("predictions.json", "extension.json"):
        return union(name)
    return check(alt(name))


def sources(*names):
    return pins(*PREFIX, *(alt(n) for n in names))


def save(name, src, write, **data):
    finish(alt(name), src, write, secondary_packets=SECONDARY, **data)


@contextmanager
def batch(*more):
    with patch.multiple(band210, check=both, pins=sources, finish=save), \
            routed(choose210, *more):
        yield


def run(args):
    require(1 <= args.workers <= 4, "Worker count")
    committed("predictions", "extension")
    if args.stage in ("fifth", "choices"):
        committed("four")
    if args.stage in ("match", "fourth"):
        committed(*FROZEN)
    if args.stage == "fourth":
        committed("waves", "matches", "extra_matches")
    with batch():
        if args.stage == "four":
            four208.predict(args)
        elif args.stage == "fifth":
            four208.hold(args)
        elif args.stage == "choices":
            choose210.run(args.write)
        else:
            reader208.main(args)


if __name__ == "__main__":
    run(options(__doc__, ("four", "fifth", "choices", "match", "fourth")))
