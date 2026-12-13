"""Apply the frozen instruments to 222 through 224 with isolated records.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band222.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch

import band220 as prior
import digitbase
from digitbase import HERE, options, require

LOW, CEILING = 222, 224
WIDTH, COUNT = CEILING+30, 4*(CEILING-8)+1
JOURNAL = HERE/"t222_integrals.jsonl"
COMMON = ("band222.py", "TRANSFER222.md", *prior.COMMON)
REGISTRATION = "ccb46b01a4932a49ff44c7e980f776b91383311f52893e9368c7221d4cf2bf70"
SEALED = (*prior.SEALED, "radius", "profile", "clip", "shared")


def path(name):
    if name in ("t208_integrals.jsonl", "t218_integrals.jsonl", "t220_integrals.jsonl"):
        return JOURNAL.name
    if name in ("rules.json", "t218_rules.json"):
        return "t218_rules.json"
    if name.endswith(".json") and "/" not in name:
        if name.startswith("t222_"):
            return name
        require(not (name[0]=="t" and name[1:4].isdigit()), "Wrong band")
        return "t222_"+name
    return name


def finish(name, src, write, **data):
    f = HERE/path(name)
    require(f.parent==HERE and f.name.startswith("t222_") and not f.is_symlink(), "Foreign output")
    require(not write or not f.exists(), "Use --check to replay")
    digitbase.finish(f.name, src, write, **data)


def preflight(write):
    require(sha256(prior.frozen("TRANSFER222.md")).hexdigest()==REGISTRATION, "Registration drift")
    if write:
        for k in ("waves", "weights", "direct", "matches", "midpoint_matches", "replies"):
            require(not (HERE/path(k+".json")).exists(), "Comparisons have begun")
        require(not JOURNAL.exists(), "Journal already started")


@contextmanager
def route():
    # Import the consumers inside this context, before they bind the settings.
    with patch.multiple(prior, LOW=LOW, CEILING=CEILING, WIDTH=WIDTH, COUNT=COUNT,
                        JOURNAL=JOURNAL, COMMON=COMMON, path=path, finish=finish, preflight=preflight):
        yield


def run(args):
    with route():
        if args.stage in prior.POST:
            prior.committed(*SEALED)
        if args.stage in ("policy","strategy"):
            import failures220
            failures220.run(args)
        else:
            prior.run(args)


if __name__=="__main__":
    run(options(__doc__, (*prior.PRE, *prior.POST)))
