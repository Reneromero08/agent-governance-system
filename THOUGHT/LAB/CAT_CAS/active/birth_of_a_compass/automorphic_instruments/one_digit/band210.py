"""Replay the unmodified 208 instruments on new inputs using separate names and custody checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band210.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import ExitStack, contextmanager
import subprocess
from unittest.mock import patch

import digitbase as base
from digitbase import HERE, options, require
import band208
import reference208
import reader208
import predict208
import four208
import direct208

LOW, CEILING = 210, 212
WIDTH, COUNT = CEILING+30, 4*(CEILING-8)+1
JOURNAL = HERE/"t210_integrals.jsonl"
STAGES = ("panel", "search", "predict", "extend", "four", "fifth", "wave", "match", "fourth", "direct")
FROZEN = ("eleven", "search", "predictions", "extension", "four", "fifth", "choices")
COMMON = ("band210.py", "TRANSFER210.md", "../compass_cpu.sh", "band208.py", "TRANSFER208.md",
          "band206.py", "TRANSFER206.md", "band194.py", "band196.py", "band198.py", "band200.py",
          "band202.py", "band204.py")


def path(name):
    if name == "t208_integrals.jsonl":
        return JOURNAL.name
    if name.endswith(".json") and "/" not in name:
        require(not name.startswith("t208_"), "Prior panel requested")
        if not name.startswith("t210_"):
            return "t210_"+name
    return name


def pins(*names):
    return base.pins(*COMMON, *(path(n) for n in names))


def check(name):
    return base.check(path(name))


def finish(name, src, write, **data):
    p = path(name)
    require(p.startswith("t210_") and not (HERE/p).is_symlink(), "Output path")
    require(not write or not (HERE/p).exists(), "Use --check for a completed stage")
    if name == "four.json":
        data["scope"] = "Four-reading predictions on unseen states. No new prime inputs."
    if name == "feedback.json":
        data["scope"] = "Check signed and median corrections against sealed choices on the new band."
    base.finish(p, src, write, **data)


def committed(*keys):
    for key in keys:
        p = path(key+".json")
        check(p)
        blob = subprocess.check_output(["git", "show", "HEAD:./"+p], cwd=HERE)
        require(blob == (HERE/p).read_bytes(), "Uncommitted input "+p)


@contextmanager
def routed(*more):
    # Scope the old modules' imported bindings. All numerical rules stay fixed.
    bindings = dict(pins=pins, path=path, check=check, finish=finish, CEILING=CEILING,
                    LOW=LOW, WIDTH=WIDTH, COUNT=COUNT, JOURNAL=JOURNAL)
    with ExitStack() as stack:
        for module in (reference208, reader208, predict208, four208, direct208, *more):
            attrs = {k: v for k, v in bindings.items() if hasattr(module, k)}
            stack.enter_context(patch.multiple(module, **attrs))
        yield


def run(args):
    require(1 <= args.workers <= 4, "One to four workers")
    stage = args.stage
    if stage == "fifth":
        committed("four")
    if stage in ("wave", "match", "fourth", "direct"):
        committed(*FROZEN)
    if stage in ("fourth", "direct"):
        committed("waves", "matches")
    with routed():
        if stage in ("panel", "wave"):
            reference208.main(args)
        elif stage == "direct":
            direct208.run(args)
        elif stage == "extend":
            predict208.run(args)
        elif stage == "four":
            four208.predict(args)
        elif stage == "fifth":
            four208.hold(args)
        else:
            reader208.main(args)


if __name__ == "__main__":
    run(options(__doc__, STAGES))
