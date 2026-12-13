"""Reuse the registered instruments on 220 to 222 without changing their implementations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band220.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import subprocess
from unittest.mock import patch

import band218 as base
from digitbase import HERE, options, require
import digitbase

LOW, CEILING = 220, 222
WIDTH, COUNT = CEILING+30, 4*(CEILING-8)+1
JOURNAL = HERE/"t220_integrals.jsonl"
SEALED = (*base.SEALED, "reach", "requests")
PRE = (*base.STAGES, "strategy")
POST = ("wave", "match", "fourth", "direct", "weights", "fold", "phase", "pencil")
COMMON = ("band220.py", "TRANSFER220.md", *base.COMMON)
REGISTRATION = "1e1a05b408fd85a34cd81a5d4263bf05743e38c33df06d90d77d9f9979b23c0a"


def path(name):
    if name in ("t208_integrals.jsonl", "t218_integrals.jsonl"):
        return JOURNAL.name
    if name in ("rules.json", "t218_rules.json"):
        return "t218_rules.json"
    if name.endswith(".json") and "/" not in name:
        if name.startswith("t220_"):
            return name
        require(not (name[0]=="t" and name[1:4].isdigit()), "Wrong band")
        return "t220_"+name
    return name


def pins(*names):
    return digitbase.pins(*COMMON, *(path(n) for n in names))


def check(name):
    return digitbase.check(path(name))


def finish(name, src, write, **data):
    f = HERE/path(name)
    require(f.parent==HERE and f.name.startswith("t220_") and not f.is_symlink(), "Foreign output")
    require(not write or not f.exists(), "Use --check to replay")
    digitbase.finish(f.name, src, write, **data)


def frozen(name):
    b = (HERE/name).read_bytes()
    require(subprocess.check_output(["git", "show", "HEAD:./"+name], cwd=HERE)==b, "Uncommitted "+name)
    return b


def committed(*names):
    for n in names:
        f = path(n+".json")
        check(f)
        frozen(f)


def preflight(write):
    require(sha256(frozen("TRANSFER220.md")).hexdigest()==REGISTRATION, "Registration drift")
    if write:
        for k in ("waves", "weights", "direct", "matches", "midpoint_matches", "replies"):
            require(not (HERE/path(k+".json")).exists(), "Comparisons have begun")
        require(not JOURNAL.exists(), "Journal already started")


@contextmanager
def translated(*modules):
    # Patch only imported band settings and record routing. The nested
    # dispatch in band218.routed still supplies the original solver context.
    bindings = dict(LOW=LOW, CEILING=CEILING, WIDTH=WIDTH, COUNT=COUNT, JOURNAL=JOURNAL,
                    check=check, path=path, pins=pins, committed=committed, finish=finish, SEALED=SEALED)
    with ExitStack() as stack:
        for mod in (base, *modules):
            attrs = {k:v for k,v in bindings.items() if hasattr(mod,k)}
            # strategy218.WIDTH is its local step, not the search bandwidth.
            if mod is not base:
                attrs.pop("WIDTH", None)
                attrs.pop("COUNT", None)
            if attrs:
                stack.enter_context(patch.multiple(mod, **attrs))
        yield


def run(args):
    require(1<=args.workers<=4, "Worker limit")
    if args.stage in PRE:
        preflight(args.write)
        if args.stage=="strategy":
            import strategy218
            with translated(strategy218):
                strategy218.run(args)
        else:
            with translated():
                base.run(args)
    else:
        committed(*SEALED)
        if args.stage=="phase":
            import phase218
            with translated(phase218):
                phase218.run(args)
        else:
            import observe218
            with translated(observe218):
                observe218.run(args)


if __name__=="__main__":
    run(options(__doc__, (*PRE, *POST)))
