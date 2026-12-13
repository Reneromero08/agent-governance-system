"""Share protocol paths and fixed parameters across the stages.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import digitbase as base
from digitbase import P, options, require

CEILING = 196
LOW = CEILING-2
WIDTH = CEILING+30
ARMS = ("moving", "fixed", "legacy")
TARGETS = (41, 43, 47)


def path(name):
    return "t194_"+name if name.endswith(".json") and "/" not in name else name


def pins(*names):
    return base.pins("band194.py", "TRANSFER194.md", *(path(k) for k in names))


def check(name):
    return base.check(path(name))


def finish(name, src, write, **content):
    base.finish(path(name), src, write, **content)
