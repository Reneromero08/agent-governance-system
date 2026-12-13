"""Keep the prospective Hecke trial separate from the previous replays.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import digitbase as old
from digitbase import P, options, require

CEILING = 194
COARSE = ("original", "residual", "joint", "wide")
BUYERS = ("two", "refit")
ARMS = COARSE+BUYERS


def path(name):
    return "t192_"+name if name.endswith(".json") and "/" not in name else name


def pins(*names):
    return old.pins("JOINT.md", "band192.py", *(path(n) for n in names))


def check(name):
    return old.check(path(name))


def finish(name, src, write, **content):
    old.finish(path(name), src, write, **content)
