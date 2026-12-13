"""Separate the finer-grid additions from the original panel and scores.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B neighbors192.py extend --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import digitbase
from band192 import P, options, require

COMMON = ("JOINT.md", "band192.py", "NEIGHBORS.md", "extra192.py")


def path(name):
    if name.endswith(".json") and "/" not in name and not name.startswith("t192_"):
        return "x192_"+name
    return name


def pins(*names):
    return digitbase.pins(*COMMON, *(path(n) for n in names))


def check(name):
    return digitbase.check(path(name))


def finish(name, src, write, **content):
    digitbase.finish(path(name), src, write, **content)
