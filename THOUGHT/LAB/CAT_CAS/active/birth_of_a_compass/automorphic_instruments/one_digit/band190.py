"""Keep the second registration and all new outputs separate from the first band.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score190.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import digitbase as old
from digitbase import P, options, require

ARMS = ("original", "restart", "two", "refit")


def path(name):
    return "t190_"+name if name.endswith(".json") and "/" not in name else name


def pins(*names):
    return old.pins("RESTART.md", "band190.py", *(path(n) for n in names))


def check(name):
    return old.check(path(name))


def finish(name, src, write, **content):
    old.finish(path(name), src, write, **content)
