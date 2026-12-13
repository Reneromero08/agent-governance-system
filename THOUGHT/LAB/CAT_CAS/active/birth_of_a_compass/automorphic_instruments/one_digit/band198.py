"""Fix the two packet sizes and the five comparisons for 198 to 200.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score198.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import digitbase as base
from digitbase import P, options, require

LOW, CEILING = 198, 200
WIDTH = CEILING+30
COUNT = 4*(CEILING-8)+1
SHORT = ("plain", "project", "inner")
LONG = ("twelve", "drop")
ARMS = LONG + SHORT


def path(name):
    if name.endswith(".json") and "/" not in name and not name.startswith("t198_"):
        return "t198_"+name
    return name


def pins(*names):
    return base.pins("band198.py", "TRANSFER198.md", "band194.py", "band196.py",
                     *(path(n) for n in names))


def check(name):
    return base.check(path(name))


def finish(name, src, write, **content):
    base.finish(path(name), src, write, **content)
