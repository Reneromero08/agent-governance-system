"""Route prior computations to separate artifacts and freeze the new range.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import digitbase as base
from digitbase import P, options, require

LOW, CEILING = 196, 198
WIDTH = CEILING+30
COUNT = 4*(CEILING-8)+1
ARMS = ("moving","shared")
TARGETS = (41,43,47)


def path(name):
    return "t196_"+name if name.endswith(".json") and "/" not in name and not name.startswith("t196_") else name


def pins(*names):
    return base.pins("band196.py","TRANSFER196.md","band194.py",*(path(n) for n in names))


def check(name):
    return base.check(path(name))


def finish(name, src, write, **content):
    base.finish(path(name),src,write,**content)
