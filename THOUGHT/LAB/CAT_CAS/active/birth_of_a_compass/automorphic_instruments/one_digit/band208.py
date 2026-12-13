"""Keep transfer artifacts and budgets distinct from earlier bands.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import digitbase as base
from digitbase import P, options, require

LOW, CEILING = 208, 210
WIDTH = CEILING+30
COUNT = 4*(CEILING-8)+1
ARMS = ("fixed",)
TARGETS = ("37", "41", "43", "47", "r", "53")


RULES = ((208, 120, 42, 352, 192), (224, 136, 46, 384, 256))


def path(name):
    if name.endswith(".json") and "/" not in name and not name.startswith("t208_"):
        return "t208_"+name
    return name


def pins(*names):
    return base.pins("band208.py", "TRANSFER208.md", "band206.py", "TRANSFER206.md", "band194.py", "band196.py", "band198.py", "band200.py",
                     "band202.py", "band204.py",
                     *(path(n) for n in names))


def check(name):
    return base.check(path(name))


def finish(name, src, write, **content):
    base.finish(path(name), src, write, **content)
