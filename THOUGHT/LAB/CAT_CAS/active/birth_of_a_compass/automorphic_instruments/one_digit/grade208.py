"""Replay prior weight, interval and resource scoring with the registered 208 grids.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band208 import CEILING, COUNT, WIDTH, check, finish, options, pins
import cost206
import grade206 as base
from grid208 import CONFIG, PROJECT, SOURCES

SRC = ("grade208.py", *SOURCES, *(p for p in base.SOURCES if p != "grids.json"), "base.json")


def read(name):
    return check("base.json" if name == "grids.json" else name)


def run(write):
    rule, primes = CONFIG["base"]
    projected = {p: PROJECT[p] for p in primes if p in PROJECT}
    with patch.multiple(cost206, WIDTH=WIDTH, CEILING=CEILING, COUNT=COUNT), \
            patch.multiple(base, SOURCES=SRC, PROJECT=projected, SOLVES=rule, PRIMES=primes,
                           check=read, finish=finish, pins=pins):
        base.run(write)


if __name__ == "__main__":
    run(options(__doc__).write)
