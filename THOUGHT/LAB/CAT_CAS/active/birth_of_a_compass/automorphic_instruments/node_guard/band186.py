"""Prefix the transfer records, preserving the original band and both registrations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import guardbase as base
from guardbase import P, options, require


def path(name):
    return "t186_"+name if name.endswith(".json") and "/" not in name else name


def pins(*names):
    return base.pins("band186.py", "TRANSFER.md", *(path(f) for f in names))


def check(name):
    return base.check(path(name))


def finish(name, frozen, write, **content):
    base.finish(path(name), frozen, write, **content)
