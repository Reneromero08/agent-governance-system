"""Pay once per observer per panel and require identical replay from the redacted journal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B buy.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse

from timing import journal, seal
from fresh_tape import records, randomize
from sensors import observations
from redacted import PAID, blind, frozen, run


def buy(write=False):
    names, _, rate = frozen()
    paid = []
    panels = observations(records(), len(names), lambda s, i: randomize(s, i, rate), paid)
    digest, actions, _ = run(panels, False)
    seal(PAID, journal(paid), write)
    print("Online commitment", digest, flush=True)
    return blind(write, check=(digest, actions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    buy(parser.parse_args().write)
