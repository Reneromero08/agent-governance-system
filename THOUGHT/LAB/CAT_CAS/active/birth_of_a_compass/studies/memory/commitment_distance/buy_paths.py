"""Record only each path's own paid answer after freezing all decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B buy_paths.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse

from paths import journal, seal
from catalog import routes
from measure_distance import records
from sensors import observations
from paid_paths import PAID, blind, run


def acquire(write=False):
    paid = []
    key, actions, _ = run(observations(records(), len(routes()), log=paid), False)
    seal(PAID, journal((x, q, pairs) for x, q, _, pairs in paid), write)
    print("Online forecast commitment", key, flush=True)
    return blind(write, (key, actions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    acquire(parser.parse_args().write)
