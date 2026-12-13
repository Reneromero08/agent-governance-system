"""Rank coordinates after testing the spectral anchor using the coarse readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B choose190.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import numpy as np

from digitbase import H
from band190 import P, check, finish, options, pins, require
from choose188 import INPUT, blind_map, pick
from reopen import initialize, restart
from window import fit_local

SOURCE = ("choose190.py", "reopen.py", *INPUT)


def choose(packet):
    x = np.array([q/10**6 for q in packet])
    initial = initialize(x, 192)
    chosen, receipt = restart(x, initial, 192)
    spans = []
    for step in H*np.eye(len(P)):
        a, b = [fit_local(t, receipt["anchor"], 224, 8) for t in (x+step, x-step)]
        spans.append(a["raw"][2]-b["raw"][2])
    return dict(original=initial, restart=chosen, action=receipt, spans=spans,
                request=dict(two=2, refit=int(P[pick(spans)])))


def run(args):
    src = pins(*SOURCE)
    public = check("public.json")
    require(tuple(public["primes"]) == P, "Prime order")
    decisions = blind_map(choose, public["packets"], args)
    finish("choices.json", src, args.write, rows=decisions)


if __name__ == "__main__":
    run(options(__doc__))
