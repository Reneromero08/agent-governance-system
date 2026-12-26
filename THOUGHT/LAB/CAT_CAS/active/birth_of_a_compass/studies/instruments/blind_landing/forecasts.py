"""Freeze predictions of the one-step graph distribution before scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
import numpy as np

from landing_source import (BLOCK, HOME, PANEL, PINS, POLICIES, TIMES, check, journal, seal,
                            source_hashes, verify)
from apparatus import observations


def run(write=False):
    if write:
        verify()
    data = bytearray()
    paths = PANEL*44*len(POLICIES)
    for row in observations():
        check([r["size"] for r in row["records"]] == list(TIMES), "Missing prefix")
        data.extend(journal(row))
    check(data.count(b"\n") == paths, "Path count")
    seal("forecast.jsonl", bytes(data), write)
    names = [*PINS, "landing_source.py", "motion.py", "detector.py", "apparatus.py",
             "forecasts.py", "forecast.jsonl"]
    out = dict(hashes=source_hashes(HOME, names), panels=PANEL, paths=paths,
               pairs=paths*TIMES[-1], reads=2*paths*TIMES[-1], blocks=paths*TIMES[-1]//BLOCK,
               numpy=np.__version__, checkpoints=list(TIMES))
    seal("frozen.json", out, write)
    return out
