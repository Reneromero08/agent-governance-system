"""Fix learned operations on new charts before translating any held-out site.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
from hashlib import sha256

import numpy as np

from stride_source import (CHUNK, COMPASS, HOME, PANELS, TIMES, borrow, check, digest, journal,
                           seal, source_hashes, verify)
from operations import operations
from private_stride import experiment
from relations import Moments, infer

LOCK = {
    "MIDPOINT.md": "0f9094ee83ba82b668aaaf2183f8f6e3a7d1b0a92b3bd7a2566f589e9f38d76c",
    "population.json": "ff0f6eef9e53b205046bd1d95f150cffc1f0a67a64e077e816d6cfc50c0950d8",
}


def record(p, s):
    count = TIMES[1]
    raw, tape = sha256(), sha256()
    moments = Moments()
    for j in range(count//CHUNK):
        values, receipt = borrow(experiment(p, s, j), [792373, p, s, j])
        raw.update(values.tobytes())
        tape.update(journal(receipt))
        moments.add((values.sum(axis=-1) >= 3).astype(np.uint8))
    prediction = infer(moments)
    return dict(panel=p, slot=s, cost=count*264, path=raw.hexdigest(), tape=tape.hexdigest(),
                prediction=prediction, operation=operations(prediction["states"]))


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Changed follow-up protocol or dependency")
    g = verify()
    g.record(COMPASS/HOME.name/"population.json", LOCK["population.json"])
    g.verify()
    payload = b"".join(journal(record(p, s)) for p in range(PANELS, 2*PANELS)
                       for s in range(5))
    seal("new_tables.jsonl", payload, write)
    files = [*LOCK, "freeze_tables.py", "operations.py", "new_tables.jsonl"]
    result = dict(hashes=source_hashes(HOME, files), calibration=TIMES[1], cases=5*PANELS)
    seal("table_lock.json", result, write)
    print("Table lock", digest("table_lock.json"), flush=True)
    return result
