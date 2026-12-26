"""Commit anonymous forecasts without receiving the private answer key.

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

from stride_source import (CHUNK, HOME, PANELS, PINS, TIMES, borrow, check, digest, journal,
                           seal, source_hashes, verify)
from private_stride import experiment
from relations import Moments, infer


def predict(p, s):
    sensor_hash, tape_hash = sha256(), sha256()
    acc = Moments()
    checkpoints = []
    for j in range(TIMES[-1]//CHUNK):
        raw = experiment(p, s, j)
        paid, rec = borrow(raw, [792373, p, s, j])
        sensor_hash.update(paid.tobytes())
        tape_hash.update(journal(rec))
        acc.add((paid.sum(axis=-1) >= 3).astype(np.uint8))
        n = (j+1)*CHUNK
        if n in TIMES:
            result = infer(acc)
            check(result["n"] == n, "Wrong sample size")
            checkpoints.append(dict(result, cost=n*264, path=sensor_hash.hexdigest(),
                                    tape=tape_hash.hexdigest()))
    return dict(panel=p, slot=s, checkpoints=checkpoints)


def paths():
    for p in range(PANELS):
        for s in range(5):
            yield predict(p, s)
        print("Locked anonymous forecasts through panel", p+1, flush=True)


def run(write=False):
    g = verify()
    raw = b"".join(journal(record) for record in paths())
    seal("forecasts.jsonl", raw, write)
    files = [*PINS, "stride_source.py", "private_stride.py", "relations.py",
             "freeze_stride.py", "forecasts.jsonl"]
    record = dict(hashes=source_hashes(HOME, files), parent_pins=len(g.pins),
                  panels=PANELS, sites=11, prefixes=TIMES)
    seal("frozen.json", record, write)
    print("Forecast lock", digest("frozen.json"), flush=True)
    return record


if __name__ == "__main__":
    import sys
    check(sys.argv[1:] in (["lock"], ["check"]), "Expected lock or check")
    run(sys.argv[1] == "lock")
