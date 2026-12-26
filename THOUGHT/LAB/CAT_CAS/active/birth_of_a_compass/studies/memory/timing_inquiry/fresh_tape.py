"""Regenerate the held-out tape and independent comparison coins after training.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fresh_tape.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from hashlib import sha256
import json

import numpy as np

from timing import HOME, journal, seal, source_hashes
from redacted import frozen
from train_timing import FILE, pins
from acquire import (COMPASS, TEMPLATES, digest, encode, generate, mapped_row,
                     ordered_rows, provenance, require)

IDS = range(1700, 1764)
SEED = 3300000000
RAW, TAPE = HOME / "records.jsonl", HOME / "tape.json"


def randomize(s, i, rate):
    n, d = rate
    return int(np.random.default_rng(3400000000+1000*s+i).integers(d)) < n


def inputs():
    frozen()
    require(json.loads(FILE.read_bytes())["hashes"] == pins(), "Training provenance")
    hashes = source_hashes(HOME, ["PROTOCOL.md", "training.json", "redacted.py", "fresh_tape.py",
                                 *("../"+str(path.relative_to(COMPASS)) for path in TEMPLATES)])
    return dict(hashes=hashes, libraries=provenance()["libraries"])


def records():
    receipt = json.loads(TAPE.read_bytes())
    for k, v in inputs().items():
        require(receipt[k] == v, "Changed measurements")
    raw = RAW.read_bytes()
    require(sha256(raw).hexdigest() == receipt["records"], "Changed raw tape")
    return ordered_rows(raw, ((s, i) for s in IDS for i in range(96)))


def acquire(write=False):
    provenance_info = inputs()
    batch = generate(IDS, SEED, mapped_row)
    raw = journal(batch.rows())
    require(batch.totals == dict(incorrect=0, ambiguous=0, reads=201326592,
            packet_bytes=201326592, toggles=0, rows=24576, keys=18528), "Unexpected sensor totals")
    log = dict(**provenance_info, first_seed=SEED, stride=10000, streams=list(IDS),
               totals=batch.totals, receipts=batch.digest, records=sha256(raw).hexdigest(),
               restarts_per_trajectory=96*49*256)
    seal(RAW, raw, write)
    seal(TAPE, encode(log), write)
    print("Held-out panel bank", batch.totals, log["records"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    acquire(parser.parse_args().write)
