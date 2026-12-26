"""Acquire restored tape measurements only after training and fix their replay inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B measure_distance.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from hashlib import sha256
import json

from paths import HOME, encode, journal, require, seal, source_hashes
from catalog import catalog
from fit_distance import MODEL, pins
from acquire import COMPASS, TEMPLATES, generate, mapped_row, ordered_rows, provenance

IDS = range(1900, 1964)
SEED = 3600000000
RAW, TAPE = HOME / "records.jsonl", HOME / "tape.json"


def inputs():
    catalog()
    require(pins() == json.loads(MODEL.read_bytes())["hashes"], "Training inputs")
    hashes = source_hashes(HOME, ["PROTOCOL.md", "fit.json", "catalog.py", "measure_distance.py",
                          *("../"+str(p.relative_to(COMPASS)) for p in TEMPLATES)])
    return dict(hashes=hashes, libraries=provenance()["libraries"], frozen="cce593e3")


def records():
    receipt = json.loads(TAPE.read_bytes())
    require(all(receipt[k] == v for k, v in inputs().items()), "Different source")
    raw = RAW.read_bytes()
    require(sha256(raw).hexdigest() == receipt["records"], "Changed tape")
    return ordered_rows(raw, ((s, i) for s in IDS for i in range(96)))


def acquire(write=False):
    source = inputs()
    batch = generate(IDS, SEED, mapped_row)
    raw = journal(batch.rows())
    require(batch.totals == dict(incorrect=0, ambiguous=0, reads=201326592, packet_bytes=201326592,
                                 toggles=0, rows=24576, keys=18528), "Sensor audit failed")
    info = dict(**source, first_seed=SEED, stride=10000, streams=list(IDS), totals=batch.totals,
                receipts=batch.digest, records=sha256(raw).hexdigest(), restarts_per_trajectory=96*49*256)
    seal(RAW, raw, write)
    seal(TAPE, encode(info), write)
    print("Restored bank", info["records"], info["totals"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    acquire(parser.parse_args().write)
