"""Verify the Compass calibration records and the validation plan.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"repair_geometry"
sys.path.insert(1, str(PARENT))
import repair_source
from repair_source import COMPASS, LAB, borrow, check, encode, journal, source_hashes

PINS = {
    "PROTOCOL.md": "ee5c058d011ae129be8982a4d817f1f8fac472ff46027608aee0500ff9eb3cf1",
    "../repair_geometry/SHA256SUMS": "f4fe28fcf31df3795f61770399da480ab3e657c860293e6c1e94922c833f2cfe",
    "../repair_geometry/proofs.json": "c794b12b76eb3e039d17a523d14913b71d5c39e9931a9b17a2b5fd741eefa05f",
}


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HOME/name).read_bytes())


def rows(name):
    return [json.loads(row) for row in (HOME/name).read_bytes().splitlines()]


def seal(name, data, write=False):
    raw = data if isinstance(data, bytes) else encode(data)
    path = HOME/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes() == raw, "Changed record "+name)


def verify():
    check(source_hashes(HOME, PINS) == PINS, "Protocol or predecessor")
    graph = repair_source.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            graph.record(COMPASS/PARENT.name/Path(name).name, key)
    graph.verify()
    for line in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ")
        check(digest(PARENT/name) == key, "Changed baseline "+name)
    return graph
