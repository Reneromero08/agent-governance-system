"""Pin the anonymous code, calibrated devices and old releases before the new study.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"forecast_validation"
sys.path.insert(1, str(PARENT))
import validation_source
from validation_source import COMPASS, LAB, borrow, check, encode, journal, source_hashes

PINS = {
    "PROTOCOL.md": "b3992c9d69f8cd43c5385bd02e078e2e56f83da3f9ded6d4ddf93fcc86a6a26d",
    "../forecast_validation/SHA256SUMS": "0e725f5308b6fc63d5d64d6076ce2fd9b06c3b71ca81e30cef3cb965befa747f",
    "../forecast_validation/policy_results.json": "5bea0085ecf6857ab86ab25a83bd4f74c5c860afdfbd21cd2aa698d656884856",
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
    graph = validation_source.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            graph.record(COMPASS/PARENT.name/Path(name).name, key)
    graph.verify()
    for line in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ")
        check(digest(PARENT/name) == key, "Changed baseline "+name)
    return graph
