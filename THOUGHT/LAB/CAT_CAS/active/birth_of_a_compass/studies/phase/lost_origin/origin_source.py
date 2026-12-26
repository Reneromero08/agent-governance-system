"""Bind the protocol and verify the tape, clock and parent chain.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"blind_landing"
sys.path.insert(1, str(PARENT))
import landing_source
from landing_source import (COMPASS, LAB, SCALE, SETTING, bits, borrow, check, encode, journal,
                         source_hashes)

PINS = {
    "PROTOCOL.md": "93bd663db79aac7bd0f1b8e2056920394737679bd51b03da5bcfe95287ddbdfe",
    "../blind_landing/SHA256SUMS": "9e14994358826b906645bf1f125dcceea11f66af16bfbb767e2a4fe8e83939b6",
    "../blind_landing/proofs.json": "95a944f823a30f1757f53b37b1cef73fe625c927708fdbcb33229ebcf242878b",
    "../blind_landing/stopping.json": "e8b69bd79d5ac68df525360d8530cb800978e4f721fd13288411cb230f7bd301",
}
FEE_SCALE = 10000
PANEL = 8
BLOCK = 16
HORIZON = 128
BUDGET = 480
LIMIT = 100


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
    graph = landing_source.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            graph.record(COMPASS/PARENT.name/Path(name).name, key)
    graph.verify()
    for line in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ")
        check(digest(PARENT/name) == key, "Changed baseline "+name)
    return graph
