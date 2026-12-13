"""Verify the lower-order counterexample and inherited tape before calibration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"hidden_stride"
sys.path.insert(1, str(PARENT))
import stride_source
from stride_source import (COMPASS, LAB, SCALE, SETTING, bits, borrow, check, encode, journal,
                         source_hashes)

PINS = {
    "PROTOCOL.md": "ef75ac1c54671cc1c9526fc68ba78122e28683d3b60c5822ce130ade4b570729",
    "../hidden_stride/SHA256SUMS": "88061f6bd46a4faf39ae01665f8eb3b7a6c97bd6a36ac0baa2ed4325d825a7a0",
    "../hidden_stride/proofs.json": "fe0860679940ae21acec8e55093ce965f7f2a5c5e1655df52ae35a1d87dd3ce1",
    "../hidden_stride/population.json": "ff0f6eef9e53b205046bd1d95f150cffc1f0a67a64e077e816d6cfc50c0950d8",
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
    graph = stride_source.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            graph.record(COMPASS/PARENT.name/Path(name).name, key)
    graph.verify()
    for line in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ")
        check(digest(PARENT/name) == key, "Changed baseline "+name)
    return graph
