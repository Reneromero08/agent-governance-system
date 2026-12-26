"""Bind prior clock experiments and isolate the public calibration records.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"missing_link"
sys.path.insert(1, str(PARENT))
import link_source
from link_source import (COMPASS, LAB, SCALE, SETTING, bits, borrow, check, encode, journal,
                         source_hashes)

PINS = {
    "PROTOCOL.md": "9c1d13fe854ac11d221362e04c35d9070dbd9b0938a8687e69e5bc8329e73786",
    "../missing_link/SHA256SUMS": "d1049fc3da388a7906c793780b1369a982cbdd99170f2e6f9b44ab95190450fd",
    "../missing_link/proofs.json": "be68a024e2ee46e0572b447538f2290a37919a6b0457ba787e64c2808a777027",
    "../missing_link/boundary.json": "670f389934d4770b4d99f09d838d7fe316a09f0d8ef665aa7dab24424d6b671e",
    "../hidden_order/private_panel.py": "3a3b13616f2ce1c806367c199ce50f17103f1e3ca305b06421c810b61f0a821e",
}
FEE_SCALE = 10000
PANEL = 8
TIMES = (32, 128, 512, 2048)
BLOCK = 16
POLICIES = ("both", "one", "two", "fixed", "shuffled")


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
    graph = link_source.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            graph.record(COMPASS/PARENT.name/Path(name).name, key)
    graph.verify()
    for line in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ")
        check(digest(PARENT/name) == key, "Changed baseline "+name)
    return graph
