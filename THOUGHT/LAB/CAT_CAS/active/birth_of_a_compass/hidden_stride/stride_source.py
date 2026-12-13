"""Pin the clock study and its catalytic tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"lost_origin"
sys.path.insert(1, str(PARENT))
import origin_source
from origin_source import (COMPASS, LAB, SCALE, SETTING, bits, borrow, check, encode, journal,
                         source_hashes)

PINS = {
    "PROTOCOL.md": "85125bfce2c136f9b896a153e6e7c84ea8fcc0b9c5edf1cd1b4f674c117a4f80",
    "../lost_origin/SHA256SUMS": "8ff0d37258f2b70f713104d63bb18347c7176135888132a9dc2f63f7575f5046",
    "../lost_origin/proofs.json": "802e34db9c9fd9b2639ad9f0ca4b66a4dd5276a9114d59929b6ac96ab1b573ac",
    "../lost_origin/partial_scores.json": "4c354100af1c73196f97d634f3193c6b0a8937599b564d134f22811f65d398ce",
}
PANELS = 8
CHUNK = 4096
TIMES = (8192, 32768, 131072)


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
    graph = origin_source.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            graph.record(COMPASS/PARENT.name/Path(name).name, key)
    graph.verify()
    for line in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ")
        check(digest(PARENT/name) == key, "Changed baseline "+name)
    return graph
