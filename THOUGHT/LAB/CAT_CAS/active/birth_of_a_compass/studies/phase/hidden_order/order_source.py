"""Check the study boundary, original calibration law and frozen evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"active_cadence"
sys.path.insert(1, str(PARENT))
import cadence_source
from cadence_source import COMPASS, LAB, borrow, check, encode, journal, source_hashes

PINS = {
    "PROTOCOL.md": "95c71f84ffb49919df4c78bd095367b03520bb0f021b4e7870be17ae07aaee62",
    "../active_cadence/SHA256SUMS": "160d4d0058934dfc4500a00c0675480d071ccf0a5f97858924d7252e7defcb6d",
    "../active_cadence/proofs.json": "0090eb0ebaacc4045aa0808dd44d99fb92616737f5902baa05b15b0b1e5f49aa",
    "../active_cadence/ghost.json": "c38dff7d90cea9f9b9b99d299706908228ad9965ecee4c811cadbb7fa357f535",
    "../active_cadence/rule.json": "73df2777216413e56048cadb228804ebda58e0015dca948259ce3dfbb72f1da9",
}
SETTINGS = ((8, 2, 30), (6, 2, 30), (8, 30, 2), (8, 6, 24))
SIZES = (1024, 4096, 16384, 65536, 131072)
REPEATS = 8
CHARTS = 8
BATCH = 1024
TASKS = ("three", "two", "broken", "shifted", "readings")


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
    graph = cadence_source.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            graph.record(COMPASS/PARENT.name/Path(name).name, key)
    graph.verify()
    for line in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ")
        check(digest(PARENT/name) == key, "Changed baseline "+name)
    return graph
