"""Acquire the reversible panels and expose one local answer per requested site.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

from learner import ALL, ARMS, check

HOME = Path(__file__).resolve().parent
PREV = HOME.parent/"anonymous_memory"
sys.path.insert(0, str(PREV))
from calibration import FILTERS, View, visible_pool
from tapes import blocks as old_blocks, public
from CAT_CAS._lib.compass_generation import COMPASS, TEMPLATES, generate
from CAT_CAS._lib.compass_panels import mapped_row
from CAT_CAS._lib.compass_replay import encode, journal, ordered_rows, source_hashes

PINS = {
    "PROTOCOL.md": "9976fe7fa2bd6ced27def65c5bdf258a4f5a92dac9fceb13eca5e7a8a990e232",
    "../anonymous_memory/SHA256SUMS": "d563bee0934feaebe37899d0dcda692665d29581b1347495df408d4bbad88579",
    "../anonymous_memory/repair.json": "aabf9e0672972bec2562cf4d5ad42f7c3d2a564a0bba22b612daba75d9d84207",
    "../anonymous_memory/repair_audit.json": "2aaa7bc56f2692ec87979b25430953675e0bd510625f776266937114ab61c418",
}
SEED = 5100000000
STREAMS = range(3000, 3384)
NAMES = ("../anonymous_memory/calibration.jsonl", "../anonymous_memory/tape.json",
         "../anonymous_memory/tapes.py", "../anonymous_memory/calibration.py", "../anonymous_memory/observers.py")


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HOME/name).read_bytes())


def lines(name):
    with (HOME/name).open("rb") as f:
        for line in f:
            yield json.loads(line)


def verify_inputs():
    check(source_hashes(HOME, PINS) == PINS, "Different protocol or experiment")
    for line in (PREV/"SHA256SUMS").read_text().splitlines():
        code, name = line.split("  ")
        check(digest(PREV/name) == code, "Predecessor drift "+name)


def seal(name, data, write=False):
    path = HOME/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    check(path.read_bytes() == data, "Different record "+name)


def word(s, row, arm):
    if row["i"] < 16 or arm == "scrambled":
        return row["truth"][1]
    if arm == "stable":
        return row["truth"][0]
    check(arm == "fair", "Unknown board")
    return Random(5200000000+1000*s+row["i"]).getrandbits(16)


def panel(s, row):
    return View(s, 1, row, public(row))


def training(write=False):
    verify_inputs()
    entries = []
    paid = lines("../anonymous_memory/calibration.jsonl")
    for (s, rows), data in zip(old_blocks(), paid, strict=True):
        boards = [panel(s, r).table for r in rows[16:64]]
        # Never construct a hidden calibration sign from the evaluator here.
        evidence = data["data"][1]["purchases"]
        check(len(evidence) == 60 and all(x.bit_count() == 48 for x in evidence), "Bad training trace")
        entries.append(dict(boards=boards, evidence=evidence))
    seal("training.jsonl", journal(entries), write)


def receipt():
    from fit import frozen
    frozen()
    libs = {name: digest(HOME.parents[2]/"_lib"/("compass_"+name+".py"))
            for name in ("generation", "measurements", "replay", "panels", "beliefs")}
    names = ["fit.json", "fit.py", *("../"+str(p.relative_to(COMPASS)) for p in TEMPLATES)]
    return dict(hashes=source_hashes(HOME, names), libraries=libs, seed=SEED, stride=10000, streams=list(STREAMS))


def acquire(write=False):
    info = receipt()
    batch = generate(STREAMS, SEED, mapped_row)
    check(batch.totals == dict(reads=1207959552, packet_bytes=1207959552, toggles=0, rows=24576,
                               keys=110688, incorrect=0, ambiguous=0), "Unexpected tape counts")
    seal("records.jsonl", journal(batch.rows()), write)
    seal("tape.json", encode(dict(**info, records=digest("records.jsonl"), totals=batch.totals,
                                  receipts=batch.digest)), write)
    print("Acquisition", digest("tape.json"), batch.totals, flush=True)


def blocks():
    info = read("tape.json")
    check(all(info[k] == v for k, v in receipt().items()), "Generators changed")
    raw = (HOME/"records.jsonl").read_bytes()
    check(sha256(raw).hexdigest() == info["records"], "Panel drift")
    rows = ordered_rows(raw, ((s, i) for s in STREAMS for i in range(96)))
    for s in STREAMS:
        yield s, [next(rows) for _ in range(96)]
    check(next(rows, None) is None, "Extra panel")
