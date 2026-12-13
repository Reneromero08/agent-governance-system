"""Generate new calibration intervals and pay for observations on a restored tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
from functools import cache
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"hidden_phase"
sys.path.insert(1, str(PARENT))
import untagged
from untagged import (BLOCK, COMPASS, EDGES, LAB, LIMIT, N, NO, READINGS, TRAIN, borrow,
                      check, draw, encode, journal, public, source_hashes, universe, votes)

PINS = {
    "PROTOCOL.md": "b2cf9fee89bf1422177e5e7455c6e14708dfb255dcf3c19f162f042526ae4d99",
    "../hidden_phase/SHA256SUMS": "8f24d8cb01e0cf5a81bbe2e72995961b31c536137d652499f718f9e6cdb0812d",
    "../hidden_phase/proofs.json": "1657f6c1ddd2660d357f9ba380269aeea734abec6465c4814e71296059cd2f47",
    "../hidden_phase/observations.jsonl": "671fa034895dd8b842e109979d684222ee4437aa0ecc040d4a9ce29091cf4e02",
    "../hidden_phase/comparison.json": "f7bd75adaa53af34342b102e17d94803609ed68178f8fec3edc58058aabbe6c7",
}
SEED = 792317
STEPS = LIMIT-TRAIN
GAPS = range(8, 64)
SCHEDULES = ("regular", "single", "sparse", "dense", "independent")
RULES = ("fixed", "open", "tracking", "timed")
check(STEPS == TRAIN == 96, "Budget")


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HOME/name).read_bytes())


def seal(name, data, write=False):
    raw = data if isinstance(data, bytes) else encode(data)
    path = HOME/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes() == raw, "Evidence changed "+name)


def verify():
    check(source_hashes(HOME, PINS) == PINS, "Changed input")
    g = untagged.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            g.record(COMPASS/PARENT.name/Path(name).name, key)
    g.verify()
    for entry in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = entry.split("  ")
        check(digest(PARENT/name) == key, "Changed parent "+name)
    return g


@cache
def cases():
    rows = untagged.packets()
    hist = [json.loads(line) for line in (PARENT/"observations.jsonl").read_bytes().splitlines()]
    check(len(rows) == len(hist) == 240, "Panel")
    out = []
    for i, (game, prev) in enumerate(zip(rows, hist)):
        check(prev["i"] == i, "Order")
        old = prev["forward"]
        proposal = old["fit"]
        fit = dict(chart=proposal["chart"], word=tuple(proposal["word"]))
        out.append((game, fit, tuple(old["actual"])))
    return out


def scenario(i):
    row, _, word = cases()[i]
    d = universe()[0][row["truth"]].tolist()
    rng = Random(SEED*1000+i)
    j = rng.choice(GAPS)
    z = [rng.randrange(16) for _ in range(STEPS)]
    skips = dict(regular=[0]*STEPS, single=[int(t == j) for t in range(STEPS)],
                 sparse=[int(v == 0) for v in z], dense=[int(v < 4) for v in z])
    hidden = {name: [word[(TRAIN+t+c) % len(word)] for t, c in enumerate(accumulate(seq))]
              for name, seq in skips.items()}
    hidden["independent"] = [rng.choice(word) for _ in range(STEPS)]
    raw = []
    for t in range(STEPS):
        u, ticket = rng.randrange(12), rng.randrange(67)
        raw.append([u]+[draw(d, u, ticket, hidden[key][t]) for key in SCHEDULES])
    # Only the observations cross the loan. Gap schedules are separate
    # side information supplied solely to the timed reader and scorer.
    measured, receipt = borrow(np.asarray(raw, dtype=np.uint8), SEED*1000+300+i)
    paid = {key: [(a[0], a[j+1]) for a in measured.tolist()] for j, key in enumerate(SCHEDULES)}
    check(all(v in READINGS[u] for seq in paid.values() for u, v in seq), "Partner")
    return paid, receipt, skips, hidden
