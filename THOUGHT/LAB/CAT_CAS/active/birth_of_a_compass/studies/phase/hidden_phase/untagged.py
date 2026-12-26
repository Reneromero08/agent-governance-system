"""Replay a hidden periodic source and matched controls without giving out phase tags.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"phase_confidence"
sys.path.insert(1, str(PARENT))
import sensor
from sensor import (ADJ, ALL, BLOCK, COMPASS, EDGES, LAB, LIMIT, N, NO, READINGS, borrow,
                    check, draw, encode, packed, public, source_hashes, universe, votes)

PINS = {
    "PROTOCOL.md": "649d1b4efb98ed7e0ada5a43c4f38125b05dc6f2f7fe7383402fd88bc37b99ac",
    "../phase_confidence/SHA256SUMS": "3e4b93198b0ab3d2a2a52a16a5f34a3623a7d2d5d75c20a5317b057321f04b46",
    "../phase_confidence/proofs.json": "93799e515a667f6370180e5e3894010d760b1c98b8b4a822e3189e79f59dc9af",
    "../phase_confidence/fresh.json": "b6ae944d9ec122b18dfc1af43e47263cf7bd6d226483532cb53e01a0cd2c1e7d",
}
TRAIN = 96
SEED = 792315
CAP = 40
ARMS = ("forward", "reverse", "shuffled", "independent")
PERIODS = (11, 22, 33)
check(LIMIT == 2*TRAIN and TRAIN % BLOCK == 0, "Changed budgets")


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
    g = sensor.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            g.record(COMPASS/PARENT.name/Path(name).name, key)
    g.verify()
    for entry in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = entry.split("  ")
        check(digest(PARENT/name) == key, "Changed parent "+name)
    return g


def packets():
    return read(PARENT/"fresh.json")["cases"]


def primitive(word):
    return all(word != word[j:]+word[:j] for j in range(1, len(word)))


def assignment():
    periods = list(PERIODS)*80
    Random(SEED).shuffle(periods)
    return periods


def scenario(i, truth):
    r = Random(SEED*1000+i)
    p = assignment()[i]
    while True:
        high = set(r.sample(range(p), 4*p//11))
        word = tuple(int(z in high) for z in range(p))
        if primitive(word):
            break
    start = r.randrange(p)
    cycle = word[start:]+word[:start]
    d = universe()[0][truth].tolist()
    mode, raw = [], []
    for t in range(LIMIT):
        u, ticket, z = r.randrange(12), r.randrange(67), r.randrange(11)
        b = cycle[t % p]
        mode.append(b)
        raw.append((u, draw(d, u, ticket, b), draw(d, u, ticket, z < 4)))
    # Only paid data passes through the loan. Neither the initial
    # position nor the oscillator state appears in the observer tapes.
    measured, receipt = borrow(np.asarray(raw, dtype=np.uint8), SEED*1000+300+i)
    forward = [(u, v) for u, v, _ in measured.tolist()]
    shuffled = list(forward)
    r.shuffle(shuffled)
    streams = dict(forward=forward, reverse=forward[::-1], shuffled=shuffled,
                   independent=[(u, q) for u, _, q in measured.tolist()])
    check(Counter(shuffled) == Counter(forward), "Unmatched shuffle")
    check(all(len(s) == LIMIT and all(v in READINGS[u] for u, v in s)
              for s in streams.values()), "Invalid paid trail")
    return streams, dict(forward=mode, reverse=mode[::-1]), receipt


def journal(record):
    return (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode("ascii")
