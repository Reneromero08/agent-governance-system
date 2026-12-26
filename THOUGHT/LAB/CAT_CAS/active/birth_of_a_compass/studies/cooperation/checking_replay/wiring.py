"""Restore the inherited geometry and draw new hidden affine maps.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HOME = Path(__file__).resolve().parent
PREV = HOME.parent/"joint_sampling"
sys.path.insert(1, str(PREV))
from source import (COMPASS, LAB, Measurements, PERMS, POPULATIONS, REPS, borrow, check,
                    encode, journal, source_hashes)
from commands import transforms, transform_losses
from transfer import catalog

PINS = {
    "PROTOCOL.md": "9477d0f0f617cb44fcd899321ce3e837409ab1464f3217a416a30441b22b51b5",
    "../joint_sampling/SHA256SUMS": "e4fc3b68738c5d0f195890509b3b4adea037d9d352604b243bcb35d7b3270c79",
    "../joint_sampling/proofs.json": "b5c565c91e1653578a7dd9554bf021f7387473a69f683101498bda7d744e20f5",
    "../joint_sampling/local_results.json": "2873c1cba34c4578dc599cd83261c5324c228da88e5203f15eb9b990dc09b95f",
}
SEED = 6600000000
N = len(POPULATIONS)*REPS
REGIMES = ("separate", "shared", "switch", "moving")


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HOME/name).read_bytes())


def lines(name):
    with (HOME/name).open("rb") as f:
        for line in f:
            yield json.loads(line)


def seal(name, raw, write=False):
    target = HOME/name
    if write and not target.exists():
        with target.open("xb") as f:
            f.write(raw)
    check(target.read_bytes() == raw, "Record differs "+name)


def verify():
    check(source_hashes(HOME, PINS) == PINS, "Different study or input")
    graph = Measurements()
    graph.record(COMPASS/PREV.name/"proofs.json", PINS["../joint_sampling/proofs.json"])
    graph.verify()
    for record in (PREV/"SHA256SUMS").read_text().splitlines():
        code, name = record.split("  ")
        check(digest(PREV/name) == code, "Different predecessor "+name)


@cache
def library():
    return catalog()


def coordinates():
    masks, groups = library()
    rng = np.random.default_rng(SEED)
    shape = (N, 72)
    names = rng.integers(6, size=(N, 1), dtype=np.uint8)
    supports = np.tile(np.asarray(POPULATIONS, np.uint8), (REPS, 1))
    choices = rng.integers(4, size=shape, dtype=np.uint8)
    profiles = supports[np.arange(N)[:, None], choices]
    middle = np.zeros(shape, dtype=np.uint8)
    for x, options in enumerate(groups):
        selected = profiles == x
        middle[selected] = rng.choice(np.asarray(options, dtype=np.uint8), size=int(selected.sum()))
    charts = rng.integers(168, size=shape+(6,), dtype=np.uint8)
    origins = rng.integers(8, size=shape+(6,), dtype=np.uint8)
    values = np.dstack((middle, np.broadcast_to(names, shape), charts, origins))
    check(set(np.unique(middle).tolist()) == set(masks), "Missing panels")
    return borrow(values, SEED+1)


def boards(data):
    masks, _ = library()
    group = transforms()
    pulled = {m: [[transform_losses(m, g, s) for s in range(8)] for g in group]
              for m in set(v for row in masks.values() for v in row)}
    for j, trial in enumerate(data):
        shared, separate, again = [], [], []
        for row in trial.tolist():
            index = [pulled[masks[row[0]][a]] for a in PERMS[row[1]]]
            shared.append([k[row[2]][row[8+i]] for i, k in enumerate(index)])
            separate.append([k[row[2+i]][row[8+i]] for i, k in enumerate(index)])
            again.append([k[row[5+i]][row[11+i]] for i, k in enumerate(index)])
        switch = shared[:3]+separate[3:]
        yield j, dict(separate=(separate, separate), shared=(shared, shared),
                      switch=(switch, switch), moving=(separate, again))
