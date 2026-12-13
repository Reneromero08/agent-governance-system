"""Bind the two-loop family and enumerate every paid history on a restored tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
from collections import Counter
from functools import cache
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"hidden_order"
sys.path.insert(1, str(PARENT))
import order_source
from order_source import COMPASS, LAB, borrow, check, encode, journal, source_hashes

PINS = {
    "PROTOCOL.md": "1d237685a94c939a50d54bf340ffe68d498fc191e8acfb987be4521cb5c34687",
    "../hidden_order/SHA256SUMS": "bbed90b9edb64236861a287b0e72c88e1b318ea3fb15c0973e206662edf528d4",
    "../hidden_order/proofs.json": "e7e13937f97c36dac38e38d1ef50cfa25a5ee267ec895588fc821b0c2571fd3d",
    "../hidden_order/contrast.json": "cf97ef01e023ce3ad1d6f2f20349c0d51d6eee8ab4c414295365d6614a75c546",
    "../hidden_order/transfer.json": "116a4af5777be81479a1a01ad5a9a60be7acc4ad2ebbadf0083a21445f869716",
    "../hidden_order/predictions.jsonl": "87006566a0d74548a9227694988b79bc43a2782d022b607b6e9e8feee5421f38",
}
N = 11
SETTING = (8, 2, 30)
SCALE = comb(22, 8)*67**11
UNIT = 100000
FEES = (0, 1, 10, 50, 100, 1000)
MAIN = 10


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
    graph = order_source.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            graph.record(COMPASS/PARENT.name/Path(name).name, key)
    graph.verify()
    for line in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ")
        check(digest(PARENT/name) == key, "Changed baseline "+name)
    return graph


def bits(h, n=11):
    return tuple(h >> j & 1 for j in range(n))


@cache
def canonical(h):
    # The canonical position i on A denotes caller position j+sign*i.
    x = bits(h)
    return min((sum(x[(j+sign*i) % 11] << i for i in range(11)), j, sign)
               for j in range(11) for sign in (1, -1))


def histories():
    values, a = borrow(np.asarray([bits(h) for h in range(2048)], dtype=np.uint8), 792344)
    tails, b = borrow(np.asarray([bits(h, 3) for h in range(8)], dtype=np.uint8), 792345)
    keys = [sum(int(v) << i for i, v in enumerate(row)) for row in values]
    check(keys == list(range(2048)), "Lost warm records")
    check(sorted(map(tuple, tails.tolist())) == sorted(bits(h, 3) for h in range(8)), "Paid tails")
    return keys, tails.tolist(), [a, b]


def representatives():
    keys, _, receipts = histories()
    counts = Counter(canonical(h)[0] for h in keys)
    check(len(counts) == 126 and sum(counts.values()) == 2048, "Dihedral classes")
    return counts, receipts


def graphs():
    # Each row of the 121 by 22 incidence matrix is a proposed link.
    here = np.zeros((121, 22), dtype=np.int64)
    for g in range(22):
        direction = 1 if g < 11 else -1
        for i in range(11):
            for a in (i, i-1):
                here[11*i+(g+direction*a) % 11, g] = 1
    check(np.all(here.sum(axis=0) == 22) and np.all(here.sum(axis=1) == 4), "Link weights")
    return here
