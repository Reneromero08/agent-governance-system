"""Bind the original channel and compute decision weights for every possible warm history.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
from functools import cache
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent/"missing_ticks"
sys.path.insert(1, str(PARENT))
import elapsed
from elapsed import (COMPASS, LAB, borrow, check, draw, encode, journal, source_hashes, universe)
from untagged import ADJ

PINS = {
    "PROTOCOL.md": "0cec7e5970c9dfdc9b1ca1469cf80e3f77f014e5567a8ab39447230055fdc17a",
    "../missing_ticks/SHA256SUMS": "55b2b6e2ed1509749d3ae4dcbd59ee802801830c52cbf431c22e71c2e7ba1b81",
    "../missing_ticks/proofs.json": "29463aa406a355400ce532ce21a833d58a68ed9029f977f76d6bbba26d0fe234",
    "../missing_ticks/laws.json": "d945d7f1d1771f3c83c08a89b514ee3c24ce154ee9cae3f065bbb5c1a87b364a",
}
SIZE = 22
HALF = 11
START = 20
ONE = 22  # Constant feature in the moment arrays.
POP = comb(22, 8)
SCALE = POP*67**HALF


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
    check(path.read_bytes() == raw, "Changed record "+name)


def verify():
    check(source_hashes(HOME, PINS) == PINS, "Changed predecessor")
    g = elapsed.verify()
    for name, key in PINS.items():
        if name.endswith(".json"):
            g.record(COMPASS/PARENT.name/Path(name).name, key)
    g.verify()
    for line in (PARENT/"SHA256SUMS").read_text().splitlines():
        key, name = line.split("  ")
        check(digest(PARENT/name) == key, "Changed parent "+name)
    return g


def bits(mask, n=HALF):
    return tuple((mask >> j) & 1 for j in range(n))


def index(values):
    return sum(int(x) << j for j, x in enumerate(values))


def profile(even):
    e = bits(even)
    return tuple(a+b for a, b in zip(e, e[1:]+e[:1]))


def tapes():
    # Exhaust the observable alphabet. Different schedules change path
    # probabilities, never which binary histories have positive mass.
    a, one = borrow(np.asarray([bits(h) for h in range(2048)], dtype=np.uint8), 792323000)
    b, two = borrow(np.asarray([bits(h, 2) for h in range(4)], dtype=np.uint8), 792323001)
    check(list(map(index, a)) == list(range(2048)) and list(map(index, b)) == list(range(4)),
          "Missing path")
    return a.tolist(), b.tolist(), [one, two]


def star():
    maps = universe()[0]
    check(len(maps) == 151200 and all(ADJ[maps[:, 0], maps[:, k]].all() for k in (1, 2)),
          "Star assumption")
    for name in maps[::997]:
        for b in range(2):
            q = sum(draw(name.tolist(), 0, t, b) in (1, 2) for t in range(67))
            check(q == (30 if b else 2), "Binary law")
    return len(maps)


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def prior(even):
    # For each product of zero, one or two bits compute the number of
    # completions and the sum of 11*C-32 over those completions.
    e = bits(even)
    w = profile(even)
    s = sum(e)
    active = [2*i for i, b in enumerate(e) if b]+[ONE]
    n = np.zeros((23, 23), dtype=np.int64)
    g = n.copy()
    for i in range(12):
        rows = active if i == 11 else [2*i+1]
        for j in range(i, 12):
            cols = active if j == 11 else [2*j+1]
            given = {i, j}-{11}
            a, b = 11-len(given), 8-s-len(given)
            count = choose(a, b)
            fixed = sum(w[k] for k in given)
            value = 11*(fixed*count+(2*s-fixed)*choose(a-1, b-1))-32*count
            for x in rows:
                for y in cols:
                    n[x, y] = n[y, x] = count
                    g[x, y] = g[y, x] = value
    check(int(g[ONE, ONE]) == -2*(s-4)**2*int(n[ONE, ONE]), "Passive bound")
    return n, g


def mix(values):
    # Apply the two-by-two ticket matrix to one binary coordinate at
    # a time. NumPy object arrays hold arbitrary-precision Python ints.
    z = values.astype(object)
    shape = z.shape
    for k in range(HALF):
        a = z.reshape((-1, 2, 1 << k)+shape[1:])
        low, high = a[:, 0], a[:, 1]
        miss = low*65+high*37
        a[:, 1] = low*2+high*30
        a[:, 0] = miss
    return z


@cache
def tables():
    count, value = zip(*(prior(e) for e in range(2048)))
    n = mix(np.asarray(count)[:, :, ONE])
    g = mix(np.asarray(value))
    check(sum(n[:, ONE]) == SCALE and min(n[:, ONE]) > 0, "Path masses")
    check(all(sum(n[h, :ONE]) == 8*n[h, ONE] for h in range(2048)), "Density")
    check(all(len(set(n[h, 1:ONE:2])) == 1 for h in range(2048)), "Unseen asymmetry")
    check(max(g[:, ONE, ONE]) <= 0, "Profitable passive path")
    n.flags.writeable = False
    g.flags.writeable = False
    return n, g
