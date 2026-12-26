"""Produce paid calibration streams and bind the frozen two-observer game.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
import numpy as np

HOME = Path(__file__).resolve().parent
OLD = HOME.parent/"noisy_calibration"
sys.path.insert(1, str(OLD))
import family_maps as fm
from family_maps import (ADJ, ALL, COMPASS, EDGES, LAB, N, basis, borrow, check, encode, packed,
                         source_hashes, unanimous, universe, unpacked)
from handshake import forecast_masks, recenter, votes

PINS = {
    "PROTOCOL.md": "0c7b096f5f1e2a82bfa6e7a7ab96000ed4a9a38aeb8b4107a803f21e2f8664de",
    "../noisy_calibration/SHA256SUMS": "ce088a9c771ccfef1e15834472ab780b8a7d5544ae55e664346ee2af472d573c",
    "../noisy_calibration/proofs.json": "ee7f173355b18db8b821cd3ebabbd18e15b60085da3aeb5f7eee29548cd4e17d",
    "../noisy_calibration/packets.json": "d080e33ad5ed922580da7ec1e0d96e5e27a61e9e4490290ff2e6dd1ede27c0a7",
}
SEED = 792313
ARMS = ("clock", "erased", "shift")
BLOCK = 32
LIMIT = 192
NO = LIMIT+1
STOPS = tuple(range(0, LIMIT+1, BLOCK))
READINGS = tuple(tuple(v for v in range(12) if u != v) for u in range(12))


def read(path):
    return json.loads((HOME/path).read_bytes())


def digest(path):
    return sha256((HOME/path).read_bytes()).hexdigest()


def seal(name, data, write=False):
    raw = data if isinstance(data, bytes) else encode(data)
    path = HOME/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes() == raw, "Different evidence "+name)


def verify():
    check(source_hashes(HOME, PINS) == PINS, "Changed inputs")
    g = fm.verify()
    for k, digest0 in PINS.items():
        if k.endswith(".json"):
            g.record(COMPASS/OLD.name/Path(k).name, digest0)
    g.verify()
    for line in (OLD/"SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        check(digest(OLD/name) == expected, "Different predecessor "+name)
    return g


@cache
def packets():
    rows = read(OLD/"packets.json")["cases"][10:]
    check(len(rows) == 240, "Different population")
    return rows


def draw(d, u, ticket, high):
    # Use actual endpoint intersections only in the simulator.
    for v in READINGS[u]:
        adjacent = bool(set(EDGES[d[u]]) & set(EDGES[d[v]]))
        ticket -= (15 if adjacent else 1) if high else (1 if adjacent else 9)
        if ticket < 0:
            return v
    raise ValueError("No partner")


def panel(i):
    r = Random(SEED*1000+i)
    d = universe()[0][packets()[i]["truth"]].tolist()
    origin = r.randrange(11)
    tape = []
    for t in range(LIMIT):
        u, z, erased, ticket = r.randrange(12), r.randrange(11), r.randrange(11), r.randrange(67)
        v = draw(d, u, ticket, (z-origin) % 11 < 4)
        q = draw(d, u, ticket, (z-origin-(5 if t >= 64 else 0)) % 11 < 4)
        tape.append([u, z, erased, v, q])
    extracted, loan = borrow(np.asarray(tape, dtype=np.uint8), SEED*1000+300+i)
    return extracted.tolist(), loan, (origin-tape[0][1]) % 11


def observe(tape, arm):
    # Only the first token, a relative phase and one partner leave here.
    check(arm in ARMS, "Bad arm")
    j = 2 if arm == "erased" else 1
    k = 4 if arm == "shift" else 3
    return [(a[0], (a[j]-tape[0][j]) % 11, a[k]) for a in tape]


def public(row):
    # Decoded columns only. No trial identity, true corner, phase source,
    # physical next token, margin or transcript from the other arms.
    return {k: row[k] for k in ("offer", "menus", "once", "twice", "mass")}


def ticket_audit():
    # Count all 11 phases and all 67 tickets for every first token.
    # Equivariance extends this identity to any dictionary.
    d = list(range(12))
    for u in d:
        for phase in range(11):
            events = [draw(d, u, j, phase < 4) for j in range(67)]
            for v in READINGS[u]:
                check(events.count(v) == ((15 if ADJ[u, v] else 1) if phase < 4
                      else (1 if ADJ[u, v] else 9)), "Wrong ticket law")
        erased = [draw(d, u, j, k < 4) for j in range(67) for k in range(11)]
        check(all(erased.count(v) == 67 for v in READINGS[u]), "Information leak")
    return 12*11*67
