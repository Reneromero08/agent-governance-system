"""Construct the reachable families from the previous panel law and bind all inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from functools import cache
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
OLD = HOME.parent/"checking_replay"
sys.path.insert(1, str(OLD))
from wiring import (COMPASS, LAB, Measurements, PERMS, POPULATIONS, REPS, borrow, check,
                    encode, journal, library, source_hashes)
from policy_dp import TYPES

PINS = {
    "PROTOCOL.md": "55ef2a7b48495859849f7aedb6aaae290365e97c654c3cf2a5c5a5e0eeb74be8",
    "../checking_replay/SHA256SUMS": "3674300acf148ed2ff604db7e698baf429cf5f81428f59f8a7799378dbc61c26",
    "../checking_replay/proofs.json": "9717f8ea6fba10ebe6d5d2f48432a32b3002a96ec8cb9b4946234837a2c24c33",
}
ALL = (1 << len(POPULATIONS))-1
YES = sum(1 << i for i, w in enumerate(POPULATIONS) if {1, 2, 4} <= set(w))
NO = ALL ^ YES
HAS = tuple(sum(1 << i for i, w in enumerate(POPULATIONS) if x in w) for x in range(8))
# U, short clean, short failure, protected perfect, ordinary weak, exceptional.
LIK = ((4, 4, 4), (4, 3, 2), (0, 1, 2), (4, 0, 0), (0, 4, 0), (0, 0, 4))
UNIT = 5*4**3
STOP = 6
FEE = 7


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HOME/name).read_bytes())


def lines(name):
    with (HOME/name).open("rb") as f:
        for line in f:
            yield json.loads(line)


def seal(name, raw, write=False):
    path = HOME/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes() == raw, "Different record "+name)


def verify():
    check(source_hashes(HOME, PINS) == PINS, "Different input")
    graph = Measurements()
    graph.record(COMPASS/OLD.name/"proofs.json", PINS["../checking_replay/proofs.json"])
    graph.verify()
    for record in (OLD/"SHA256SUMS").read_text().splitlines():
        code, name = record.split("  ")
        check(digest(OLD/name) == code, "Different predecessor "+name)


def decision(r):
    if not r:
        raise ValueError("Empty family")
    if r & YES and r & NO:
        return None
    return int(bool(r & YES))


def set_bits(k):
    while k:
        bit = k & -k
        yield bit.bit_length()-1
        k ^= bit


def union(profiles):
    out = 0
    for x in set_bits(profiles):
        out |= HAS[x]
    return out


def likelihood(key, plain=False):
    row = [0]*8
    for x, types, weight in TYPES:
        if plain and 2 in types:
            continue
        row[x] += (5 if plain else weight)*prod(LIK[s][t] for s, t in zip(key, types))
    return tuple(row)


def depth(key):
    return sum((0, 1, 1, 2, 2, 2)[x] for x in key)


KEYS = sorted([k for k in product(range(6), repeat=3) if any(likelihood(k))], key=depth)
INDEX = {k: i for i, k in enumerate(KEYS)}
MASS = [likelihood(k) for k in KEYS]
PLAIN = [likelihood(k, True) for k in KEYS]
FACES = [sum(1 << x for x, v in enumerate(row) if v) for row in MASS]
FAMILY = [union(f) for f in FACES]


def moves(i):
    # Ask 2*a for one command, 2*a+1 for seven. A protected
    # result fixes the action type. Its earlier short result, if
    # present, contributes a scalar multiplier to the whole child.
    key = KEYS[i]
    for a, prev in enumerate(key):
        for long in range(2):
            if prev >= 3 or (prev and not long):
                continue
            children = []
            for tag in ((3, 4, 5) if long else (1, 2)):
                j = INDEX.get(key[:a]+(tag,)+key[a+1:])
                times = LIK[prev][tag-3] if long else 4
                if j is None or not times:
                    children.append((-1, 0))
                    continue
                check(j > i, "Order violation")
                children.append((j, times))
            for law in (MASS, PLAIN):
                check(all(4*law[i][x] == sum(law[j][x]*v for j, v in children)
                          for x in range(8)), "Mass violation")
            yield 2*a+long, tuple(children)


NEXT = [dict(moves(i)) for i in range(len(KEYS))]
CHOICES = [tuple((ask, tuple((j, v/4) for j, v in edges if v))
                 for ask, edges in row.items()) for row in NEXT]


@cache
def families():
    visited = {ALL}
    todo = [ALL]
    masks = sorted(set(FAMILY))
    while todo:
        r = todo.pop()
        for m in masks:
            s = r & m
            if s not in visited and s & YES and s & NO:
                visited.add(s)
                todo.append(s)
    return sorted(visited, key=lambda r: (r.bit_count(), r))


def ready():
    check(len(KEYS) == 152 and len(set(FACES)) == 27 and len(families()) == 8571, "Changed space")
    check(set(FACES) == set(map(int, read(OLD/"certificates.json")["labels"])), "Different faces")
