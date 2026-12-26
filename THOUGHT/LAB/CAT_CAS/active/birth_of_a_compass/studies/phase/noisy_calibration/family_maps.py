"""Carry all calibration hypotheses through paired observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_calibration.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 certify an action through noisy alignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-action readings on independently relabeled cubes
"""
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import sys

import numpy as np

HOME = Path(__file__).resolve().parent
OLD = HOME.parent/"phase_transfer"
sys.path.insert(1, str(OLD))
import basis
from basis import (ARITY, BOXES, COMPASS, EDGES, LAB, borrow, check, encode, source_hashes)
from incidence import MATCH, PAIRS

PINS = {
    "PROTOCOL.md": "cbfbc7babe5ac4fffded61e6bc267837593bb6a98282f3c8b579bd22cae81367",
    "../phase_transfer/SHA256SUMS": "e05f2233bb73ed94350c0ac015af19a6b257e08ba5700414a0d52b681beabce9",
    "../phase_transfer/proofs.json": "bb2d87a6d896aad9938e29c4a632139b6494e947d83b45d9adac4d30a99698df",
    "../phase_transfer/generation.json": "46443ab96615a7cdb79e592735d52b8ae9b10e8fa6d687e0ea61c25d9b50e4f7",
}
STARS = tuple(tuple(e for e, pair in enumerate(EDGES) if c in pair) for c in range(8))
CORNERS = tuple(c for c in range(8) if not set(STARS[c]).intersection(MATCH))
ADJ = np.array([[len(set(e).intersection(f)) == 1 for f in EDGES] for e in EDGES])
N = 151200
ALL = (1 << N)-1
SEED = 792312
ROUNDS = 48
ARMS = ("first", "geometry", "action")


def read(name):
    return json.loads((HOME/name).read_bytes())


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


def seal(name, record, write=False):
    raw = encode(record)
    path = HOME/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes() == raw, "Different record "+name)


def verify():
    check(source_hashes(HOME, PINS) == PINS, "Different protocol or inputs")
    graph = basis.verify()
    for key, val in PINS.items():
        if key.endswith(".json"):
            graph.record(COMPASS/OLD.name/Path(key).name, val)
    graph.verify()
    for line in (OLD/"SHA256SUMS").read_text().splitlines():
        want, name = line.split("  ")
        check(digest(OLD/name) == want, "Different predecessor "+name)
    return graph


def packed(indicator):
    return int.from_bytes(np.packbits(indicator, bitorder="little").tobytes(), "little")


def unpacked(mask):
    data = np.frombuffer(mask.to_bytes(N//8, "little"), dtype=np.uint8)
    return np.unpackbits(data, bitorder="little").astype(bool)


@cache
def universe():
    check(CORNERS == tuple(range(5)) and MATCH == (10, 11), "Different anchor convention")
    rows, corners = [], []
    for c in CORNERS:
        free = sorted(set(range(10))-set(STARS[c]))
        for task in permutations(STARS[c]):
            rows.extend(task+rest+MATCH for rest in permutations(free))
            corners.extend([c]*5040)
    table = np.array(rows, dtype=np.uint8)
    check(table.shape == (N, 12) and rows[0] == tuple(range(12)), "Dictionary layout")
    check((np.sort(table) == np.arange(12)).all(), "Non-bijection")
    table.flags.writeable = False
    return table, np.asarray(corners, dtype=np.uint8)


@cache
def agreements():
    table, _ = universe()
    out = [[0]*12 for _ in range(12)]
    for i, j in PAIRS:
        out[i][j] = out[j][i] = packed(ADJ[table[:, i], table[:, j]])
    return tuple(tuple(row) for row in out)


def step(zero, one, match):
    # 'one' includes zero. A previously clean hypothesis has a free fault.
    return zero & match, (one & match) | zero


def unanimous(family, yes):
    if family:
        same = family & yes
        if same == family:
            return True
        if same == 0:
            return False
    return None


def score(family, votes, symbol):
    # Compare both clean one-step lookaheads at the same cost. Every
    # dictionary admits exactly four replies at any first symbol.
    cross = volume = 0
    for mask in agreements()[symbol]:
        child = family & mask
        size = child.bit_count()
        volume += size*size
        if votes:
            buy = (child & votes).bit_count()
            cross += buy*(size-buy)
    return cross, volume


def pick(arm, family, votes, options):
    if arm == "first" or options[0] == options[1] or family.bit_count() == 1:
        return 0
    target = votes if arm == "action" and unanimous(family, votes) is None else 0
    return int(score(family, target, options[1]) < score(family, target, options[0]))


def recount(trace):
    # Independent check. No packed masks or recursive filtering.
    table, _ = universe()
    misses = np.zeros(N, dtype=np.uint8)
    for i, j in trace:
        misses += ~ADJ[table[:, i], table[:, j]]
    return packed(misses == 0), packed(misses <= 1)


def channels():
    table, _ = universe()
    graph = np.column_stack([ADJ[table[:, i], table[:, j]] for i, j in PAIRS])
    check((graph.sum(1) == 24).all(), "Degree")
    raw = np.packbits(graph, axis=1)
    check(len(set(map(bytes, raw))) == N, "Residual automorphism")
    check(all(packed(graph[:, k]) == agreements()[i][j]
              for k, (i, j) in enumerate(PAIRS)), "Wrong indexing")
    counts = ARITY.T @ ARITY
    check(np.array_equal(counts, np.where(ADJ, 80, 60)+40*np.eye(12)), "Passive counts")
    # Count same-card probes directly over (world,card,old mask,new mask).
    fresh = np.zeros((12, 12), dtype=np.int64)
    for w in BOXES:
        for x in w:
            for e, f in permutations(STARS[x], 2):
                fresh[e, f] += 1
    check(np.array_equal(fresh, 35*ADJ), "Remask counts")
    return dict(dictionaries=N, corners=CORNERS, ordered_passive=int(counts.sum()),
                passive_per_pair=[100, 80, 60], ordered_remask=int(fresh.sum()),
                remask_per_pair=[0, 35, 0], dictionary_hash=sha256(table.tobytes()).hexdigest(),
                graphs_hash=sha256(raw.tobytes()).hexdigest())
