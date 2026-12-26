"""Test every balanced middle split under new per-panel charts and broken sharing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from itertools import permutations
import numpy as np

from commands import transforms, transform_losses
from local import run
from source import (HOME, PERMS, POPULATIONS, REPS, borrow, check, digest, encode, journal,
                    misses, projections, seal, source_hashes, verify)

LOCK = {"LOCAL.md": "bc4458c280c0d21f1c78b18fa50b1ebeaffbc93c652c7b73a3d14ecefccf4fb7",
        "replay.json": "13dcd861463eb5008d147671c7cf7f8e5a7864d18cdb3c1af6f13ee2cf22f25a"}
SEED = 6400000000
ARMS = ("local", "early", "carry", "guard", "split")


def catalog():
    first, _ = projections()
    masks = {b: [misses(first, b, i) for i in range(3)] for b in range(256) if b.bit_count() == 4}
    by_pattern = [[] for _ in range(8)]
    for b, loss in masks.items():
        code = sum((m == 0) << i for i, m in enumerate(loss))
        by_pattern[code].append(b)
    check(list(map(len, by_pattern)) == [8, 8, 8, 10, 8, 10, 10, 8], "Different balanced game")
    return masks, by_pattern


def coordinates():
    masks, groups = catalog()
    rng = np.random.default_rng(SEED)
    shape = (REPS*len(POPULATIONS), 72)
    names = rng.integers(6, size=shape[0], dtype=np.uint8)
    indices = rng.integers(4, size=shape, dtype=np.uint8)
    supports = np.tile(np.asarray(POPULATIONS, dtype=np.uint8), (REPS, 1))
    patterns = supports[np.arange(shape[0])[:, None], indices]
    middle = np.zeros(shape, dtype=np.uint8)
    for x, options in enumerate(groups):
        positions = patterns == x
        middle[positions] = rng.choice(np.asarray(options, dtype=np.uint8), size=int(positions.sum()))
    maps = rng.integers(168, size=shape+(3,), dtype=np.uint8)
    starts = rng.integers(8, size=shape+(3,), dtype=np.uint8)
    labels = np.broadcast_to(names[:, None], shape)
    data, receipt = borrow(np.concatenate((middle[:, :, None], maps, starts, labels[:, :, None]), 2), SEED+1)
    check(set(np.unique(middle).tolist()) == set(masks), "Missing potential panels")
    return data, receipt


def fields(data):
    group = transforms()
    masks, _ = catalog()
    index = {m: [[transform_losses(m, chart, base) for base in range(8)] for chart in group]
             for m in set(v for loss in masks.values() for v in loss)}
    for j, world in enumerate(data):
        shared, broken = [], []
        for row in world.tolist():
            named = [index[masks[row[0]][a]] for a in PERMS[row[7]]]
            shared.append([mapping[row[1]][row[4+i]] for i, mapping in enumerate(named)])
            broken.append([mapping[row[1+i]][row[4+i]] for i, mapping in enumerate(named)])
        yield j, shared, broken


def assay(board, arm):
    trace = bytearray()
    seen = {}
    def issue(panel, action, packet):
        check(len(trace) < 216 and action in range(3) and len(set(packet)) == len(packet) == 4,
              "Bad purchase")
        mask = sum(1 << i for i in packet)
        before = seen.get((panel, action), 0)
        check(not before & mask and mask <= 255, "Duplicate or bad address")
        seen[panel, action] = before | mask
        bad = board[panel][action] & mask
        trace.extend((action, mask, bad))
        return tuple(x for x in packet if bad >> x & 1)
    metrics = run(issue, arm)
    check(metrics[1]*3 == len(trace), "Incorrect purchase count")
    return [*metrics, trace.hex()]


def measure(write=False):
    verify()
    check(source_hashes(HOME, LOCK) == LOCK, "Changed transfer")
    data, receipt = coordinates()
    def entries():
        for j, shared, broken in fields(data):
            yield [j, *[assay(shared, arm) for arm in ARMS[:-1]], assay(broken, "local")]
    seal("transfer.jsonl", journal(entries()), write)
    hashes = source_hashes(HOME, [*LOCK, "transfer.jsonl", "local.py", "transfer.py", "search.py", "commands.py"])
    seal("transfer.json", encode(dict(hashes=hashes, arms=ARMS, receipt=receipt, seed=SEED)), write)
    print("Transfer", digest("transfer.json"), flush=True)
