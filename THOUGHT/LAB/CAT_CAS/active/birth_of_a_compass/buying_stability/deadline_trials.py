"""Test the frozen horizon tables with fresh hidden populations and no new training law.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
import numpy as np

from possibilities import (ALL, FEE, HOME, NEXT, POPULATIONS, REPS, STOP, borrow, check, decision,
                           digest, encode, journal, library, seal, source_hashes)
from buy import assay, load
from horizon import DESIGNS, capacity, next_memory, train
from trials import LIMIT, N, WEIGHTS, boards

PIN = "d29515d568129d927ee94cef1e6ce4fa73a3a5792146e83fcf86f5d06f1261b3"
SEEDS = {"balanced": (7000000000, 7100000000), "shifted": (7200000000, 7300000000)}
BOOTSTRAP = {"balanced": 7400000000, "shifted": 7500000000}
ARMS = (*DESIGNS, "adaptive", "resolve", "seven")


def fresh(law, seed):
    # Same laws, newly sampled banks. Leave the initial generator intact.
    rng = np.random.default_rng(seed)
    shape = (N, LIMIT)
    raw = np.empty(shape+(15,), dtype=np.uint8)
    raw[:, :, 1] = rng.integers(6, size=(N, 1), dtype=np.uint8)
    raw[:, :, 2] = 0
    raw[:, :, 3:9] = rng.integers(168, size=shape+(6,), dtype=np.uint8)
    raw[:, :, 9:] = rng.integers(8, size=shape+(6,), dtype=np.uint8)
    choices = np.tile(np.asarray(POPULATIONS, dtype=np.uint8), (REPS, 1))
    if law == "shifted":
        who = rng.integers(len(WEIGHTS), size=(N, 1), dtype=np.uint8)
        raw[:, :, 2] = who
        tickets = np.asarray([np.repeat(np.arange(4), w) for w in WEIGHTS], dtype=np.uint8)
        draw = tickets[who, rng.integers(7, size=shape, dtype=np.uint8)]
        raw[:, :, 0] = choices[np.arange(N)[:, None], draw]
    else:
        check(law == "balanced", "Unexpected law")
        x = choices[np.arange(N)[:, None], rng.integers(4, size=shape, dtype=np.uint8)]
        for k, options in enumerate(library()[1]):
            mask = x == k
            raw[:, :, 0][mask] = rng.choice(np.asarray(options, dtype=np.uint8), size=int(mask.sum()))
    return borrow(raw, seed+1)


def timed(board, name, table):
    allowed = capacity(DESIGNS[name][0])
    r = ALL
    tape = bytearray()
    b, t, protected = LIMIT, 0, 0
    while True:
        i = used = 0
        slot = allowed[r]
        while True:
            ask = int(table[b, slot, i])
            if ask == STOP:
                break
            long = ask % 2
            cost = 7 if long else 1
            check(cost <= b and not used & (1 << ask) and (long or not used & (2 << ask)),
                  "Invalid horizon request")
            result = board[t*6+ask]
            tape.extend((ask+8*(not used), result))
            used |= 1 << ask
            protected += long
            b -= cost
            h = result.bit_count()
            i, weight = NEXT[i][ask][min(2, (h+1)//2) if long else h]
            check(i >= 0 and weight, "Impossible horizon outcome")
        if not used:
            return [None, LIMIT-b, protected, t, tape.hex()]
        t += 1
        r = next_memory(r, i, allowed)
        if decision(r) is not None:
            return [decision(r), LIMIT-b, protected, t, tape.hex()]


def measure(write=False, tables=None):
    check(digest("horizon.json") == PIN, "Different horizon plan")
    if tables is None:
        tables = train()
    original = load()
    receipts = {}
    for law, seeds in SEEDS.items():
        receipts[law] = []
        def entries():
            for k, seed in enumerate(seeds):
                raw, receipt = fresh(law, seed)
                board, control = boards(raw, law)
                receipts[law].append(dict(seed=seed, receipt=receipt, forced=control))
                for j, trial in enumerate(board):
                    visible = trial.tobytes()
                    yield [j+N*k, *[timed(visible, a, tables[a]) if a in DESIGNS else
                                    assay(a, visible, original) for a in ARMS]]
        path = "fresh_"+law+".jsonl"
        seal(path, journal(entries()), write)
        print(law, digest(path), flush=True)
    names = ["deadline_trials.py", "horizon.json", "observations.json",
             *["fresh_"+k+".jsonl" for k in SEEDS]]
    record = dict(hashes=source_hashes(HOME, names), arms=ARMS, banks=receipts, cap=LIMIT, fee=FEE)
    seal("fresh.json", encode(record), write)
    print("Fresh draws", digest("fresh.json"), flush=True)
