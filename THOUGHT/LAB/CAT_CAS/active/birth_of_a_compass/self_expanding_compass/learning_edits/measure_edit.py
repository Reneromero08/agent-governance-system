"""Resolve frozen instruments in a new process using only signed acquisition totals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
import sys
import numpy as np

from anchor import ROOT, check, checked, decode, digest, hashes, ident, pack, save
from enroll import FOUND, open_record, restart, wrap
from install import stream


def tables(probe):
    check(len(probe) == 3 and all(type(v) is int and 0 <= v < (1 << 256) for v in probe),
          "Malformed table")
    return np.array([[1-2*(v >> i & 1) for i in range(256)] for v in probe], dtype=np.int32)


def masks(seed, pin, n):
    # Follow-ups are fixed only once every discovered program is committed.
    rng = np.random.default_rng(int(ident([seed, pin]), 16))
    a, b = rng.choice(n, 2, replace=False)
    return [int((a+1)*rng.choice([-1, 1])), int((b+1)*rng.choice([-1, 1])), 0]


def decks(world, targets):
    for key in targets:
        amplitude = (np.sign(key)*world.law[abs(key)-1] if key else np.zeros(256, dtype=np.int32))
        # Random orientation is encoded in multiplicities. All cases
        # expose exactly 2048 rows. Neither row order nor counts escape.
        cols = np.stack((4+amplitude, 4-amplitude), axis=1).reshape(-1)
        yield np.repeat(np.arange(512), cols)


def acquire(table, deck, seed):
    check(len(deck) == 2048, "Deck size leak")
    # Fresh arbitrary borrowed bit for every physical row and purchase.
    loan = np.random.default_rng(seed).integers(0, 2, 2048, dtype=np.uint8)
    stamp = digest(loan.tobytes())
    meter = np.zeros_like(loan)
    for step in (0, 1):
        meter ^= loan
        loan ^= (table[deck >> 1] < 0).astype(np.uint8)
        loan ^= (deck & 1).astype(np.uint8)
        meter ^= loan
        loan ^= (deck & 1).astype(np.uint8)
        loan ^= (table[deck >> 1] < 0).astype(np.uint8)
        if step == 0:
            measured = len(deck)-2*int(meter.sum())
    check(not meter.any() and digest(loan.tobytes()) == stamp, "Tape or clean meter changed")
    return measured, stamp


def compile_probe(law, probe):
    values = 2*(law @ tables(probe).T)
    lookup = {(0, 0, 0): 0}
    for i, vector in enumerate(values.tolist(), 1):
        for sign in (1, -1):
            address = tuple(sign*x for x in vector)
            check(address not in lookup, "Collision in released program")
            lookup[address] = sign*i
    return lookup


def deploy(world, records, pin):
    targets = masks(world.seed, pin, len(world.law))
    trials = list(decks(world, targets))
    results = {}
    for name, entry in records.items():
        if entry["probe"] is None:
            results[name] = None
            continue
        instrument = tables(entry["probe"])
        lookup = compile_probe(world.law, entry["probe"])
        stamps, replies = [], []
        for t, deck in enumerate(trials):
            sample = []
            for k in range(3):
                raw, proof = acquire(instrument[k], deck, 16*world.seed+3*t+k)
                stamps.append(proof)
                sample.append(raw)
            replies.append([sample, lookup.get(tuple(sample))])
        results[name] = dict(replies=replies, receipts=ident(stamps))
    return results


def run(write, pin):
    sealed = checked("blind.json", pin)
    rounds = []
    for rd, row in enumerate(sealed["runs"], 1):
        raw = (ROOT/f"probes{rd}.holo").read_bytes()
        found = open_record(raw, row["pin"], FOUND)
        check(wrap(FOUND, found) == raw and row["parent"] == found["parent"],
              "Altered discovery packet")
        state, _, template, _ = restart((ROOT/f"edit{rd}.holo").read_bytes(), row["parent"])
        check(ident(state["journal"]) == found["evidence"], "Unmatched evidence")
        results = []
        for i, world in enumerate(stream(rd, 20000, 128, template)):
            check(world.fingerprint() == found["worlds"][i], "Incorrect installation")
            records = {k: v[i] for k, v in found["attempts"].items()}
            results.append(deploy(world, records, pin))
        rounds.append(dict(pin=row["pin"], answers=results))
        print("Resumed", rd, ident(results), flush=True)
    print("Restored", save("restored.json", dict(hashes=hashes("blind.json"), rounds=rounds), write))


if __name__ == "__main__":
    check(len(sys.argv)==3 and sys.argv[1] in ("record", "check"), "Use mode and pin")
    run(sys.argv[1] == "record", sys.argv[2])
