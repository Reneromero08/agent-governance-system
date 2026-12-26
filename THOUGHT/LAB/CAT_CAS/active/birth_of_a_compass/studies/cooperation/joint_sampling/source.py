"""Recompute signed decision trees on the archived columns and measure noisy packets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import sys

import numpy as np

HOME = Path(__file__).resolve().parent
LAB = HOME.parents[3]
OLD = "../asking_for_help/"
sys.path.insert(0, str(LAB))
from CAT_CAS._lib.compass_beliefs import translations, visible
from CAT_CAS._lib.compass_measurements import COMPASS, Measurements
from CAT_CAS._lib.compass_replay import encode, journal, source_hashes

PIN = {
    "PROTOCOL.md": "7fadcf0333d930d1ccb797f299e3456241a8dd282e0ecc7708f0770cb17b89ac",
    OLD+"SHA256SUMS": "e5fdc8e284fcd23efccfdb254fe15fc66ec4a27ae3f3e42286b3b71f19cae4bd",
    OLD+"proofs.json": "702e1062390bd057b72d93235732ddca79e110b3e2da61d603b52351c43e9c30",
    OLD+"generated.json": "09b86e908a90df888122a336a43149a61a04eeebbf422ba74dedd52cc29abc20",
    OLD+"worlds.json": "73e10fc6d0a4607797f9033199651a97c39600407e4abfcaf3a7d721ce9dcdfd",
}
SEED = 6000000000
REPS = 64
POPULATIONS = list(combinations(range(8), 4))
PERMS = list(permutations(range(3)))
TWINS = ((0, 3, 5, 6), (1, 2, 4, 7))


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HOME/name).read_bytes())


def lines(name):
    with (HOME/name).open("rb") as f:
        for raw in f:
            yield json.loads(raw)


def seal(name, raw, write=False):
    dst = HOME/name
    if write and not dst.exists():
        with dst.open("xb") as f:
            f.write(raw)
    check(dst.read_bytes() == raw, "Record differs "+name)


def verify():
    check(source_hashes(HOME, PIN) == PIN, "Input changed")
    graph = Measurements()
    graph.record(COMPASS/"asking_for_help"/"proofs.json", PIN[OLD+"proofs.json"])
    graph.verify()
    for record in (HOME/OLD/"SHA256SUMS").read_text().splitlines():
        code, name = record.split("  ")
        check(digest(OLD+name) == code, "Changed parent "+name)


def projections():
    where = read(OLD+"worlds.json")["projections"]
    initial = where["first_and_last"]
    wanted = {tuple(x[:2]) for x in where["middle"].values()}
    first = (initial["stream"], initial["sensor"])
    wanted.add(first)
    bank = {}
    for r in lines("../steering_inquiry/records.jsonl"):
        key = r["s"], r["i"]
        if key not in wanted:
            continue
        obs = visible([256-x if r["public"] >> i & 1 else x for i, x in enumerate(r["zero"][:48])])
        words = translations(obs)
        bank[key] = [sum(((words[h] >> j) & 1) << i for i, h in enumerate(initial["rows"])) for j in range(16)]
        if len(bank) == len(wanted):
            break
    for k, (s, i, j) in where["middle"].items():
        check(bank[s, i][j] == int(k), "Different middle mask")
    return tuple(bank[first][j] for j in initial["sites"]), set(map(int, where["middle"]))


def misses(first, mid, action):
    """Bit j is a missed repair under three fair replies, least significant reply first."""
    mask = 0
    for path in range(8):
        def keep(col, pos):
            return col if path >> pos & 1 else 255-col
        live = keep(first[action], 0) & keep(mid, 1)
        last = min(first, key=lambda col: abs(live.bit_count()-2*(live & col).bit_count()))
        if not (live & keep(last, 2)):
            mask |= 1 << path
    return mask


def library():
    first, mids = projections()
    archive = read(OLD+"generated.json")["recorded"]
    worlds = {}
    for family, scores in zip(archive["columns"], archive["tables"], strict=True):
        for mid, row in zip(family, scores, strict=True):
            lost = [misses(first, mid, i) for i in range(3)]
            check(mid in mids and [8-x.bit_count() for x in lost] == row, "Wrong answer path")
            pattern = sum((v == 8) << i for i, v in enumerate(row))
            worlds[pattern] = (mid, lost)
    check(sorted(worlds) == list(range(8)), "Need all eight patterns")
    return [worlds[i] for i in range(8)]


def borrow(values, seed):
    """Read the simulated event tape by a reversible XOR and restore the loan."""
    loan = np.random.default_rng(seed).integers(256, size=values.shape, dtype=np.uint8)
    meter = np.zeros_like(loan)
    before = sha256(loan.tobytes()).hexdigest()
    loan ^= values
    meter ^= loan
    loan ^= values
    meter ^= loan
    out = meter.copy()
    meter ^= loan
    loan ^= values
    meter ^= loan
    loan ^= values
    after = sha256(loan.tobytes()).hexdigest()
    check(before == after and not meter.any() and np.array_equal(out, values), "Restoration failed")
    return out, dict(before=before, after=after, bytes=out.nbytes, measured=sha256(out.tobytes()).hexdigest())


def acquire(write=False):
    verify()
    entries = library()
    lost = np.asarray([row for mid, row in entries], dtype=np.uint8)
    count = REPS*len(POPULATIONS)
    rng = np.random.default_rng(SEED)
    charts = rng.integers(6, size=count, dtype=np.uint8)
    raw = rng.integers(8, size=(count, 72, 13), dtype=np.uint8)
    data, receipt = borrow(raw, SEED+1)
    worlds = np.tile(np.asarray(POPULATIONS, np.uint8), (REPS, 1))
    ids = worlds[np.arange(count)[:, None], data[:, :, 0] % 4]
    order = np.asarray(PERMS, np.uint8)[charts]
    masks = lost[ids[:, :, None], order[:, None, :]]
    coins = data[:, :, 1:].reshape(count, 72, 3, 4)
    results = ((masks[:, :, :, None] >> coins) & 1).any(axis=3)
    packet = results[:, :, 0]*1+results[:, :, 1]*2+results[:, :, 2]*4
    records = ([i, int(charts[i]), "".join(map(str, packet[i].tolist()))] for i in range(count))
    seal("records.jsonl", journal(records), write)
    hashes = source_hashes(HOME, [*PIN, "source.py", "../steering_inquiry/records.jsonl"])
    info = dict(hashes=hashes, seed=SEED, repetitions=REPS, worlds=entries, receipt=receipt,
                records=digest("records.jsonl"), runs=count)
    seal("tape.json", encode(info), write)
    print("Potential outcomes", digest("tape.json"), count, receipt["bytes"], flush=True)
