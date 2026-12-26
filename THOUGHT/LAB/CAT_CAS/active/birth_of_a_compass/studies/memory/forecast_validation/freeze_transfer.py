"""Send anonymized phase classes and freeze forecasts on independent receivers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from collections import Counter
from hashlib import sha256

import numpy as np

from validation_source import (COMPASS, HOME, borrow, check, digest, journal,
                               seal, source_hashes, verify)
from freeze_validation import calibrated
from learner_repair import Instrument
from phase_code import BUDGETS, TOTAL, alphabet, evidence, packet, predictions
from private_repair import ACTIONS, book
from world_repair import lower, private

LOCK = {
    "TRANSFER.md": "69635a9422f4461ca8a4f8f6a653f750b37059e874095487bfe5647b2f04613f",
    "gains.json": "5a42c8cd2c055d6b86a1bcbc642cca364dc3a7cfa71854d57a6c874bc315848e",
}
SETS = {"supplied": range(128), "paid": range(128, 136)}


def biases(i):
    rng = np.random.default_rng([792400, i])
    a = rng.permutation([1, -1]*5+[0])
    shift = rng.integers(11)
    b = np.roll(a[::-1] if rng.integers(2) else a, shift)
    return a, (-b if rng.integers(2) else b)


def draw(panel, action, bias, n):
    rng = np.random.default_rng([792401, panel])
    r = rng.integers(11, size=n)
    z = (rng.integers(4, size=n) >= 2+2*bias[r]).astype(int)
    f = book(panel)[r, z, rng.integers(8, size=n)]
    word = (((action >> np.arange(11)) & 1) << f).sum(axis=1)
    actual = np.where(rng.integers(2, size=n), word, rng.choice(ACTIONS, size=n))
    high = ((actual[:, None] >> np.arange(11)) & 1).astype(np.uint8)
    return (rng.integers(67, size=(n, 11, 12), dtype=np.uint8) < 2+28*high[:, :, None]).astype(np.uint8)


def device(i, side, info):
    panel = 1400000+2*i+side
    info.update(panel=panel)
    if i in SETS["supplied"]:
        data, receipt = lower(*private(panel), seed=panel+1)
        info.update(prior_tape=receipt)
        m = Instrument(data)
    else:
        m = calibrated(panel, info)
        if m is None:
            return None
    checkpoints = TOTAL if side else BUDGETS
    data, ticket = borrow(draw(panel, m.action, biases(i)[side], max(checkpoints)), [792402, panel])
    info.update(action=m.action, tape=ticket,
                basis=sha256(m.basis.astype("<i8").tobytes()).hexdigest(),
                maps=sha256(journal(m.family)).hexdigest())
    u, logs = evidence(m, data, checkpoints)
    info.update(frame=u.tolist(),
                paths=[sha256(data[:n].tobytes()).hexdigest() for n in checkpoints])
    return u, logs


def cohort(indices):
    # Source takes no destination observations. Its message is a single
    # seven-bit index at either training budget. No private chart is sent.
    messages, sources = {}, {}
    for i in indices:
        sources[i] = {}
        r = device(i, 0, sources[i])
        messages[i] = [packet(r[1][n]) for n in BUDGETS] if r is not None else None
    for i in indices:
        target = {}
        r = device(i, 1, target)
        other = i+1 if i+1 in indices else indices.start
        row = dict(pair=i, source=sources[i], target=target, codes=messages[i],
                   stale=messages[other])
        if r is not None and messages[i] and messages[other]:
            row["forecasts"] = predictions(*r, messages[i], messages[other])
        if (i+1) % 16 == 0:
            print("Recipient", i+1, flush=True)
        yield row


def run(write=False):
    graph = verify()
    check(source_hashes(HOME, LOCK) == LOCK, "Change to transfer inputs")
    graph.record(COMPASS/HOME.name/"gains.json", LOCK["gains.json"])
    graph.verify()
    payload = b"".join(journal(row) for panels in SETS.values() for row in cohort(panels))
    seal("packets.jsonl", payload, write)
    dictionary, ids = alphabet()
    files = [*LOCK, "phase_code.py", "freeze_transfer.py", "packets.jsonl"]
    out = dict(hashes=source_hashes(HOME, files), words=len(dictionary),
               sizes={str(k): v for k, v in Counter(Counter(ids.tolist()).values()).items()},
               table=sha256(journal(dictionary.tolist())).hexdigest())
    seal("packet_lock.json", out, write)
    print("Packet lock", digest("packet_lock.json"), flush=True)
    return out
