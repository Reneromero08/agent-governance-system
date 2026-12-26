"""Collect shared-shape and local controls on calibrated fleets with a matched budget.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from hashlib import sha256

import numpy as np

from validation_source import (COMPASS, HOME, borrow, check, digest, journal,
                               seal, source_hashes, verify)
from freeze_validation import calibrated
from phase_code import alphabet, cycle, packet, posterior
from private_repair import ACTIONS, book
from validate_law import gram, group, words

LOCK = {
    "TEAMS.md": "d635c9c9b0a6e27fdea70d8579ab6b68ff5737c6606498a9ad51a01c233621f2",
    "transfer.json": "bbc6eb1cbc65a12e1249d5f6958256ce9e4fbb04355c4ec24d751044b0f4f9d7",
}
SIZES = (8, 16, 32)
EVENTS = range(256)
FLEET = range(32)


def shape(e, j):
    x = np.random.default_rng([792410, e]).permutation([1, -1]*5+[0])
    if j == 0:
        return x
    rng = np.random.default_rng([792411, e, j])
    s = rng.integers(11)
    b = np.roll(x[::-1] if rng.integers(2) else x, s)
    return -b if rng.integers(2) else b


def raw_data(e, j, action):
    n = 65 if j else 288
    rng = np.random.default_rng([792412, e, j])
    beta = shape(e, j)
    phase = rng.integers(11, size=n)
    parity = (rng.integers(4, size=n) >= 2+2*beta[phase]).astype(int)
    maps = book(1500000+j)[phase, parity, rng.integers(8, size=n)]
    mapped = (1 << maps[:, [i for i in range(11) if action >> i & 1]]).sum(axis=1)
    target = np.where(rng.integers(2, size=n), mapped, rng.choice(ACTIONS, size=n))
    high = ((target[:, None] >> np.arange(11)) & 1).astype(np.uint8)
    hits = rng.integers(67, size=(n, 11, 12), dtype=np.uint8)
    return (hits < 2+28*high[:, :, None]).astype(np.uint8)


def reports(e, j, likelihood, u, messages):
    equal = {}
    for k in SIZES:
        if j < k:
            m = 32+256//k
            for n in (m, m+1):
                equal[str(n)] = posterior(likelihood[n-1], u)
    if j == 0:
        messages.append(packet(likelihood[-1]))
        return dict(local=equal, alone=posterior(likelihood[-1], u))
    true, stale = messages[e], messages[(e+1) % len(messages)]
    row = likelihood[31]
    return dict(local=equal, alone=posterior(row, u),
                shared=posterior(row, u, true), mixture=posterior(row, u, true, True),
                stale=posterior(row, u, stale), stale_mix=posterior(row, u, stale, True))


def team(j, messages):
    p = 1500000+j
    item = dict(panel=p)
    model = calibrated(p, item)
    if model is None or (j and not messages):
        return item
    u = cycle(gram(model))
    compressed = group(model)
    ratios = np.array([[v/r[0] for v in r[1:]] for r in compressed.a])
    log = np.log1p(ratios @ (alphabet()[0] @ u.T).astype(float).T)
    meter = sha256()
    records = []
    for e in EVENTS:
        data, receipt = borrow(raw_data(e, j, model.action), [792413, e, j])
        meter.update(journal(receipt))
        table = np.cumsum(log[compressed.ids[words(data)]], axis=0)
        records.append(reports(e, j, table, u, messages))
    item.update(action=model.action, tape=meter.hexdigest(), forecasts=records,
                basis=sha256(model.basis.astype("<i8").tobytes()).hexdigest(),
                maps=sha256(journal(model.family)).hexdigest(), frame=u.tolist())
    if j == 0:
        item.update(codes=messages.copy())
    return item


def run(write=False):
    g = verify()
    check(source_hashes(HOME, LOCK) == LOCK, "Team inputs")
    g.record(COMPASS/HOME.name/"transfer.json", LOCK["transfer.json"])
    g.verify()
    messages, payload = [], []
    for j in FLEET:
        payload.append(journal(team(j, messages)))
        if (j+1) % 8 == 0:
            print("Paid fleet", j+1, flush=True)
    seal("fleet.jsonl", b"".join(payload), write)
    out = dict(hashes=source_hashes(HOME, [*LOCK, "freeze_teams.py", "fleet.jsonl"]),
               events=len(EVENTS), sizes=SIZES)
    seal("fleet_lock.json", out, write)
    print("Fleet lock", digest("fleet_lock.json"), flush=True)
    return out
