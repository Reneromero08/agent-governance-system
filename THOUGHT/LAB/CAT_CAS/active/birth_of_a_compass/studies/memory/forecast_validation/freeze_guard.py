"""Reconstruct the calibrated fleet from its receipts and freeze fresh decisions.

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

from validation_source import (COMPASS, HOME, borrow, check, digest, journal, rows,
                               seal, source_hashes, verify)
from freeze_teams import FLEET, raw_data
from guard_policy import guard
from phase_code import alphabet, cycle, packet, posterior
from support_repair import calibrate
from validate_law import gram, group, words

LOCK = {
    "GUARD.md": "ba99bf24a3ea1486d62f3582af7d413f610198954059a4382a173478a033125f",
    "teams.json": "edab6c042ba9945b5e7058ede29fe30406fa27ff93144ca14c4381ae3be35312",
}
FRESH = range(256, 512)


def previous(device):
    tickets = iter(device["payments"])

    def ask(s, n):
        row = next(tickets)
        check((row["mask"], row["tape"]["bytes"]) == (s, n*352), "Calibration path")
        return set(row["support"])

    m = calibrate(ask, {})
    check(next(tickets, None) is None and m.action == device["action"] and
          sha256(m.basis.astype("<i8").tobytes()).hexdigest() == device["basis"],
          "Calibration replay failed")
    return m


def evaluate(j, device, packets):
    model = previous(device)
    comp = group(model)
    g = gram(model)
    u = cycle(g)
    table, ids = alphabet()
    alignments = table @ u.T
    lookup = np.array([[v/r[0] for v in r[1:]] for r in comp.a])
    logs = np.log1p(lookup @ alignments.astype(float).T)
    meter = sha256()
    states = []
    for i, e in enumerate(FRESH):
        data, ticket = borrow(raw_data(e, j, model.action), [792413, e, j])
        meter.update(journal(ticket))
        scores = logs[comp.ids[words(data)]]
        entry = dict(equal=guard(scores[:40].sum(axis=0), alignments, ids, g))
        if j == 0:
            source = scores.sum(axis=0)
            packets.append(packet(source))
            entry.update(send=posterior(source, u))
        else:
            obs = scores[:32].sum(axis=0)
            live = packets[i]
            other = packets[(i+1) % len(packets)]
            entry.update(trust=posterior(obs, u, live), stale=posterior(obs, u, other),
                         shared=guard(obs, alignments, ids, g, live),
                         late=guard(obs, alignments, ids, g, other))
        states.append(entry)
    out = dict(panel=device["panel"], states=states, tape=meter.hexdigest())
    if j == 0:
        out.update(packets=packets.copy())
    return out


def run(write=False):
    graph = verify()
    check(source_hashes(HOME, LOCK) == LOCK, "Guard drift")
    graph.record(COMPASS/HOME.name/"teams.json", LOCK["teams.json"])
    graph.verify()
    devices = rows("fleet.jsonl")
    packets, output = [], []
    for j in FLEET:
        output.append(journal(evaluate(j, devices[j], packets)))
        if j % 8 == 7:
            print("Guarded devices", j+1, flush=True)
    seal("guards.jsonl", b"".join(output), write)
    record = dict(hashes=source_hashes(HOME, [*LOCK, "guard_policy.py", "freeze_guard.py",
                                             "guards.jsonl"]), events=len(FRESH))
    seal("guard_lock.json", record, write)
    print("Guard lock", digest("guard_lock.json"), flush=True)
    return record
