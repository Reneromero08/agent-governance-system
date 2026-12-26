"""Deploy from a measured baseline on previously unused private charts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
from hashlib import sha256

import numpy as np

from repair_source import (COMPASS, HOME, borrow, check, digest, journal, seal, source_hashes,
                           verify)
from blind_maps import masks
from learner_repair import LIMIT
from freeze_repair import session
from private_repair import book
from support_repair import accepted, calibrate

LOCK = {
    "CALIBRATION.md": "f3285b48528e7638a2d5091a823e0eb0eb5d0077a33be210e38883c8a7829409",
    "scores.json": "08dc6154303fae50a94b7ea21ab8ddc33d8ccb0702f4170f07235a02b323bbdc",
}
CHARTS = range(32, 48)


def healthy_draws(p, s, n):
    rng = np.random.default_rng([792387, p, s])
    possible = book(p).reshape(-1, 11)
    moves = possible[rng.integers(len(possible), size=n)]
    direct = (((s >> np.arange(11)) & 1) << moves).sum(axis=1)
    other = rng.choice(masks(11, 8-s.bit_count()), size=n)
    word = np.where(rng.integers(2, size=n), direct, other)
    v = ((word[:, None] >> np.arange(11)) & 1).astype(np.uint8)
    return (rng.integers(67, size=(n, 11, 32), dtype=np.uint8) <
            2+28*v[:, :, None]).astype(np.uint8)


def measure(p):
    payments = []
    report = dict(panel=p, receipts=payments)

    def ask(s, n):
        data = healthy_draws(p, s, n)
        paid, receipt = borrow(data, [792388, p, s])
        labels, used = accepted(s, paid)
        payments.append(dict(input=s, trials=n, used=used, support=sorted(labels), tape=receipt))
        return labels

    try:
        model = calibrate(ask, report)
    except ValueError as error:
        report.update(refusal=str(error))
    else:
        report.update(maps=model.family, action=model.action,
                      basis=sha256(model.basis.astype("<i8").tobytes()).hexdigest(),
                      paths=[session(model, p, j, np.full(LIMIT, model.action)) for j in range(6)])
    report.update(cost=sum(rec["tape"]["bytes"] for rec in payments))
    return report


def run(write=False):
    g = verify()
    check(source_hashes(HOME, LOCK) == LOCK, "Changed calibration test")
    g.record(COMPASS/HOME.name/"scores.json", LOCK["scores.json"])
    g.verify()
    raw = b"".join(journal(measure(p)) for p in CHARTS)
    seal("new_forecasts.jsonl", raw, write)
    record = dict(hashes=source_hashes(HOME, [*LOCK, "support_repair.py", "freeze_support.py",
                                             "new_forecasts.jsonl"]), n=len(CHARTS))
    seal("support_lock.json", record, write)
    print("Support lock", digest("support_lock.json"), flush=True)
    return record
