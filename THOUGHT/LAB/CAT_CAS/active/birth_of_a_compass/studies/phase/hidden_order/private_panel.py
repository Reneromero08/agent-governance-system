"""Simulate fresh conditional tickets and blind counts on the same clock.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from hashlib import sha256

import numpy as np

from order_source import (BATCH, CHARTS, HOME, PINS, REPEATS, SETTINGS, SIZES, borrow,
                          check, journal, seal, source_hashes)
from anonymous_fit import Moments


def stream(setting, chart, half):
    return np.random.default_rng([792331, setting, chart, half])


def names(setting, chart):
    # Private physical position -> public opaque handle.
    return stream(setting, chart, 0).permutation(22)


def successors():
    z = np.arange(22)
    other = np.concatenate([np.roll(part, -1) for part in (z[:5], z[5:12], z[12:])])
    return (z+3) % 22, (z+2) % 22, other


def subset(rng, k, amount):
    x = np.empty((22, amount), dtype=np.uint8)
    left = np.full(amount, k, dtype=np.uint8)
    for i in range(22):
        x[i] = rng.integers(22-i, size=amount, dtype=np.uint8) < left
        left -= x[i]
    check(not left.any(), "Illegal subset")
    return x


def observations(rng, setting, permutation, size):
    k, low, high = SETTINGS[setting]
    x = subset(rng, k, size)
    packed = np.empty((size, 25), dtype=np.uint8)
    p = np.where(x, high, low).astype(np.uint8)
    draw = rng.integers(67, size=(REPEATS, 22, size), dtype=np.uint8)
    packed[:, permutation] = (draw < p).sum(axis=0, dtype=np.uint8).T
    den = 67*(22+14*k)
    for j, following in enumerate(successors()):
        c = (x*x[following]).sum(axis=0, dtype=np.uint16)
        rate = 22+28*k+196*c
        tickets = rng.integers(den, size=(REPEATS, size), dtype=np.uint16)
        packed[:, 22+j] = (tickets < rate).sum(axis=0, dtype=np.uint8)
    return packed


def panel(setting, chart, half):
    rng, permutation = stream(setting, chart, half), names(setting, chart)
    tape = sha256()
    paths = sha256()
    acc = Moments()
    levels = []
    for i in range(SIZES[-1]//BATCH):
        report = observations(rng, setting, permutation, BATCH)
        paid, receipt = borrow(report, [792332, setting, chart, half, i])
        tape.update(journal(receipt))
        paths.update(paid.tobytes())
        acc.add(paid)
        if (i+1)*BATCH in SIZES:
            levels.append(acc.pack())
    return dict(setting=setting, chart=chart, half=half, tape=tape.hexdigest(),
                paid=paths.hexdigest(), levels=levels)


def run(write=False):
    raw = bytearray()
    for setting in range(len(SETTINGS)):
        for chart in range(CHARTS):
            for half in (1, 2):
                raw.extend(journal(panel(setting, chart, half)))
        print("Paid panels", setting+1, "of", len(SETTINGS), flush=True)
    seal("moments.jsonl", bytes(raw), write)
    n = len(SETTINGS)*CHARTS*2*SIZES[-1]
    out = dict(hashes=source_hashes(HOME, [*PINS, "order_source.py", "private_panel.py",
                                         "anonymous_fit.py", "moments.jsonl"]),
               numpy=np.__version__, settings=SETTINGS, charts=CHARTS, sizes=SIZES, rows=n,
               restored_bytes=25*n, sensor_draws=22*n*REPEATS, ticket_draws=3*n*REPEATS)
    seal("panels.json", out, write)
    return out
