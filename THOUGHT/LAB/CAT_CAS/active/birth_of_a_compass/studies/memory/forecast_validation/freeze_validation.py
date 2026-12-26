"""Collect private sensor paths and seal every decision before pricing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from hashlib import sha256
from types import SimpleNamespace

import numpy as np

from validation_source import HOME, PINS, borrow, check, digest, journal, seal, source_hashes, verify
from freeze_support import healthy_draws
from learner_repair import BLOCK, LIMIT, Instrument, Observer
from private_repair import ACTIONS, book, secret, trial_data
from support_repair import accepted, calibrate
from validate_law import Validation, gram, group
from world_repair import lower, private

EXACT = range(1300000, 1300128)
PAID = range(1300128, 1300144)
PANELS = range(EXACT.start, PAID.stop)


def calibrated(p, log):
    if p in EXACT:
        prior, receipt = lower(*private(p), seed=p+1)
        log.update(prior_tape=receipt)
        return Instrument(prior)
    payments = []
    log.update(payments=payments)

    def ask(s, n):
        data, receipt = borrow(healthy_draws(p, s, n), [792388, p, s])
        labels, used = accepted(s, data)
        payments.append(dict(mask=s, kept=used, tape=receipt, support=sorted(labels)))
        return labels

    try:
        return calibrate(ask, log)
    except ValueError as e:
        log.update(refusal=str(e))
        return None


def future(p, j, action, shift):
    # Independent observations with paired innovations across counterfactual
    # shifts. Nothing from this generator except the sensor bits goes to the test.
    rng = np.random.default_rng([792390, p, j])
    beta = np.roll(secret(p, j)[1], shift)
    r = rng.integers(11, size=LIMIT)
    parity = (rng.integers(4, size=LIMIT) >= 2+beta[r]).astype(int)
    moves = book(p)[r, parity, rng.integers(8, size=LIMIT)]
    word = (((action >> np.arange(11)) & 1) << moves).sum(axis=1)
    actual = np.where(rng.integers(2, size=LIMIT), word, rng.choice(ACTIONS, size=LIMIT))
    sites = ((actual[:, None] >> np.arange(11)) & 1).astype(np.uint8)
    noise = rng.integers(67, size=(LIMIT, 11, 12), dtype=np.uint8)
    return (noise < 2+28*sites[:, :, None]).astype(np.uint8)


def session(p, j, m, pooled, comp, g):
    actions = np.full(LIMIT, m.action)
    raw = trial_data(p, j, actions)
    reader, control = Observer(pooled), Observer(m)
    receipts, prefix = sha256(), sha256()
    for start in range(0, LIMIT, BLOCK):
        sl = slice(start, start+BLOCK)
        sensed, ticket = borrow(raw[sl], [792386, p, j, start])
        receipts.update(journal(ticket))
        prefix.update(sensed.tobytes())
        for trial in (reader, control):
            trial.collect(actions[sl], sensed)
        check(reader.forecast() == control.forecast() and reader.w == control.w
              and np.array_equal(reader.total, control.total), "Different pooled decisions")
        if reader.stop:
            break
    outcome = dict(reader.forecast(), prefix=prefix.hexdigest(), tape=receipts.hexdigest(),
                   branches=[])
    if reader.stop:
        rule = Validation(comp, g, reader.w)
        for k in range(11 if secret(p, j)[0] == "balanced" else 1):
            data, ticket = borrow(future(p, j, m.action, k), [792391, p, j])
            state = rule.evaluate(data, reader.total, reader.n)
            outcome["branches"].append(dict(state, receipt=ticket))
    return outcome


def capture(p):
    log = dict(panel=p)
    m = calibrated(p, log)
    if m is None:
        return log
    comp, g = group(m), gram(m)
    # Expansion here only compares full-sensor versus grouped updates for
    # every prefix. Validation indexes the 507 rows directly.
    pooled = SimpleNamespace(dim=m.dim, sign=m.sign, a=comp.a[comp.ids], inc=comp.inc[comp.ids])
    log.update(probe=m.action, groups=len(comp.a),
               basis=sha256(m.basis.astype("<i8").tobytes()).hexdigest(),
               maps=sha256(journal(m.family)).hexdigest(),
               matrix=sha256(g.astype("<i8").tobytes()).hexdigest(),
               slots=[session(p, j, m, pooled, comp, g) for j in range(6)])
    return log


def run(write=False):
    graph = verify()
    packet = []
    for p in PANELS:
        packet.append(journal(capture(p)))
        if (p+1) % 16 == 0:
            print("Measured", p+1-PANELS.start, "of", len(PANELS), flush=True)
    seal("predictions.jsonl", b"".join(packet), write)
    files = [*PINS, "validation_source.py", "validate_law.py", "freeze_validation.py",
             "predictions.jsonl"]
    record = dict(hashes=source_hashes(HOME, files), panels=len(PANELS), pins=len(graph.pins))
    seal("locked.json", record, write)
    print("Predictions", digest("locked.json"), flush=True)
    return record
