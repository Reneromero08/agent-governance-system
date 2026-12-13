"""Pay for the diagnostics and lock forecasts before evaluating any fault.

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
from learner_repair import BLOCK, LIMIT, TIMES, Instrument, Observer
from private_repair import ACTIONS, PANELS, trial_data
from world_repair import lower, private

LOCK = {
    "geometry.json": "4870921fbc7082c7f082c2d459d3a48044077ac537b74511256a246b7da99573",
    "NOISY.md": "4ed3f16463d9062e543a96cd8eb8640b1b15ce7f6de6edc74e8b69473b5c9f6d",
}


def session(model, panel, slot, action, trial=trial_data):
    y = trial(panel, slot, action)
    meter, path = sha256(), sha256()
    observer = Observer(model)
    checkpoints = {}
    for start in range(0, LIMIT, BLOCK):
        sl = slice(start, start+BLOCK)
        reads, receipt = borrow(y[sl], [792386, panel, slot, start])
        meter.update(journal(receipt))
        path.update(action[sl].astype("<u2").tobytes()+reads.tobytes())
        observer.collect(action[sl], reads)
        if observer.n in TIMES or observer.n == observer.stop:
            state = dict(observer.forecast(), tape=meter.hexdigest(), path=path.hexdigest())
            if observer.n in TIMES:
                checkpoints[str(observer.n)] = state
            if observer.n == observer.stop:
                checkpoints["stopped"] = state
    if not observer.stop:
        checkpoints["stopped"] = checkpoints[str(LIMIT)]
    return checkpoints


def settings(model, panel, slot):
    rng = np.random.default_rng([792384, panel, slot])
    return dict(designed=np.full(LIMIT, model.action), random=rng.choice(ACTIONS, size=LIMIT))


def predictions():
    for p in range(PANELS):
        data, receipt = lower(*private(p), seed=p+1)
        model = Instrument(data)
        designs = dict(probe=model.action, dimension=model.dim, tape=receipt,
                       basis=sha256(model.basis.astype("<i8").tobytes()).hexdigest())
        for slot in range(6):
            paths = {k: session(model, p, slot, controls)
                     for k, controls in settings(model, p, slot).items()}
            yield dict(panel=p, slot=slot, design=designs, arms=paths)
        if p % 8 == 7:
            print("Sealed forecasts through chart", p+1, flush=True)


def run(write=False):
    g = verify()
    check(source_hashes(HOME, LOCK) == LOCK, "Geometry or paid test changed")
    g.record(COMPASS/HOME.name/"geometry.json", LOCK["geometry.json"])
    g.verify()
    payload = b"".join(journal(v) for v in predictions())
    seal("forecasts.jsonl", payload, write)
    files = [*LOCK, "learner_repair.py", "private_repair.py", "freeze_repair.py", "forecasts.jsonl"]
    out = dict(hashes=source_hashes(HOME, files), sessions=PANELS*6, paired_arms=2)
    seal("frozen.json", out, write)
    print("Forecast lock", digest("frozen.json"), flush=True)
    return out
