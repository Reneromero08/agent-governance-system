"""Require every physical replay to match the pre-scoring lock before exposing outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from hashlib import sha256

import numpy as np

from trust_source import COMPASS, HOME, check, digest, read, rows, source_hashes, verify
from audit_clock import clock
from audit_trust import ORDER, incoming, reproduce
from freeze_trust import FLEET, POLICY, route
from moments import channel
from run_trust import LOCK
from types import SimpleNamespace

PIN = {
    "lock.json": LOCK,
    "audit_trust.py": "48c66e8071704a6887ef6bc8a1878afaa68a21f6fd0e1b6f9bd43637f755d5ec",
}


def inputs():
    check(source_hashes(HOME, PIN) == PIN, "Changed lock or independent audit")
    graph = verify()
    graph.record(COMPASS/HOME.name/"lock.json", LOCK)
    graph.verify()
    lock = read("lock.json")
    check(tuple(lock["arms"]) == ORDER, "Arm order")
    devices, logs = rows(FLEET), rows("decisions.jsonl")
    check(len(devices) == len(logs) == 32, "Missing reader")
    sent = logs[0]["broadcasts"]
    received = incoming(sent)
    check(received == route(sent) and len(sent) == 3072, "Routing")
    return devices, logs, received, read(POLICY)


def replay():
    devices, logs, received, policy = inputs()
    a, den, inc = clock()
    ppb = channel(SimpleNamespace(a=a, den=den, inc=inc))
    check(all(d["rounding_ppb"] == ppb for d in logs), "Bias audit")
    answers = []
    for j, (device, lock) in enumerate(zip(devices, logs, strict=True)):
        answers.append(reproduce(j, device, lock, received, policy))
        if j % 4 == 3:
            print("Physical replay", j+1, flush=True)
    return tuple(np.stack(xs, axis=0) for xs in zip(*answers, strict=True))


def fingerprints(batch):
    actions, state, reserve = batch
    check(actions.shape == (32, 3072, 9, 11) and state.shape == (32, 3072, 5)
          and reserve.shape == (32, 3072, 11), "Wrong shape")
    return dict(actions=sha256(actions.astype("<i4").tobytes()).hexdigest(),
                trajectory=sha256(np.rint(state*100000).astype("<i4").tobytes()).hexdigest(),
                reserve=sha256(reserve.astype("<i8").tobytes()).hexdigest())
