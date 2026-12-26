"""Deliver two sensor bits through the tape with the landing and traversal held private.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from hashlib import sha256

import numpy as np

from landing_source import BLOCK, PANEL, POLICIES, TIMES, borrow, check, journal
from private_panel import subset
from detector import Reader, bins, forecast


def ring(k):
    # Physical slots in order. A0 starts at 0. Which way around
    # each component and the B origin are private switch settings.
    head, rem = divmod(k, 4)
    first = 1 if rem < 2 else -1
    second = 1 if rem % 2 else -1
    return [v for i in range(11) for v in ((first*i) % 11, 11+(head+second*i) % 11)]


def wiring(panel):
    return np.random.default_rng([792350, panel]).permutation(44).tolist()


def draws(panel, slot):
    rng = np.random.default_rng([792351, panel, slot])
    word = subset(rng, 8, TIMES[-1])
    other = subset(rng, 8, TIMES[-1])
    noise = rng.integers(67, size=(2, TIMES[-1]), dtype=np.uint8)
    return word, other, noise


def sense(q, cycle, where, word, ref, noise, at):
    delay, i, j = q
    arrived = cycle[(where[i]+delay) % 22]
    window = slice(at, at+BLOCK)
    a = noise[0, window] < 2+28*word[arrived, window]
    b = noise[1, window] < 2+28*ref[j, window]
    return np.stack((a, b), axis=1).astype(np.uint8)


def session(panel, slot, policy, source):
    cycle = ring(wiring(panel)[slot])
    where = [cycle.index(i) for i in range(22)]
    word, other, noise = source
    ref = other if policy == "shuffled" else word
    learner = Reader("both" if policy == "shuffled" else policy)
    receipt, history = sha256(), sha256()
    counts = [0, 0, 0]
    snapshots = []
    for at in range(0, TIMES[-1], BLOCK):
        q = learner.choose()
        counts[q[0]] += BLOCK
        replies = sense(q, cycle, where, word, ref, noise, at)
        paid, evidence = borrow(replies, [792352, panel, slot, POLICIES.index(policy), at])
        receipt.update(journal(evidence))
        history.update(bytes(q)+paid.tobytes())
        learner.accept(q, bins(paid))
        if at+BLOCK in TIMES:
            snapshots.append(dict(size=at+BLOCK, counts=counts.copy(),
                                  prediction=forecast(learner.weights),
                                  path=history.hexdigest(), tape=receipt.hexdigest()))
    return dict(panel=panel, slot=slot, policy=policy, records=snapshots)


def observations():
    for panel in range(PANEL):
        for slot in range(44):
            source = draws(panel, slot)
            for mode in POLICIES:
                yield session(panel, slot, mode, source)
        print("Recorded anonymous panel", panel+1, flush=True)
