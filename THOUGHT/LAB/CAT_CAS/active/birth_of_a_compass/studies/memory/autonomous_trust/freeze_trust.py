"""Collect paid paths and seal choices before opening simulated outcomes.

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

from trust_source import (COMPASS, HOME, borrow, check, digest, journal, read, rows,
                          seal, source_hashes, verify)
from freeze_guard import previous
from freeze_teams import raw_data
from moments import channel
from phase_code import alphabet, cycle, packet, posterior
from receiver import ARMS, Recipient
from validate_law import gram, group, words

LOCK = {
    "LEARNING.md": "1c97d66761e500873e13c55c9a10fb6eb6f00e4f397832cc3cdd016cdf8b412e",
    "spectrum.json": "41fd13afb43495d807dc6ab6ebe9841e88908f689190dde2b5dc3e24aaf3548f",
}
FLEET = "../forecast_validation/fleet.jsonl"
POLICY = "../forecast_validation/policy.json"
PAIRS, LENGTH, FIRST = 16, 96, 4000
N = PAIRS*2*LENGTH
EVENTS = range(FIRST, FIRST+N)


def route(outgoing):
    streams = np.array(outgoing).reshape(PAIRS, 2, LENGTH)
    incoming = streams.copy()
    for i in range(PAIRS):
        for t in range(LENGTH):
            if (i+t//32) % 2:
                incoming[i, :, t] = streams[i, ::-1, t]
    return incoming.ravel().tolist()


def fingerprint(array):
    return sha256(np.asarray(array, dtype="<i4").tobytes()).hexdigest()


def receipt(panel, meter, choices, stats, messages):
    check(choices.shape == (N, len(ARMS), 11) and abs(choices).max() <= 65536, "Forecast")
    check(np.isfinite(stats).all() and abs(stats).max() <= 126.000001, "State")
    return dict(panel=panel, tape=meter.hexdigest(), decisions=fingerprint(choices),
                states=fingerprint(np.rint(100000*stats)), broadcasts=messages)


def collect(j, device, incoming, policy):
    m = previous(device)
    a = group(m)
    g = gram(m)
    u = cycle(g)
    bound = channel(a)
    vectors = (alphabet()[0]@u.T).astype(float)
    coeff = np.array([[x/r[0] for x in r[1:]] for r in a.a])
    logs = np.log1p(coeff@vectors.T)
    check(np.isfinite(logs).all(), "Finite likelihood")
    meter = sha256()
    choices = np.empty((N, len(ARMS), 11), dtype=np.int64)
    states = np.zeros((N, 5))
    sent = []
    n = 40 if j else 288
    for i, e in enumerate(EVENTS):
        raw, ticket = borrow(raw_data(e, j, m.action)[:n], [792413, e, j])
        meter.update(journal(ticket))
        data = logs[a.ids[words(raw)]]
        choices[i, 0] = np.array(posterior(data[:40].sum(0), u))*16
        if not j:
            source = data.sum(0)
            sent.append(packet(source))
            choices[i, 1:] = np.array(posterior(source, u))*16
            continue
        if not i % LENGTH:
            reader = Recipient(vectors, g, policy)
        choices[i, 1:], states[i] = reader.act(data[:32], incoming[i])
    item = receipt(device["panel"], meter, choices, states, sent)
    item.update(rounding_ppb=bound, first=choices[0].tolist())
    return item


def run(write=False):
    graph = verify()
    check(source_hashes(HOME, LOCK) == LOCK, "Plan changed")
    graph.record(COMPASS/HOME.name/"spectrum.json", LOCK["spectrum.json"])
    graph.verify()
    devices, policy = rows(FLEET), read(POLICY)
    check([v["panel"] for v in devices] == list(range(1500000, 1500032)), "Fleet")
    logs, incoming = [], None
    for j, device in enumerate(devices):
        item = collect(j, device, incoming, policy)
        if not j:
            incoming = route(item["broadcasts"])
        logs.append(journal(item))
        if j % 4 == 3:
            print("Sealed devices", j+1, flush=True)
    seal("decisions.jsonl", b"".join(logs), write)
    hashes = source_hashes(HOME, [*LOCK, "freeze_trust.py", "receiver.py", "decisions.jsonl",
                                   FLEET, POLICY])
    data = dict(hashes=hashes, arms=ARMS, pairs=PAIRS, length=LENGTH, first=FIRST,
                trials=N*1280, tape_bytes=N*(288+31*40)*132, message_bits=7*N,
                calibration_bits=sum(r["tape"]["bytes"] for d in devices for r in d["payments"]))
    seal("lock.json", data, write)
    print("Lock", digest("lock.json"), flush=True)
    return data
