"""Apply a fixed policy on unobserved events using the paid fleet, with no training labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_policy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from bisect import bisect_left
from hashlib import sha256

import numpy as np

from validation_source import (COMPASS, HOME, borrow, check, digest, journal,
                               rows, seal, source_hashes, verify)
from freeze_guard import previous
from freeze_teams import raw_data
from phase_code import alphabet, cycle, packet, posterior
from validate_law import gram, group, words

LOCK = "807dccdc2cde417237e9550f33ec8bd82010c1cd2e9c06d984accf17db167dd7"
HELD = range(512, 768)


def change(weights, g, cuts, steps):
    w = np.array(weights, dtype=np.int64)
    return steps[bisect_left(cuts, int(w @ g @ w))]


def measure(j, device, cuts, steps, messages):
    model = previous(device)
    sensor = group(model)
    g = gram(model)
    u = cycle(g)
    factors = np.array([[x/r[0] for x in r[1:]] for r in sensor.a])
    log = np.log1p(factors @ (u @ alphabet()[0].T).astype(float))
    paid, answers = sha256(), []
    for idx, e in enumerate(HELD):
        data, ticket = borrow(raw_data(e, j, model.action), [792413, e, j])
        paid.update(journal(ticket))
        l = log[sensor.ids[words(data)]]
        record = dict(equal=posterior(l[:40].sum(axis=0), u))
        if j == 0:
            observed = l.sum(axis=0)
            messages.append(packet(observed))
            record.update(sender=posterior(observed, u))
        else:
            observed = l[:32].sum(axis=0)
            for label, code in (("shared", messages[idx]), ("stale", messages[(idx+1) % len(HELD)])):
                w = posterior(observed, u, code, True)
                record[label] = [w, change(w, g, cuts, steps)]
        answers.append(record)
    out = dict(panel=device["panel"], answers=answers, tape=paid.hexdigest())
    if j == 0:
        out.update(messages=messages.copy())
    return out


def run(write=False):
    g = verify()
    policy = g.record(COMPASS/HOME.name/"policy.json", LOCK)
    g.verify()
    messages, data = [], []
    for j, device in enumerate(rows("fleet.jsonl")):
        output = measure(j, device, policy["cutoffs"], policy["fits"]["adaptive"]["steps"], messages)
        data.append(journal(output))
        if (j+1) % 8 == 0:
            print("Third cohort", j+1, flush=True)
    seal("deployment.jsonl", b"".join(data), write)
    out = dict(hashes=source_hashes(HOME, ["freeze_policy.py", "policy.json", "deployment.jsonl"]),
               fixed=policy["fits"]["fixed"]["steps"][0], events=len(HELD))
    seal("deploy_lock.json", out, write)
    print("Deployment", digest("deploy_lock.json"), flush=True)
    return out
