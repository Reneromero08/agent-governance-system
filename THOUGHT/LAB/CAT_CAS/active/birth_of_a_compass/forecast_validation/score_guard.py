"""Verify all guard decisions in physical coordinates and price new events.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from collections import Counter
from fractions import Fraction as F
from statistics import mean, stdev

import numpy as np

from validation_source import COMPASS, HOME, check, digest, rows, seal, source_hashes, verify
from audit_transfer import check_code, check_forecast, inspect, reference
from audit_clock import physical_words
from freeze_guard import FRESH
from freeze_teams import raw_data, shape
from learner_repair import Q
from score_validation import DEN, G, tag

LOCK = "9894f86e92a123ade0d6cd8cf07d395de57f9377933d586fe86a0c364ccad44a"
ARMS = ("equal", "equal_guard", "trust", "mixture", "half", "guard", "stale", "stale_guard")


def confirm(log, t, state, code=None):
    # Check in physical coordinates. Sort by projected gain once to
    # compute all eight tail probabilities from a cumulative table.
    values, ids, _ = reference()
    probability = np.exp(log-log.max())
    if code is not None:
        selected = ids == code
        probability[selected] *= 1+3*len(ids)/sum(selected.tolist())
    w = t @ state[0]
    check(np.array_equal(w, np.rint(Q*np.average(values, weights=probability, axis=0))),
          "Different posterior")
    v = G @ w
    score = (physical_words()[0] @ v)*(16*Q)
    order = np.argsort(score)
    mass = np.r_[0.0, np.cumsum(probability[order])]
    places = np.searchsorted(score[order], np.arange(1, 9)*(w @ v), side="right")
    passed = np.flatnonzero(mass[places] <= mass[-1]/40)
    check(state[1] == len(passed), "Wrong tail decision")


def forecasts(r):
    w, k = r["equal"]
    out = dict(equal=8*np.array(w), equal_guard=k*np.array(w))
    if "send" in r:
        out.update({a: 8*np.array(r["send"]) for a in ARMS[2:]})
    else:
        x, j = r["shared"]
        y, h = r["late"]
        out.update(trust=8*np.array(r["trust"]), stale=8*np.array(r["stale"]),
                   mixture=8*np.array(x), half=4*np.array(x), guard=j*np.array(x),
                   stale_guard=h*np.array(y))
    return out


def metrics(data, base, available, right):
    n = len(data)
    gaps = [sum(x)-sum(y) for x, y in zip(data, base)]
    harms = [sum(a < 0 for a in x)-sum(b < 0 for b in y) for x, y in zip(data, base)]
    total = sum(map(sum, data))
    split = {}
    for flag in (True, False):
        subset = [i for i, f in enumerate(right) if flag == f]
        q = sum(sum(data[i]) for i in subset)
        split["correct" if flag else "wrong"] = dict(events=len(subset),
            fraction=round(q/sum(available[i] for i in subset), 9) if subset else None,
            harmful=sum(a < 0 for i in subset for a in data[i]))
    return dict(gain=str(F(total, n*32*DEN)), recovered=round(total/sum(available), 9),
                harmful=sum(x < 0 for block in data for x in block),
                unchanged=sum(x == 0 for block in data for x in block),
                wins=sum(x > 0 for x in gaps), losses=sum(x < 0 for x in gaps),
                paired_gain=str(F(sum(gaps), n*32*DEN)),
                gain_se=round(stdev(gaps)/(32*DEN*n**0.5), 13),
                paired_harm=round(mean(harms)/32, 9),
                harm_se=round(stdev(harms)/(32*n**0.5), 9),
                split=split)


def run(write=False):
    check(digest("guard_lock.json") == LOCK, "Unlocked decisions")
    graph = verify()
    graph.record(COMPASS/HOME.name/"guard_lock.json", LOCK)
    graph.verify()
    base, devices = rows("fleet.jsonl"), rows("guards.jsonl")
    messages = devices[0]["packets"]
    check(len(devices) == len(base) == 32 and len(messages) == len(FRESH), "Fleet size")
    scores = {a: [[] for _ in FRESH] for a in ARMS}
    counts = {a: Counter() for a in ("equal", "shared", "late")}
    available = [0 for _ in FRESH]
    right = []
    words, ids = physical_words()
    lookup = {tuple(w): int(code) for w, code in zip(words, ids)}
    for j, (dev, record) in enumerate(zip(devices, base)):
        p = dev["panel"]
        check(p == record["panel"] and len(dev["states"]) == len(FRESH), "Reader mismatch")
        t = tag(p)[0]
        for i, (e, decision) in enumerate(zip(FRESH, dev["states"])):
            s = record["action"]
            obs = inspect(p, s, raw_data(e, j, s), [32, 40] if j else [40, 288])
            confirm(obs[40], t, decision["equal"])
            if j == 0:
                check_code(obs[288], messages[i])
                check_forecast(obs[288], t, decision["send"])
                right.append(lookup[tuple(shape(e, j))] == messages[i])
            else:
                stale = messages[(i+1) % len(messages)]
                check_forecast(obs[32], t, decision["trust"], messages[i])
                check_forecast(obs[32], t, decision["stale"], stale)
                confirm(obs[32], t, decision["shared"], messages[i])
                confirm(obs[32], t, decision["late"], stale)
            for key in counts:
                if key in decision:
                    counts[key][str(decision[key][1])] += 1
            target = (8*Q)*shape(e, j)
            best = int(target @ G @ target)
            available[i] += best
            for key, w in forecasts(decision).items():
                residual = target-t @ w
                scores[key][i].append(best-int(residual @ G @ residual))
        if (j+1) % 8 == 0:
            print("Reconstructed guards", j+1, flush=True)
    prices = {k: metrics(data, scores["equal"], available, right) for k, data in scores.items()}
    files = ["score_guard.py", "guard_lock.json", "proofs.json"]
    out = dict(hashes=source_hashes(HOME, files), events=len(FRESH), correct=sum(right),
               arms=prices, steps=counts, forecasts=len(FRESH)*len(devices),
               direct_checks=sum(sum(x.values()) for x in counts.values()))
    seal("guarded.json", out, write)
    print("Guarded gains", digest("guarded.json"), flush=True)
    return out
