"""Independently enumerate step schedules, check new forecasts and price deployment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_policy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement
from statistics import mean, stdev

import numpy as np

from validation_source import COMPASS, HOME, check, digest, read, rows, seal, source_hashes, verify
from audit_clock import physical_words
from audit_transfer import inspect, check_code, check_forecast
from freeze_policy import HELD
from freeze_teams import shape, raw_data
from learner_repair import Q
from score_validation import DEN0, G, tag

LOCK = "9e42b159389b64c128316c0b6fd8923cf3e505eeb71e9ccca7b18a4c8b40eae6"
DEN = DEN0*256
ARMS = ("equal", "mixture", "fixed", "adaptive", "stale")


def exhaustive(policy):
    # Enumerate complete schedules independently of the DP.
    tables = policy["tables"]
    opt = {}
    count = 0
    for steps in combinations_with_replacement(range(17), 8):
        count += 1
        harms, gain = policy["sender_harm"], policy["sender_numerator"]
        for k, j in enumerate(steps):
            delta, loss = tables[k][j]
            harms += loss
            gain += delta
        if harms > policy["cap"]:
            continue
        for label in (("adaptive", "fixed") if steps[0] == steps[-1] else ("adaptive",)):
            case = (-gain, harms, steps)
            if label not in opt or case < opt[label]:
                opt[label] = case
    for name, (neg, fee, steps) in opt.items():
        result = policy["fits"][name]
        check((result["numerator"], result["harmful"]) == (-neg, fee) and
              result["steps"] == list(steps[:1] if name == "fixed" else steps),
              "Dynamic program disagrees with enumeration")
    check(count == 735471 and set(opt) == {"adaptive", "fixed"}, "Enumeration size")
    return count


def compare(data, other):
    ds = [sum(a)-sum(b) for a, b in zip(data, other, strict=True)]
    hs = [sum(x < 0 for x in a)-sum(x < 0 for x in b) for a, b in zip(data, other, strict=True)]
    return dict(wins=sum(x > 0 for x in ds), losses=sum(x < 0 for x in ds),
                difference=str(F(sum(ds), len(ds)*32*DEN)),
                gain_se=round(stdev(ds)/(32*DEN*len(ds)**0.5), 13),
                harm_diff=round(mean(hs)/32, 9), harm_se=round(stdev(hs)/(32*len(hs)**0.5), 9))


def evaluate(policy):
    fleet, logs = rows("fleet.jsonl"), rows("deployment.jsonl")
    check(len(logs) == len(fleet) == 32, "Missing reader")
    fixed = policy["fits"]["fixed"]["steps"][0]
    codes = logs[0]["messages"]
    words, ids = physical_words()
    lookup = {tuple(x): int(o) for x, o in zip(words, ids)}
    correct = sum(codes[i] == lookup[tuple(shape(e, 0))] for i, e in enumerate(HELD))
    data = {a: [[] for _ in HELD] for a in ARMS}
    step_counts = Counter()
    total = 0
    for j, (old, fresh) in enumerate(zip(fleet, logs)):
        p, s = old["panel"], old["action"]
        check(fresh["panel"] == p and len(fresh["answers"]) == len(HELD), "Device")
        t = tag(p)[0]
        for i, (e, r) in enumerate(zip(HELD, fresh["answers"])):
            ll = inspect(p, s, raw_data(e, j, s), [32, 40] if j else [40, 288])
            check_forecast(ll[40], t, r["equal"])
            options = {"equal": 16*(t @ r["equal"])}
            if j == 0:
                check_code(ll[288], codes[i])
                check_forecast(ll[288], t, r["sender"])
                options.update({a: 16*(t @ r["sender"]) for a in ARMS[1:]})
            else:
                for label, code in (("shared", codes[i]), ("stale", codes[(i+1) % len(codes)])):
                    v, size = r[label]
                    check_forecast(ll[32], t, v, code, True)
                    w = t @ v
                    ix = sum(cut < int(w @ G @ w) for cut in policy["cutoffs"])
                    check(size == policy["fits"]["adaptive"]["steps"][ix], "Policy drift")
                    if label == "shared":
                        step_counts[str(size)] += 1
                        options.update(mixture=16*w, fixed=fixed*w, adaptive=size*w)
                    else:
                        options.update(stale=size*w)
            y = 16*Q*shape(e, j)
            total += int(y @ G @ y)
            for arm, forecast in options.items():
                data[arm][i].append(int((2*y-forecast) @ G @ forecast))
        if (j+1) % 8 == 0:
            print("Verified test fleet", j+1, flush=True)
    arms = {}
    for arm, events in data.items():
        gain = sum(map(sum, events))
        arms[arm] = dict(gain=str(F(gain, len(HELD)*32*DEN)),
                         harmful=sum(x < 0 for batch in events for x in batch),
                         ties=sum(x == 0 for batch in events for x in batch),
                         recovered=round(gain/total, 9), versus_equal=compare(events, data["equal"]),
                         versus_fixed=compare(events, data["fixed"]))
    return dict(arms=arms, steps=dict(step_counts), correct=correct,
                ideal=str(F(total, len(HELD)*32*DEN)))


def run(write=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"deploy_lock.json", LOCK)
    graph.verify()
    policy = read("policy.json")
    count = exhaustive(policy)
    out = evaluate(policy)
    out.update(hashes=source_hashes(HOME, ["score_policy.py", "deploy_lock.json"]),
               schedules=count, events=len(HELD), equal_trials=32*40,
               shared_trials=288+31*32, historical_trials=256*(288+31*65),
               training_prefix_trials=256*(288+31*40))
    seal("policy_results.json", out, write)
    print("Policy scores", digest("policy_results.json"), flush=True)
    return out
