"""Fit a monotone step schedule under a training harm budget on events 0 through 255.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_policy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from bisect import bisect_left
from collections import Counter

import numpy as np

from validation_source import COMPASS, HOME, check, digest, rows, seal, source_hashes, verify
from freeze_teams import EVENTS, shape
from learner_repair import Q
from score_validation import G, tag

LOCK = {
    "POLICY.md": "cbaaff82c290f9952454924ff69805b79ee296da95aa1066a3740c3201a9c268",
    "guarded.json": "300b37c1ac7caba9154f6224457f636f7b0df2abe70978022b3d2cdbee27a52d",
}


def optimize(tables, budget):
    # For a fixed final step and exact harm count keep the best gain, then
    # the lexicographically smaller history. Every extension uses only this state.
    states = {(0, 0): (0, ())}
    for table in tables:
        new = {}
        for (last, past), (previous, path) in states.items():
            for step in range(last, len(table)):
                delta, cost = table[step]
                key = step, past+cost
                if key[1] > budget:
                    continue
                proposal = (previous+delta, path+(step,))
                incumbent = new.get(key)
                if (incumbent is None or proposal[0] > incumbent[0] or
                        (proposal[0] == incumbent[0] and proposal[1] < incumbent[1])):
                    new[key] = proposal
        states = new
    check(states, "Infeasible risk constraint")
    return min((-reward, harms, path) for (_, harms), (reward, path) in states.items())


def training():
    data = rows("fleet.jsonl")
    check(len(data) == 32 and EVENTS == range(256), "Wrong training fleet")
    sender = harms = sender_harm = 0
    records = []
    for j, d in enumerate(data):
        t = tag(d["panel"])[0]
        check(len(d["forecasts"]) == 256, "Event count")
        for e, entry in enumerate(d["forecasts"]):
            y = Q*shape(e, j)
            equal = t @ entry["local"]["40"]
            harms += int((2*y-equal) @ G @ equal < 0)
            w = t @ entry["mixture" if j else "alone"]
            energy = int(w @ G @ w)
            signal = int(2*y @ G @ w)
            if not j:
                sender += (signal-energy)*256
                sender_harm += int(signal < energy)
            else:
                records.append((energy, signal))
    records.sort()
    check(len(records) == 7936, "Incomplete training data")
    cuts = [records[i*(len(records)//8)-1][0] for i in range(1, 8)]
    counts = Counter()
    tables = [[[0, 0] for j in range(17)] for _ in range(8)]
    for energy, signal in records:
        index = bisect_left(cuts, energy)
        counts[str(index)] += 1
        for j in range(17):
            gain = j*(16*signal-j*energy)
            tables[index][j][0] += gain
            tables[index][j][1] += int(gain < 0)
    single = [[sum(tab[j][k] for tab in tables) for k in (0, 1)] for j in range(17)]
    budget = 4*harms//5
    result = {}
    for key, problem in (("adaptive", tables), ("fixed", [single])):
        neg, fee, steps = optimize(problem, budget-sender_harm)
        result[key] = dict(steps=steps, harmful=fee+sender_harm, numerator=sender-neg)
    return dict(cutoffs=cuts, counts=dict(counts), equal_harm=harms, cap=budget, fits=result,
                sender_numerator=sender, sender_harm=sender_harm, tables=tables)


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Policy plan changed")
    graph = verify()
    graph.record(COMPASS/HOME.name/"guarded.json", LOCK["guarded.json"])
    graph.verify()
    result = training()
    result.update(hashes=source_hashes(HOME, [*LOCK, "fit_policy.py"]))
    seal("policy.json", result, write)
    print("Policy", digest("policy.json"), flush=True)
    return result
