"""Evaluate the replay intervention including the cost of identifying the two directions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from collections import Counter

import numpy as np

from commands import ARMS
from outcomes import profitable, unpack
from source import HOME, POPULATIONS, REPS, TWINS, check, digest, encode, lines, read, seal, source_hashes

SEED = 6300000000
PIN = "fccf9f108490cb65ae9bbe2531c25fa81c8b5ee41c41d8a0e4ba554e28823792"


def metrics(entry, goal):
    if isinstance(entry, list):
        answer, _, trace = entry
        calls = unpack(trace)
        cost = sum(a.bit_count() for a, _ in calls)
        used, triples, compressed, switch, violation = len(calls), sum(a == 7 for a, _ in calls), 0, 0, 0
    else:
        answer, cost, used = entry["answer"], entry["cost"], entry["panels"]
        triples, violation = entry["triples"], int(entry["alarms"] > 0)
        compressed, switch = int(entry["switch"] is not None), entry["switch"] or 0
    good, error = int(answer == goal), int(answer is not None and answer != goal)
    return [good, error, int(answer is None), cost, used, triples, compressed, switch, violation,
            int(error and not violation), 160*(good-9*error)-cost]


def summary(data):
    result = {}
    for name, v, sample in zip(ARMS, data.sum(axis=0), data.transpose(1, 0, 2), strict=True):
        win, err, wait, cost, draws, triples, learned, switch, warnings, silent, score = map(int, v)
        n = win+err+wait
        result[name] = dict(correct=win, wrong=err, deferred=wait, n=n, packets=cost, mean_cost=cost/n,
                            mean_panels=draws/n, panels=draws, all_three=triples, calibrated=learned,
                            mean_switch=switch/learned if learned else None, warnings=warnings, silent=silent,
                            value=score/(160*n), quantiles=np.quantile(sample[:, 3], [.5, .9, .99]).tolist())
    return result


def differences(data):
    sums = data.reshape(REPS, len(POPULATIONS), len(ARMS), 11).sum(axis=1)
    diff = sums[:, :1]-sums[:, 1:]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(REPS, size=(10000, REPS))
    result = {}
    for i, name in enumerate(ARMS[1:]):
        estimates = {}
        for label, col, units in (("score", 10, 160), ("packets", 3, 1)):
            x = diff[:, i, col]
            draws = x[idx].sum(axis=1)/(len(data)*units)
            estimates[label] = dict(mean=float(x.sum()/(len(data)*units)),
                                    interval=np.quantile(draws, [.025, .975]).tolist())
        result[name] = estimates
    return result


def report(write=False):
    check(digest("responses.json") == PIN, "Frozen responses changed")
    check(read("responses.json")["hashes"]["commands.jsonl"] == digest("commands.jsonl"), "Changed receipts")
    rows, populations, examples = [], [], {}
    for i, trial in enumerate(lines("commands.jsonl")):
        check(trial["index"] == i, "Missing trial")
        population = POPULATIONS[i % 70]
        populations.append(population)
        book = trial["records"]
        goal = profitable(population)
        rows.append([metrics(book[arm], goal) for arm in ARMS])
        if goal and book["learn"]["switch"] and book["learn"]["answer"] == 1:
            examples.setdefault("upgrade", i)
        if book["guard"]["answer"] == int(not goal):
            examples.setdefault("silent", i)
    data = np.asarray(rows, dtype=np.int64)
    check(data.shape == (4480, len(ARMS), 11), "Incomplete experiment")
    whole = summary(data)
    groups = {label: summary(data[[f(s) for s in populations]]) for label, f in {
        "upgrade": profitable, "retain": lambda s: not profitable(s),
        "even": lambda s: s == TWINS[0], "odd": lambda s: s == TWINS[1]}.items()}
    paired = differences(data)
    good = groups["upgrade"]["learn"]
    passed = (whole["learn"]["wrong"] == 0 and 10*good["correct"] >= 9*good["n"]
              and paired["independent"]["score"]["interval"][0] > 0)
    record = dict(hashes=source_hashes(HOME, ["responses.json", "evaluation.py", "outcomes.py"]),
                  seed=SEED, all=whole, groups=groups, paired=paired, passed=passed, examples=examples)
    seal("replay.json", encode(record), write)
    print("Replay test", passed, digest("replay.json"), flush=True)
    return record
