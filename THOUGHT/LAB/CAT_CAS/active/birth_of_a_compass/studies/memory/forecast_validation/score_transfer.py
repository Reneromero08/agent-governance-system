"""Measure gains for an anonymous receiver after the message lock.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256

import numpy as np

from validation_source import COMPASS, HOME, check, digest, journal, rows, seal, source_hashes, verify
from freeze_transfer import SETS, biases
from learner_repair import Q
from phase_code import BUDGETS, TIMES, alphabet
from score_validation import DEN0, G, TARIFF, paired, tag
from world_repair import lower, private

LOCK = "b772e58adbdc0b38c5dd6e927220d63d3dfc1c28f7d8ba4e21feede52435126b"
METHODS = ("local", "source", "source_mix", "stale", "stale_mix", "total")


def logs():
    check(digest("packet_lock.json") == LOCK, "Packet input drift")
    graph = verify()
    graph.record(COMPASS/HOME.name/"packet_lock.json", LOCK)
    graph.verify()
    logs = rows("packets.jsonl")
    check([r["pair"] for r in logs] == [i for a in SETS.values() for i in a], "Incomplete pairs")
    return logs


def coordinates(device, paid):
    p = device["panel"]
    if paid:
        if "refusal" in device:
            return None
        data, _ = lower(*private(p))
        if any(set(r["support"]) != data[r["mask"]].keys() for r in device["payments"]):
            return None
        check(sum(v["tape"]["bytes"] for v in device["payments"]) == TARIFF, "Paid meter")
    t, b, family = tag(p)
    check(sha256(b.astype("<i8").tobytes()).hexdigest() == device["basis"], "Basis")
    check(sha256(journal(family)).hexdigest() == device["maps"], "Support")
    return t


def one(row, lookup):
    i = row["pair"]
    if not row.get("forecasts"):
        return None
    a, b = biases(i)
    indices = []
    for field, x in zip(("source", "target"), (a, b)):
        info = row[field]
        t = coordinates(info, i in SETS["paid"])
        if t is None:
            return None
        u = np.array(info["frame"])
        check(np.array_equal(u.T @ u, np.eye(11)), "Frame")
        indices.append(lookup[tuple(u.T @ t.T @ x)])
    check(indices[0] == indices[1], "Orbit transfer failed")
    truth = Q*b
    best = int(truth @ G @ truth)
    check([(v["n"], v["m"]) for v in row["forecasts"]] ==
          [(n, m) for n in BUDGETS for m in TIMES], "Missing schedule")
    reports = []
    for v in row["forecasts"]:
        gains = {}
        for label in METHODS:
            w = t @ np.array(v["weights"][label], dtype=np.int64)
            check(max(abs(w)) <= Q and (label == "total" or v["m"] or not w.any()),
                  "Zero-shot or range error")
            gains[label] = best-int((truth-w) @ G @ (truth-w))
        key = BUDGETS.index(v["n"])
        reports.append(dict(panel=i, gains=gains, best=best, n=v["n"], m=v["m"],
                            correct=indices[0] == row["codes"][key],
                            stale_correct=indices[0] == row["stale"][key]))
    return reports


def summarize(reports):
    size = len(reports)
    ideal = sum(r["best"] for r in reports)
    out = {}
    for name in METHODS:
        values = [r["gains"][name] for r in reports]
        # Validation compares forecasts at 1/(8Q), hence its price denominator
        # is 64 times larger. Express paired deltas in those same units.
        d = [64*(r["gains"][name]-r["gains"]["local"]) for r in reports]
        out[name] = dict(positive=sum(x > 0 for x in values), hurt=sum(x < 0 for x in values),
                         gain=str(F(sum(values), size*DEN0)), recovery=round(sum(values)/ideal, 9),
                         paired_local=paired(d, reports))
    return dict(ideal=str(F(ideal, size*DEN0)), pairs=size, scores=out)


def run(write=False):
    data = logs()
    dictionary, ids = alphabet()
    lookup = {tuple(row): int(code) for row, code in zip(dictionary, ids)}
    groups = defaultdict(list)
    failed = []
    for row in data:
        i = row["pair"]
        scope = "paid" if i in SETS["paid"] else "supplied"
        panels = SETS[scope]
        next_i = i+1 if i+1 in panels else panels.start
        check(data[next_i]["codes"] == row["stale"], "Stale control")
        results = one(row, lookup)
        if not results:
            failed.append(i)
            continue
        for r in results:
            groups[scope, r["n"], r["m"]].append(r)
    scores = {}
    for scope in SETS:
        scores[scope] = {}
        for n in BUDGETS:
            zero = groups[scope, n, 0]
            scores[scope][str(n)] = dict(correct=sum(r["correct"] for r in zero),
                                         stale_correct=sum(r["stale_correct"] for r in zero),
                                         times={str(m): summarize(groups[scope, n, m])
                                                for m in TIMES if groups[scope, n, m]})
    out = dict(hashes=source_hashes(HOME, ["packet_lock.json", "score_transfer.py"]),
               failures=failed, cohorts=scores, calibration_per_paid_reader=TARIFF)
    seal("transfer.json", out, write)
    print("Transfer", digest("transfer.json"), flush=True)
    return out
