"""Evaluate blind proposals, releases and abstentions only after prediction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes
"""
from hashlib import sha256
from math import log2
import json

from untagged import (ARMS, HOME, LIMIT, N, NO, PERIODS, PINS, TRAIN, assignment, check, digest,
                      encode, journal, packets, public, read, scenario, seal, source_hashes, votes)
from blind import observe
from reserve import evaluate


def trial(i, row):
    paid, hidden, loan = scenario(i, row["truth"])
    p = assignment()[i]
    result = dict(i=i, receipt=loan, period=p)
    for arm in ARMS:
        proposed, track, details = observe(public(row), paid[arm])
        report = evaluate(row, track)
        report.update(details)
        report["fit"] = proposed
        report["right_chart"] = proposed["chart"] == row["truth"]
        report["observations"] = sha256(encode(paid[arm])).hexdigest()
        if arm in hidden:
            actual, word = hidden[arm], proposed["word"]
            report["right_period"] = p == len(word)
            report["right_word"] = list(word) == actual[:p]
            report["mode_hits"] = sum(word[t % len(word)] == actual[t] for t in range(TRAIN, LIMIT))
            report["actual"] = actual[:p]
        result[arm] = report
    return result


def records():
    return [json.loads(line) for line in (HOME/"observations.jsonl").read_bytes().splitlines()]


def batch(write=False):
    raw = bytearray()
    for i, row in enumerate(packets()):
        raw.extend(journal(trial(i, row)))
        if (i+1) % 30 == 0:
            print("Sequences in each arm", i+1, flush=True)
    seal("observations.jsonl", bytes(raw), write)
    print(digest("observations.jsonl"))


def gains(r):
    return sum(n*log2(w*11/67) for n, w in zip(r["scores_1_15_9"], (1, 15, 9)))


def aggregate(cases):
    out = dict(n=len(cases), chart=sum(r["right_chart"] for r in cases),
               total_bits=round(sum(map(gains, cases)), 6),
               positive=sum(gains(r) > 0 for r in cases),
               no_maps=sum("empty" in r["releases"] for r in cases),
               true_lost=sum(r["true_exit"] <= LIMIT for r in cases),
               any_wrong=sum(bool(r["wrong"]) for r in cases))
    if "actual" in cases[0]:
        out.update(period=sum(r["right_period"] for r in cases),
                   word=sum(r["right_word"] for r in cases),
                   modes=sum(r["mode_hits"] for r in cases),
                   joint=sum(r["right_chart"] and r["right_word"] for r in cases))
    for k in ("move", "map", "forecast"):
        events = [r["releases"][k] for r in cases if k in r["releases"]]
        wrong = sum(k in r["wrong"] for r in cases)
        missing = len(cases)-len(events)
        out[k] = dict(correct=len(events)-wrong, wrong=wrong, missing=missing,
                      cost=sum(e[0] for e in events)+LIMIT*missing,
                      by_time=[sum(e[0] <= t for e in events) for t in (0, 128, 160, 192)])
    out["early"] = sum("move" in r["releases"] and "move" not in r["wrong"]
                       and r["releases"]["move"][2] > 1 for r in cases)
    out["early_buy"] = sum("move" in r["releases"] and "move" not in r["wrong"]
                           and r["releases"]["move"][2] > 1 and r["releases"]["move"][1]
                           for r in cases)
    return out


def summary(write=False):
    data, rows = records(), packets()
    check(len(data) == len(rows) == 240 and [r["i"] for r in data] == list(range(240)), "Order")
    needed = [i for i, row in enumerate(rows) if 0 < votes(
        row["menus"], row["offer"]).bit_count() < N]
    check(len(needed) == 177, "Different game sample")
    report = {}
    for key, indices in (("all", range(240)), ("disputed", needed)):
        report[key] = {arm: aggregate([data[i][arm] for i in indices]) for arm in ARMS}
        report[key+"_by_period"] = {
            str(p): {arm: aggregate([data[i][arm] for i in indices if data[i]["period"] == p])
                     for arm in ARMS} for p in PERIODS}
    forward = report["disputed"]["forward"]
    passed = all(forward["total_bits"] > max(0, report["disputed"][k]["total_bits"])
                 and forward["move"]["correct"] > report["disputed"][k]["move"]["correct"]
                 for k in ("shuffled", "independent"))
    rec = dict(hashes=source_hashes(HOME, [*PINS, "untagged.py", "measure.py", "blind.py",
                                           "observations.jsonl"]), report=report, passed=passed)
    seal("comparison.json", rec, write)
    print("Disputed", [(key, r["move"]["correct"], r["move"]["wrong"], r["total_bits"])
                       for key, r in report["disputed"].items()], flush=True)
    return rec
