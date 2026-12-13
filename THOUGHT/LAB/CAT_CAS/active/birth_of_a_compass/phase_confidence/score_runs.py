"""Separate uncertainty about the action, forecast, map and likelihood model.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
from collections import Counter
from math import log2

from sensor import (ALL, ARMS, BLOCK, HOME, LIMIT, N, NO, STOPS, check, packets, read, seal,
                    source_hashes, ticket_audit, votes)
from collect import records
from wagers import SCALE, THRESHOLD, weights


def selection(answers, gold):
    wrong = sum(y != g for (t, y), g in zip(answers, gold, strict=True) if y is not None)
    abstain = sum(y is None for t, y in answers)
    return dict(correct=len(gold)-wrong-abstain, wrong=wrong, defer=abstain,
                cost=sum(min(t, LIMIT) for t, y in answers),
                released_cost=sum(t for t, y in answers if y is not None),
                by_time=[sum(t <= k for t, y in answers) for k in STOPS])


def baseline(x):
    return next(((t, q["posterior"]) for t, q in zip(STOPS, x["log"])
                 if q["posterior"] is not None), (NO, None))


def get(x, key):
    return x["releases"].get(key, [NO, None])


def gains(data):
    result = []
    for k in range(2, len(STOPS)):
        counts = [sum(x["log"][k]["counts_1_15_9"][j] for x in data) for j in range(3)]
        check(sum(counts) == BLOCK*len(data), "Incomplete forecasts")
        # Positive means a shorter code than a uniform forecast. The
        # first block is exactly uniform and contributes zero.
        bits = sum(n*log2(q*11/67) for n, q in zip(counts, (1, 15, 9)))
        result.append(dict(through=STOPS[k], counts=counts, total_bits=round(bits, 6)))
    return result


def report(data, gold):
    times = [get(x, "move")[:2] for x in data]
    first = [baseline(x) for x in data]
    posterior = selection(first, gold)
    withdrawal = opposite = 0
    for x, (t, y) in zip(data, first, strict=True):
        later = [p["posterior"] for j, p in zip(STOPS, x["log"]) if j > t]
        withdrawal += any(q != y for q in later)
        opposite += any(q is not None and q != y for q in later)
    posterior.update(withdrawal=withdrawal, reversal=opposite)
    fixed = []
    for j, t in enumerate(STOPS):
        fixed.append(dict(t=t, wrong=sum(x["log"][j]["fixed"] != y for x, y in zip(data, gold)),
                          majority_wrong=sum(x["log"][j]["majority"] != y for x, y in zip(data, gold)),
                          origin_hits=sum(x["log"][j]["peak"][0] == x["offset"] for x in data)
                          if t and data[0]["offset"] is not None else None))
    out = dict(n=len(gold), buys=sum(gold), move=selection(times, gold), posterior=posterior,
               forced=fixed, gain=gains(data))
    out["exclusions"] = sum(x["true_exit"] <= LIMIT for x in data)
    out["empty"] = sum("empty" in x["releases"] for x in data)
    out["any_wrong"] = sum(bool(x["errors"]) for x in data)
    out["early_correct"] = sum(t < get(x, "map")[0] and y == g
                               for x, (t, y), g in zip(data, times, gold, strict=True))
    out["early_buys"] = sum(t < get(x, "map")[0] and y == g and g
                            for x, (t, y), g in zip(data, times, gold, strict=True))
    out["before_forecast"] = sum(t < get(x, "forecast")[0] for x, (t, y) in zip(data, times))
    out["after_forecast"] = sum(t > get(x, "forecast")[0] for x, (t, y) in zip(data, times))
    for key in ("map", "forecast"):
        out[key] = dict(defer=sum(get(x, key)[0] == NO for x in data),
                        wrong=sum(key in x["errors"] for x in data),
                        by_time=[sum(get(x, key)[0] <= k for x in data) for k in STOPS])
    return out


def summaries(runs):
    rows = packets()
    check([r["i"] for r in runs] == list(range(len(rows))), "Data order")
    ambiguous = [i for i, r in enumerate(rows) if 0 < votes(r["menus"], r["offer"]) < ALL]
    check(len(ambiguous) == 173, "Unexpected cases")
    output = {}
    for name, ids in (("all", range(len(rows))), ("disputed", ambiguous)):
        gold = [rows[i]["margin"] >= 0 for i in ids]
        output[name] = {arm: report([runs[i][arm] for i in ids], gold) for arm in ARMS}
    wrong = read("misreport.json")["same_offer_opposites"]
    others = [runs[w["i"]]["clock"] for w in wrong]
    flips = [w["other"] > 0 for w in wrong]
    output["coherent"] = dict(eligible=len(wrong),
                              move=selection([get(x, "move")[:2] for x in others], flips),
                              posterior=selection([baseline(x) for x in others], flips))
    return output


def run(write=False):
    result = summaries(records())
    hashes = source_hashes(HOME, ["misreport.json", "streams.jsonl", "score_runs.py",
                                  "collect.py", "wagers.py"])
    data = dict(hashes=hashes, report=result, budgets=STOPS, scale=SCALE, cutoff=THRESHOLD,
                rounds=weights()[1], tickets=ticket_audit())
    seal("summary.json", data, write)
    for k, r in result["disputed"].items():
        print(k, r["move"], "early", r["early_correct"], "wrong", r["any_wrong"])
    return data
