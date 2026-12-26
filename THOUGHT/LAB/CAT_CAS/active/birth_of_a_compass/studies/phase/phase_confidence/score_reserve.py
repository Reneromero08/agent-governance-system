"""Compare one and five evidence accounts on the same predictions and data.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
from math import log2

from sensor import (BLOCK, HOME, LIMIT, N, NO, STOPS, check, read, seal, source_hashes, votes)
from score_runs import get, selection
from fresh import CHANNELS
from reserve import FIVE, records


def arm_report(data, gold, rule):
    selected = [entry[rule] for entry in data]
    moves = [get(x, "move")[:2] for x in selected]
    out = dict(move=selection(moves, gold), exits=sum(x["true_exit"] <= LIMIT for x in selected),
               empty=sum("empty" in x["releases"] for x in selected),
               any_wrong=sum(bool(x["wrong"]) for x in selected),
               early=sum(y == g and t < get(x, "map")[0] for x, (t, y), g in zip(selected, moves, gold)),
               early_buy=sum(y == g and g and t < get(x, "map")[0]
                             for x, (t, y), g in zip(selected, moves, gold)))
    for key in ("forecast", "map"):
        out[key] = dict(defer=sum(get(x, key)[0] == NO for x in selected),
                        wrong=sum(key in x["wrong"] for x in selected),
                        by_time=[sum(get(x, key)[0] <= k for x in selected) for k in STOPS])
    return out


def comparison(data, gold):
    out = {rule: arm_report(data, gold, rule) for rule in ("first", "reserve")}
    out["n"] = len(data)
    new = lost = faster = slower = 0
    for x, g in zip(data, gold):
        t, a = get(x["first"], "move")[:2]
        s, b = get(x["reserve"], "move")[:2]
        new += a != g and b == g
        lost += a == g and b != g
        faster += a == b == g and t > s
        slower += a == b == g and t < s
    check(out["reserve"]["move"]["correct"]-out["first"]["move"]["correct"] == new-lost,
          "Bad paired difference")
    out["paired"] = dict(newly_correct=new, lost_correct=lost, both_right_faster=faster,
                         both_right_slower=slower)
    blocks = []
    for j in range(1, LIMIT//BLOCK):
        counts = [sum(x["books"][j][2][k] for x in data) for k in range(4)]
        check(sum(counts) == BLOCK*len(data), "Wrong budget")
        bits = sum(n*log2(q*11/67) for n, q in zip(counts[:3], (1, 15, 9)))
        blocks.append(dict(through=(j+1)*BLOCK, counts=counts, total_bits=round(bits, 6)))
    out["gain"] = blocks
    return out


def summarize(data, rows):
    check([r["i"] for r in data] == list(range(240)), "Wrong schedule order")
    disputed = [i for i, r in enumerate(rows) if 0 < votes(r["menus"], r["offer"]).bit_count() < N]
    strict = [i for i in disputed if rows[i]["margin"]]
    summary = {}
    for name, ids in (("all", range(len(rows))), ("disputed", disputed), ("strict", strict)):
        gold = [rows[i]["margin"] >= 0 for i in ids]
        summary[name] = {k: comparison([data[i][k] for i in ids], gold) for k in CHANNELS}
    by_split = {}
    for s in (48, 64, 80):
        ids = [i for i in disputed if data[i]["split"] == s]
        by_split[str(s)] = comparison([data[i]["shift"] for i in ids],
                                      [rows[i]["margin"] >= 0 for i in ids])
    summary["shift_time"] = by_split
    return summary


def run(write=False):
    report = summarize(records(), read("fresh.json")["cases"])
    hashes = source_hashes(HOME, ["fresh.json", "heldout.jsonl", "reserve.py", "score_reserve.py"])
    result = dict(hashes=hashes, report=report, threshold=FIVE)
    seal("heldout.json", result, write)
    for k, v in report["disputed"].items():
        print(k, v["n"], [v[p]["move"]["correct"] for p in ("first", "reserve")],
              v["reserve"]["move"]["wrong"], v["paired"])
    return result
