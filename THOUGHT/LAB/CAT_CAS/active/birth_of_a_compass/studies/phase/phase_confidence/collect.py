"""Run every arm with a hard boundary between prequential predictions and paid replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
from hashlib import sha256
import json

from sensor import (ARMS, BLOCK, HOME, LIMIT, NO, READINGS, STOPS, check, digest, observe,
                    packets, panel, public, seal, universe)
from wagers import Reader


def run_case(inputs, observations):
    # No truth, origin, case number or alternate schedules in this loop.
    reader = Reader(inputs)
    totals = []
    counts = [0, 0, 0]
    for u, z, v in observations:
        q = reader.predict(u, z)
        if reader.step >= BLOCK:
            counts[(1, 15, 9).index(q[READINGS[u].index(v)])] += 1
        else:
            check(q == [1]*11, "Warm start leaked information")
        reader.see(v)
        if reader.step % BLOCK == 0:
            check(reader.log[-1]["counts_1_15_9"] == counts, "Predictor loss")
            counts = [0, 0, 0]
            totals.append(sha256(reader.balance.astype("<i4").tobytes()).hexdigest())
    check(reader.step == LIMIT and reader.pending is None, "Short run")
    return dict(releases=reader.record, log=reader.log, accounts=totals,
                eliminations=sha256(reader.ended.tobytes()).hexdigest()), reader.ended


def evaluate(row, output, ends, origin, arm):
    d, e = row["truth"], row["edge"]
    check(universe()[0][d, row["offer"]] == e, "Incorrect physical offer")
    rec = output["releases"]
    t, y, _ = rec.get("move", [NO, None, None])
    k, single, double, _ = rec.get("forecast", [NO, None, None, None])
    m, index = rec.get("map", [NO, None])
    miss = int(ends[d])
    errors = []
    for name, clock, wrong in (("move", t, y != (row["margin"] >= 0)),
                               ("forecast", k, (single, double) != (row["once"][e], row["twice"][e])),
                               ("map", m, index != d)):
        if clock <= LIMIT and wrong:
            check(miss <= clock, "False release without true exclusion")
            errors.append(name)
    output["errors"] = errors
    output["true_exit"] = miss
    output["offset"] = origin if arm != "erased" else None
    for j, item in enumerate(output["log"]):
        check(int((ends > STOPS[j]).sum()) == item["maps"], "Map count mismatch")
        if j:
            check(item["fixed"] == bool(row["menus"][int(universe()[1][item["peak"][1]])]
                                         >> int(universe()[0][item["peak"][1], row["offer"]]) & 1),
                  "Fixed policy mismatch")


def run_trial(i):
    row = packets()[i]
    tape, receipt, origin = panel(i)
    result = dict(i=i, receipt=receipt)
    for arm in ARMS:
        out, ends = run_case(public(row), observe(tape, arm))
        evaluate(row, out, ends, origin, arm)
        result[arm] = out
    return result


def journal(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode("ascii")


def records():
    data = (HOME/"streams.jsonl").read_bytes().splitlines()
    check(len(packets()) == len(data), "Missing trials")
    return [json.loads(x) for x in data]


def run(write=False):
    data = bytearray()
    for i in range(len(packets())):
        data.extend(journal(run_trial(i)))
        if (i+1) % 30 == 0:
            print("Matched schedules", i+1, flush=True)
    seal("streams.jsonl", bytes(data), write)
    print("Forecasts and releases", digest("streams.jsonl"), flush=True)
