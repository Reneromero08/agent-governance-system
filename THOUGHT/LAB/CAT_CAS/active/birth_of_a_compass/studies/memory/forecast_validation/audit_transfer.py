"""Reprice the messages in physical coordinates without the reader's learned cycle.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from functools import cache
from hashlib import sha256

import numpy as np

from validation_source import HOME, check, digest, rows, seal, source_hashes
from audit_clock import clock, orient, physical_words, symmetries
from audit_validation import validate
from freeze_teams import raw_data
from freeze_transfer import biases, draw
from learner_repair import Q
from score_validation import tag


@cache
def reference():
    a, _, _ = clock()
    grid, ids = physical_words()
    check(np.array_equal(-grid, grid[::-1]), "Sign convention")
    # Work directly with all 2048 responses, in physical coordinates.
    conditional = a.astype(float)
    increments = conditional[:, 1:] @ grid.astype(float).T
    log = np.log((conditional[:, :1]+increments)/conditional[:, :1])
    return grid.astype(float), ids, log


def inspect(panel, action, data, checkpoints):
    grid, _, table = reference()
    sign, z = orient(panel, action, data)
    result = {}
    v = np.zeros(len(grid))
    prev = 0
    for n in sorted(set(checkpoints)):
        for j in range(prev, n, 64):
            v += np.add.reduce(table[z[j:min(j+64, n)]], axis=0)
        result[n] = (v if sign > 0 else v[::-1]).copy()
        prev = n
    return result


def check_code(logs, code):
    _, ids, _ = reference()
    weights = np.exp(logs-max(logs))
    mass = [weights[ids == j].sum() for j in range(71)]
    check(code == mass.index(max(mass)), "Source selected a different class")


def check_forecast(logs, transform, v, code=None, mixed=False):
    grid, ids, _ = reference()
    mask = np.ones(len(grid), dtype=bool) if code is None else ids == code
    if mixed:
        weights = np.exp(logs-logs.max())*(1.0+mask*(len(ids)/mask.sum()))
    else:
        weights = np.zeros(len(grid))
        weights[mask] = np.exp(logs[mask]-logs[mask].max())
    estimate = np.rint(np.average(grid, weights=weights, axis=0)*Q)
    check(np.array_equal(estimate, transform @ v), "Unpooled posterior")


def pairs():
    calls = packets = 0
    for row in rows("packets.jsonl"):
        a, b = biases(row["pair"])
        for label, word in (("source", a), ("target", b)):
            dev = row[label]
            p, s = dev["panel"], dev["action"]
            policy = tag(p)[0]
            data = draw(p, s, word, 2048 if label == "source" else 2304)
            check(sha256(data.tobytes()).hexdigest() == dev["tape"]["measured"], "Path drift")
            if label == "source":
                scores = inspect(p, s, data, [256, 2048])
                for n, code in zip([256, 2048], row["codes"], strict=True):
                    check_code(scores[n], code)
                    packets += 1
                continue
            budgets = [u for r in row["forecasts"] for u in (r["m"], r["n"]+r["m"])]
            scores = inspect(p, s, data, budgets)
            for r in row["forecasts"]:
                k, m = int(r["n"] == 2048), r["m"]
                check_forecast(scores[m], policy, r["weights"]["local"])
                check_forecast(scores[m+r["n"]], policy, r["weights"]["total"])
                for key, code in (("source", row["codes"][k]), ("stale", row["stale"][k])):
                    check_forecast(scores[m], policy, r["weights"][key], code)
                    check_forecast(scores[m], policy, r["weights"][key+"_mix"], code, True)
                calls += 6
    return dict(packets=packets, forecasts=calls)


def teams():
    fleet = rows("fleet.jsonl")
    messages = fleet[0]["codes"]
    calls = 0
    for j, dev in enumerate(fleet):
        p, s = dev["panel"], dev["action"]
        policy = tag(p)[0]
        for e, r in enumerate(dev["forecasts"]):
            n = 32 if j else 288
            data = raw_data(e, j, s)
            scores = inspect(p, s, data, [n]+list(map(int, r["local"])))
            for key, v in r["local"].items():
                check_forecast(scores[int(key)], policy, v)
                calls += 1
            check_forecast(scores[n], policy, r["alone"])
            calls += 1
            if j == 0:
                check_code(scores[n], messages[e])
                continue
            for case, mix, code in (("shared", "mixture", messages[e]),
                                    ("stale", "stale_mix", messages[(e+1) % 256])):
                check_forecast(scores[n], policy, r[case], code)
                check_forecast(scores[n], policy, r[mix], code, True)
                calls += 2
    return dict(packets=len(messages), forecasts=calls)


def run(write=False):
    files = ["teams.json", "audit_clock.py", "audit_validation.py", "audit_transfer.py"]
    data = dict(hashes=source_hashes(HOME, files), symmetries=symmetries(), validation=validate())
    print("Checked full-response wagers", flush=True)
    data.update(pairs=pairs())
    print("Checked anonymous pairs", flush=True)
    data.update(teams=teams())
    seal("audit.json", data, write)
    print("Audit", digest("audit.json"), flush=True)
    return data
