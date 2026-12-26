"""Price matched total sensor budgets and count paired event differences.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from fractions import Fraction as F

import numpy as np

from validation_source import COMPASS, HOME, check, digest, rows, seal, source_hashes, verify
from freeze_teams import EVENTS, FLEET, SIZES, shape
from learner_repair import Q
from phase_code import alphabet
from score_transfer import coordinates
from score_validation import DEN0, G, TARIFF, paired

LOCK = "4d64b1dda65e238815a3b50ab87416a44d49aa0bc72b5a92bf7f9ec264e9f191"
POLICIES = ("equal", "alone", "shared", "mixture", "stale", "stale_mix", "extra")


def logs():
    check(digest("fleet_lock.json") == LOCK, "Unlocked fleet")
    g = verify()
    g.record(COMPASS/HOME.name/"fleet_lock.json", LOCK)
    g.verify()
    data = rows("fleet.jsonl")
    check([a["panel"] for a in data] == [1500000+j for j in FLEET], "Device inventory")
    return data


def team_values(fleet):
    frames = [coordinates(a, True) for a in fleet]
    failed = [a["panel"] for a, t in zip(fleet, frames) if t is None or "forecasts" not in a]
    check(not failed, "Invalid calibration or missing forecasts "+str(failed))
    dictionary, ids = alphabet()
    lookup = {tuple(w): int(i) for w, i in zip(dictionary, ids)}
    outcomes = {}
    for e in EVENTS:
        code = fleet[0]["codes"][e]
        truth_codes = set()
        for j, (device, t) in enumerate(zip(fleet, frames)):
            word = shape(e, j)
            truth_codes.add(lookup[tuple(np.array(device["frame"]).T @ t.T @ word)])
            y = word*Q
            best = int(y @ G @ y)
            row = device["forecasts"][e]

            def gain(v):
                w = t @ np.array(v, dtype=np.int64)
                check(max(abs(w)) <= Q, "Forecast outside cube")
                return best-int((y-w) @ G @ (y-w))

            for k in SIZES:
                if j >= k:
                    continue
                m = 32+256//k
                if j == 0:
                    outcomes[k, e] = dict(panel=e, best=0, readings=0, correct=code in truth_codes,
                                          scores={label: [] for label in POLICIES})
                block = outcomes[k, e]
                block["best"] += best
                block["readings"] += m
                for name in POLICIES:
                    if name in ("equal", "extra"):
                        v = row["local"][str(m+int(name == "extra"))]
                    else:
                        v = row[name if j else "alone"]
                    block["scores"][name].append(gain(v))
        check(len(truth_codes) == 1, "Inconsistent hidden orbit")
    return outcomes


def summary(k, events):
    n = len(events)
    check(all(e["readings"] == k*32+256 for e in events), "Unmatched budget")
    ideal = sum(e["best"] for e in events)
    methods = {}
    for arm in POLICIES:
        totals = [sum(e["scores"][arm]) for e in events]
        differences = [64*F(t-sum(e["scores"]["equal"]), k) for t, e in zip(totals, events)]
        by_code = {}
        for flag in (True, False):
            pairs = [(t, e) for t, e in zip(totals, events) if e["correct"] == flag]
            if pairs:
                by_code["right" if flag else "wrong"] = dict(
                    events=len(pairs), recovery=round(sum(t for t, _ in pairs) /
                                                       sum(e["best"] for _, e in pairs), 9),
                    losses=sum(t < sum(e["scores"]["equal"]) for t, e in pairs))
        methods[arm] = dict(gain=str(F(sum(totals), n*k*DEN0)),
                            recovered=round(sum(totals)/ideal, 9),
                            hurt=sum(x < 0 for e in events for x in e["scores"][arm]),
                            paired_equal=paired(differences, events), by_source=by_code)
    return dict(events=n, readers=k, total_trials=k*32+256,
                sensor_bits=132*(k*32+256), extra_control_bits=132*k,
                initial_setup=k*TARIFF, unicast_bits=7*(k-1), broadcast_bits=7,
                ideal=str(F(ideal, n*k*DEN0)), arms=methods)


def run(write=False):
    fleet = logs()
    data = team_values(fleet)
    out = dict(hashes=source_hashes(HOME, ["score_teams.py", "fleet_lock.json"]),
               scores={str(k): summary(k, [data[k, e] for e in EVENTS]) for k in SIZES},
               correct=sum(data[32, e]["correct"] for e in EVENTS))
    seal("teams.json", out, write)
    print("Team results", digest("teams.json"), flush=True)
    return out
