"""Evaluate both decisions and transferred forecast families on untouched cases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from collections import Counter

from origin_source import HOME, PANEL, check, digest, read, rows, seal, source_hashes
from trials_origin import labels
from partial_observer import Q
from score_origin import fees

PIN = "16f10b128afecf6cad3456beba672f62effdd0960aa9e0656217071027018a4f"
MODELS = ("R", "C", "I")
DECISIONS = (*MODELS, "?")


def gain(weights, truth, brier):
    # Conditional forecasts share two orthogonal deviations from the
    # marginal. Counts carry coefficient w_R+w_C, arrangement carries w_R.
    r, c, _ = weights
    h = r+c
    kc = 2*Q*h*(truth != "I")-h*h
    ka = 2*Q*r*(truth == "R")-r*r
    return kc*sum(brier["count"])+ka*sum(brier["arrangement"])


def evaluate(model, case, data, brier):
    tally = Counter(v["answer"] for v in data)
    result = dict(answers={k: tally[k] for k in DECISIONS}, fees=fees([v["bits"] for v in data]))
    n = 2*Q**2*brier["unit"]*len(data)
    hard = {key: [Q*int(k == key) for k in MODELS] for key in DECISIONS}
    result["decision_gain"] = round(sum(gain(hard[v["answer"]], case, brier) for v in data)/n, 12)
    if model == "three":
        result["mixture_gain"] = round(sum(gain(v["weights"], case, brier) for v in data)/n, 12)
    return result


def run(write=False):
    check(digest("partial_lock.json") == PIN, "New paths lock")
    inputs = read("partial_lock.json")["hashes"]
    check(source_hashes(HOME, inputs) == inputs, "Partial lock inputs")
    paths = rows("new_paths.jsonl")
    cases = {k: {c: [] for c in MODELS} for k in ("two", "three")}
    check([(row["panel"], row["slot"]) for row in paths] ==
          [(p, s) for p in range(PANEL, 2*PANEL) for s in range(44)], "Fresh panels")
    for row in paths:
        order = labels(row["panel"], row["slot"])[1]
        for case, pair in zip(order, row["paths"], strict=True):
            for name, v in pair.items():
                check(1 <= v["time"] <= 40 and v["bits"] == v["time"]*264 and
                      v["answer"] in DECISIONS, "New decision record")
                if name == "three":
                    check(min(v["weights"]) >= 0 and sum(v["weights"]) == Q, "Bad message")
                cases[name]["C" if case == "perm" else case].append(v)
    brier = read("transfer.json")
    result = dict(hashes=source_hashes(HOME, ["partial_lock.json", "score_partial.py", "transfer.json"]))
    for name, logs in cases.items():
        result[name] = {k: evaluate(name, k, data, brier) for k, data in logs.items()}
    seal("partial_scores.json", result, write)
    return result
