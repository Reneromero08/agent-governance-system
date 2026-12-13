"""Compare locked decisions and centered forecasts on whole fresh streams.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations
import json

import numpy as np

from bank import model
from branching import HOME, TEST, encode, journal, read, require, seal, source_hashes
from matched import UNIT
from ranking import TARGETS, FIXED, center, cost, given, predict, visible

MODES = ("learned", "pooled", "rotated")
N = range(16)


def choose(view, fit):
    """Inputs are exactly the public menu and the frozen training fit."""
    picks = {p: given(view, p) for p in FIXED}
    predictions = {}
    for g in TARGETS:
        predictions[g] = {}
        for mode in MODES:
            name = g+"_"+mode
            picks[name], predictions[g][mode] = predict(view, fit, g, mode)
    return picks, predictions


def cells(split):
    keys = read(split+"_paths.json")["hashes"]
    require(source_hashes(HOME, keys) == keys, "Paths changed")
    return list(map(json.loads, (HOME/(split+"_cells.jsonl")).read_bytes().splitlines()))


def mean(values):
    a = list(values)
    return sum(a)/len(a)


def mse(c, goal, true, forecasts):
    ys = [x/16 for x in center(true)]
    guesses = dict(zero=[0]*16, **forecasts)
    if goal == "blind":
        m = [F(path[0].bit_count(), c["n"] or 1) for path in c["aliases"]]
        guesses["halving"] = [x/(16*2**(c["d"]-1)) for x in center(m)]
    return {label: mean((p-y)**2 for p, y in zip(vec, ys, strict=True)) for label, vec in guesses.items()}


def summarize(c, choice, predictions):
    values, errors = {}, {}
    for g in TARGETS:
        values[g] = [cost(c, g, j) for j in N]
        errors[g] = mse(c, g, values[g], predictions[g])
        choice[g+"_oracle"] = min(N, key=lambda j: (values[g][j], (j-c["q"]) % 16))
    raw = {}
    for label, j in choice.items():
        scores = c["scores"][j]
        diffs = [a != b for arm, ref in zip(c["later"][j], c["later"][c["challenge"]], strict=True)
                 for a, b in zip(arm, ref, strict=True)]
        raw[label] = dict(blind=values["blind"][j], error=values["error"][j],
                          brier=F(sum(v[0] for v in scores), UNIT),
                          uses=[v[2] for v in scores], earliest=[int(v[3] == c["d"]) for v in scores],
                          delay=scores[0][3]-c["d"], changes=sum(diffs), different=int(j != c["challenge"]))
    return dict(s=c["s"], t=c["t"], d=c["d"], picks=choice, raw=raw, mse=errors)


def aggregate(sample):
    policies = {}
    for k in sample[0]["raw"]:
        rows = [m["raw"][k] for m in sample]
        info = {f: float(mean(r[f] for r in rows)) for f in ("blind", "error", "brier")}
        for f in ("uses", "earliest"):
            info[f] = [sum(v) for v in zip(*(r[f] for r in rows), strict=True)]
        info.update({f: sum(r[f] for r in rows) for f in ("delay", "changes", "different")})
        policies[k] = info
    predicted = {g: {k: float(mean(m["mse"][g][k] for m in sample))
                     for k in sample[0]["mse"][g]} for g in TARGETS}
    return dict(n=len(sample), metrics=policies, mse=predicted)


def contrast(sample, draws, delta):
    by_s, by_t = defaultdict(list), defaultdict(list)
    for m in sample:
        z = delta(m)
        by_s[m["s"]].append(z)
        by_t[m["t"]].append(z)
    paired = [mean(by_s[s]) for s in sorted(by_s)]
    thresholds = {str(t): float(mean(v)) for t, v in by_t.items()}
    wins = sum(a < 0 for a in paired)
    losses = sum(a > 0 for a in paired)
    values = np.array([float(a) for a in paired])
    interval = np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()
    return dict(delta=float(mean(paired)), interval=interval, wins=wins, losses=losses,
                ties=len(paired)-wins-losses, thresholds=thresholds,
                passed=mean(paired)<0 and wins>losses and sum(v<0 for v in thresholds.values())>=2)


def compare(rows, fit):
    ids = set(r["s"] for r in rows)
    size = len(ids)
    require(size == read("test_paths.json")["streams"] and
            {(r["s"], r["t"], r["d"]) for r in rows} ==
            {(s, t, d) for s in ids for t in TEST for d in (1, 2, 3)}
            and len(rows) == size*9, "Unmatched test")
    available = size >= 48 and read("train_paths.json")["streams"] >= 48
    later = [r for r in rows if r["d"] > 1]
    draws = np.random.default_rng(4000000000).integers(size, size=(20000, size))
    decisions = {}
    for g in TARGETS:
        winner = fit["targets"][g]["best"]
        learned = g+"_learned"
        contrasts = {}
        for alt in (*FIXED, g+"_pooled", g+"_rotated"):
            contrasts[alt] = contrast(rows, draws, lambda m: m["raw"][learned][g]-m["raw"][alt][g])
        prediction = {}
        for alt in later[0]["mse"][g]:
            if alt != "learned":
                prediction[alt] = contrast(later, draws, lambda m: m["mse"][g]["learned"]-m["mse"][g][alt])
        # The preregistered prediction criterion concerns pooled MSE only.
        good = available and all(prediction[k]["delta"] < 0 for k in ("zero", "pooled"))
        useful = available and all(contrasts[k]["passed"] for k in (winner, g+"_pooled", g+"_rotated"))
        decisions[g] = dict(baseline=winner, control=contrasts, prediction=prediction,
                            predicts=good, improves=useful, joint=good and useful)
    groups = {"all": aggregate(rows), "later": aggregate(later)}
    for label, indices in (("t", TEST), ("d", (1, 2, 3))):
        groups.update({label+str(i): aggregate([m for m in rows if m[label]==i]) for i in indices})
    return decisions, groups


def equal_counts(data):
    cases, pairs, changed, reversals = 0, 0, 0, 0
    example = None
    for c in data:
        if c["d"] == 1:
            continue
        unequal = False
        for j, k in combinations(N, 2):
            first, other = c["aliases"][j], c["aliases"][k]
            if first[0].bit_count() != other[0].bit_count():
                continue
            pairs += 1
            steps = c["d"]
            if first[steps-1].bit_count() != other[steps-1].bit_count():
                unequal, changed = True, changed+1
                reversals += first[0] == other[0]
                if example is None or (not example["same_subset"] and first[0] == other[0]):
                    example = dict(s=c["s"], t=c["t"], d=steps, i=c["i"], n=c["n"], first=[j, k],
                                   same_subset=first[0] == other[0],
                                   paths=[[v]+[int(u, 16) for u in c["later"][v][0][:steps-1]] for v in (j, k)],
                                   survivors=[[mask.bit_count() for mask in a[:steps]] for a in (first, other)])
        cases += unequal
    return dict(tied_pairs=pairs, different_counts=changed, cases=cases,
                same_first_subset_changes=reversals, example=example,
                rival_counts=dict(sorted(Counter(x["n"] for x in data).items())))


def score(write=False):
    fit, data = model(), cells("test")
    # Make every choice on the restricted menu before scoring any.
    locked = [choose(visible(c), fit) for c in data]
    decisions = [dict(s=c["s"], t=c["t"], d=c["d"], picks=p)
                 for c, (p, _) in zip(data, locked, strict=True)]
    seal(HOME/"choices.jsonl", journal(decisions), write)
    rows = [summarize(c, dict(p), v) for c, (p, v) in zip(data, locked, strict=True)]
    criteria, groups = compare(rows, fit)
    result = dict(criteria=criteria, groups=groups, geometry=equal_counts(data),
                  field_order=["return", "shift", "face", "shuffle"],
                  hashes=source_hashes(HOME, ["assess.py", "choices.jsonl", "tape.json",
                                       "train_paths.json", "test_paths.json", "fit.json"]))
    seal(HOME/"results.json", encode(result), write)
    for g in TARGETS:
        dec = criteria[g]
        print(g, "prediction", dec["predicts"], "control", dec["improves"], dec["control"][dec["baseline"]])
    print("Tied counts", result["geometry"])
    return result
