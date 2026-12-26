"""Score already committed anonymous links and applications against private names.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from collections import Counter
from itertools import combinations

import numpy as np

from order_source import (HOME, CHARTS, SETTINGS, SIZES, TASKS, check, digest,
                          read, rows, seal, source_hashes)
from private_panel import names

PIN = "cacd2bc2ef7ab65b09a1fa05ad800d4311192c0bdae29170402f9ca4dbcda89e"
PAIRS = list(combinations(range(22), 2))


def truth(permutation):
    at = np.argsort(permutation).tolist()
    distance = [min((at[i]-at[j]) % 22, (at[j]-at[i]) % 22) for i, j in PAIRS]
    lags = [[k for k, d in enumerate(distance) if d == j] for j in range(1, 12)]
    fragments = [range(5), range(5, 12), range(12, 22)]
    other = [t for t, (i, j) in enumerate(PAIRS)
             if any(at[i] in z and at[j] in z and
                    abs(at[i]-at[j]) in (1, len(z)-1) for z in fragments)]
    check(len(other) == 22 and sorted(map(len, lags)) == [11]+[22]*10, "Ground truth")
    return lags, other


def validate(m, k, prediction, links):
    # Recompute endpoint removal by matrix operations on exact int64s.
    x = np.array(m["raw"], dtype=np.int64)
    if k < 4:
        x = m["n"]*np.asarray(m["cross"][k], dtype=np.int64)-m["sums"][k]*x
    matrix = np.zeros((22, 22), dtype=np.int64)
    matrix[np.triu_indices(22, 1)] = x
    y = matrix+matrix.T
    totals = y.sum(axis=1)
    score = (20*y-totals[:, None]-totals)[np.triu_indices(22, 1)]
    rank = np.argsort(-score)
    gaps = -np.diff(score[rank])
    splits = np.where(gaps == gaps.max())[0]+1
    expected = sorted(rank[:splits[0]].tolist()) if len(splits) == 1 else None
    check(prediction == dict(edges=expected, gap=int(gaps.max())), "Independent split")
    if links is None:
        return None
    other = sorted(set(range(231))-set(links))
    return int(min(score[links])-max(score[other]))


def components(edges):
    if edges is None:
        return None
    groups = [{i} for i in range(22)]
    counts = Counter()
    for idx in edges:
        a, b = PAIRS[idx]
        counts.update([a, b])
        active = [z for z in groups if a in z or b in z]
        groups = [z for z in groups if z not in active]+[set.union(*active)]
    if any(counts[i] != 2 for i in range(22)):
        return None
    return sorted(map(len, groups))


def review(record, inputs, totals):
    setting, chart = record["setting"], record["chart"]
    lags, broken = truth(names(setting, chart))
    all_labels = (lags[2], lags[1], broken, None, None)
    totals["charts"] += 1
    for k, key in enumerate(TASKS):
        labels, item = all_labels[k], record["tasks"][key]
        decisions = item["halves"]
        scores = [validate(m, k, d, labels) for m, d in zip(inputs, decisions, strict=True)]
        first, second = [d["edges"] for d in decisions]
        edges = item["edges"]
        check(edges == (first if first == second else None), "Release agreement")
        shape = components(edges)
        check(item["components"] == shape, "Components")
        if edges is None:
            outcome = "abstain"
        else:
            outcome = "exact" if labels is not None and edges == labels else "wrong"
        totals[key+"_"+outcome] += 1
        if labels is not None:
            totals[key+"_separated_halves"] += sum(s > 0 for s in scores)
        if key == "broken" and shape and len(set(shape)) > 1:
            totals["irregular_rejected"] += 1
    got = record["clock"]
    if got is not None:
        t = got["targets"]
        check(len(t) == 11 and t[2] == record["tasks"]["three"]["edges"] and
              truth(got["order"])[0] == t, "Cycle decoder")
        totals["all_lags"] += int(t == lags)
        totals["lag_one"] += int(t[0] == lags[0])
        totals["naive_one"] += int(t[2] == lags[0])
        totals["matched_pairs"] += sum(len(set(u)&set(v)) for u, v in zip(t, lags))
        totals["wrong_clock"] += int(t != lags)
    weave = record["family"]
    if weave is not None:
        check(len(weave) == len(set(map(tuple, weave))) == 22, "Lift count")
        check(not set.intersection(*map(set, weave)), "Fixed edge")
        possible = Counter(i for graph in weave for i in graph)
        check(len(possible) == 121 and set(possible.values()) == {4}, "Uniform bridge")
        totals["includes_true_one"] += int(lags[0] in weave)


def run(write=False):
    check(digest("prediction_lock.json") == PIN, "Prediction lock")
    deps = read("prediction_lock.json")["hashes"]
    check(source_hashes(HOME, deps) == deps, "Changed predictions")
    panels, pred = rows("moments.jsonl"), rows("predictions.jsonl")
    summary, by_setting = [], []
    for j, size in enumerate(SIZES):
        all_cases = Counter()
        for s in range(len(SETTINGS)):
            out = Counter()
            for c in range(CHARTS):
                i = s*CHARTS+c
                r = pred[i*len(SIZES)+j]
                check((r["setting"], r["chart"], r["size"]) == (s, c, size), "Panel key")
                review(r, [p["levels"][j] for p in panels[2*i:2*i+2]], out)
            by_setting.append(dict(size=size, setting=s, counts=dict(out)))
            all_cases.update(out)
        summary.append(dict(size=size, counts=dict(all_cases)))
    results = dict(hashes=source_hashes(HOME, ["prediction_lock.json", "score_order.py"]),
                   totals=summary, settings=by_setting)
    seal("score.json", results, write)
    for row in summary:
        a = Counter(row["counts"])
        print(row["size"], [(k, a[k+"_exact"], a[k+"_wrong"]) for k in TASKS],
              "all lags", a["all_lags"], "true family", a["includes_true_one"])
    return results
