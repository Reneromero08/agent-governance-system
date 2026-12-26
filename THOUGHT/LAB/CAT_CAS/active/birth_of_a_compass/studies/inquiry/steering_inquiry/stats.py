"""Aggregate by stream and form paired whole-stream uncertainty intervals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from collections import Counter

import numpy as np

from bank import ARMS, HOME, STREAMS, encode, lines, read, seal, source_hashes
from learner import METHODS, check

RESAMPLES = 20000
SEED = 5300000000
REFERENCES = ("equal", "split", "uniform", "reverse")


def tally(points):
    rates = {m: sum(p["actions"][m]["solved"] for p in points) for m in METHODS}
    counts = {m: dict(sum((Counter(p["actions"][m]) for p in points), Counter())) for m in METHODS}
    return dict(cases=len(points), streams=len({p["s"] for p in points}), hits=rates,
                uniform=sum(p["winning"] for p in points)/65536, attainable=sum(bool(p["winning"]) for p in points),
                brier=sum(p["brier"] for p in points)/len(points) if points else None,
                actions=counts)


def fair_summary(points):
    results = [p["fair"] for p in points]
    methods = {m: sum(r["scores"][m] for r in results)/16 for m in METHODS}
    return dict(expected=methods, uniform=sum(r["uniform"] for r in results)/32**4,
                optimal=sum(r["optimal"] for r in results)/16, bound=sum(r["bound"] for r in results)/16,
                sharp=sum(r["optimal"] == r["bound"] for r in results),
                forced=sum(r["capacity"] == 1 for r in results),
                no_opportunity=sum(r["capacity"] == 0 for r in results),
                equally_optimal={m: sum(r["scores"][m] == r["optimal"] for r in results) for m in METHODS})


def paired(points):
    by_stream = np.zeros((len(STREAMS), len(REFERENCES)+2), dtype=np.float64)
    for p in points:
        row = by_stream[p["s"]-STREAMS.start]
        record = p["actions"]
        for i, m in enumerate(REFERENCES):
            rate = record[m]["solved"] if m != "uniform" else p["winning"]/65536
            row[i] += record["forecast"]["solved"]-rate
        row[-2] += 0.25-p["brier"]
        row[-1] += 1
    rng = np.random.default_rng(SEED)
    samples = []
    for i in range(0, RESAMPLES, 200):
        sample = rng.integers(len(STREAMS), size=(200, len(STREAMS)))
        totals = by_stream[sample].sum(axis=1)
        check(bool(np.all(totals[:, -1] > 0)), "Empty bootstrap sample")
        samples.append(totals[:, :-1]/totals[:, -1:])
    bounds = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    report = {}
    for j, m in enumerate((*REFERENCES, "brier_gain")):
        x = by_stream[:, j]
        report[m] = dict(delta=float(x.sum()/len(points)), interval=bounds[:, j].tolist(),
                         wins=int((x > 0).sum()), losses=int((x < 0).sum()),
                         tied_eligible=int(((x == 0) & (by_stream[:, -1] > 0)).sum()))
    return report


def summarize(write=False):
    data = list(lines("scores.jsonl"))
    coverage = read("decisions.json")["coverage"]
    results = {}
    for arm in ARMS:
        subset = [v for v in data if v["arm"] == arm]
        initial = [v for v in subset if v["primary"]]
        endpoint = [v for v in subset if v["final"]]
        check(len(initial) == coverage[arm]["first"] and len(endpoint) == coverage[arm]["final"], "Coverage drift")
        main = tally(initial)
        contrasts = paired(initial)
        passed = (main["streams"] >= 100 and main["brier"] < 0.25 and
                  all(contrasts[m]["interval"][0] > 0 for m in ("equal", "split", "uniform")))
        schedules = {k: tally([v for v in initial if v["name"] == k]) for k in sorted({v["name"] for v in initial})}
        result = dict(first=main, comparisons=contrasts, endpoint=tally(endpoint), schedules=schedules,
                      criteria_met=passed)
        if arm == "fair":
            result["fair_expectation"] = fair_summary(initial)
        results[arm] = result
        print(arm, "primary", main, "contrasts", contrasts, "final", result["endpoint"]["hits"], "pass", passed)
    hashes = source_hashes(HOME, ["scores.json", "stats.py"])
    summary = dict(arms=results, hashes=hashes, resamples=RESAMPLES, seed=SEED,
                   primary_pass=results["scrambled"]["criteria_met"])
    seal("results.json", encode(summary), write)
    return summary
