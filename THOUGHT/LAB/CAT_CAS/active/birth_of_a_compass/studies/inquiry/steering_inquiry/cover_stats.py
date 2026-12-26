"""Evaluate the separate follow-up criteria using whole-stream paired resampling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
import numpy as np

from bank import ARMS, HOME, encode, lines, seal, source_hashes
from cover_score import POLICIES
from fresh import IDS
from learner import check

SEED = 5500000000
GROUPS = ("original", "new")
METRICS = (*POLICIES, "uniform", "optimal")


def values(point, conditional):
    if conditional:
        return [point["fair"]["scores"][m]/16 for m in POLICIES]+[
            point["fair"]["uniform"]/32**4, point["fair"]["optimal"]/16]
    return [point["actions"][m]["solved"] for m in POLICIES]+[
        point["winning"]/16**4, int(point["winning"] != 0)]


def describe(points, conditional=False):
    streams = np.zeros((len(IDS), len(METRICS)+1))
    for point in points:
        streams[point["s"]-IDS.start] += [*values(point, conditional), 1]
    sample = np.random.default_rng(SEED)
    draws = []
    for i in range(100):
        indices = sample.integers(len(IDS), size=(200, len(IDS)))
        stats = streams[indices].sum(axis=1)
        check(bool(np.all(stats[:, -1] > 0)), "Empty resample")
        draws.append(stats[:, :-1]/stats[:, -1:])
    draws = np.concatenate(draws)
    totals = streams.sum(axis=0)
    hits = dict(zip(METRICS, totals[:-1].tolist(), strict=True))
    size = len(points)
    pairs = {}
    for method in ("cover", "switch"):
        differences = {}
        for m in METRICS:
            if m == method:
                continue
            a, b = METRICS.index(method), METRICS.index(m)
            d = streams[:, a]-streams[:, b]
            interval = np.quantile(draws[:, a]-draws[:, b], [0.025, 0.975])
            differences[m] = dict(delta=(hits[method]-hits[m])/size, interval=interval.tolist(),
                                  wins=int((d > 0).sum()), losses=int((d < 0).sum()))
        pairs[method] = differences
    selected = dict(cases=size, streams=int((streams[:, -1] > 0).sum()), repairs=hits,
                    chose_forecast=sum(x["mode"] == "forecast" for x in points), contrasts=pairs)
    if conditional:
        selected["exact"] = sum(x["fair"]["scores"]["cover"] == x["fair"]["optimal"] for x in points)
        selected["exceptions"] = [dict(s=x["s"], name=x["name"], gap=x["gap"], missed=x["fair"]["missed"])
                                  for x in points if x["fair"]["missed"]]
    else:
        selected["costs"] = {m: sum(x["actions"][m]["cost"] for x in points) for m in POLICIES}
    return selected


def report(write=False):
    scores = list(lines("cover_scores.jsonl"))
    groups = {}
    for group in GROUPS:
        subgroup = [r for r in scores if r["group"] == group]
        results = {arm: describe([r for r in subgroup if r["arm"] == arm]) for arm in ARMS}
        fair = describe([r for r in subgroup if r["arm"] == "fair"], True)
        contrast = fair["contrasts"]["cover"]
        geometry = (fair["streams"] >= 100 and -contrast["optimal"]["delta"] <= 0.01 and
                    all(contrast[m]["interval"][0] > 0 for m in ("equal", "uniform")))
        practical = all(results["scrambled"]["contrasts"]["cover"][m]["interval"][0] > 0
                        for m in ("equal", "forecast", "split", "uniform"))
        groups[group] = dict(actual=results, conditional=fair, geometry=geometry, scrambled=practical)
        print(group, "geometry", geometry, "scrambled", practical, "fair", fair["streams"],
              fair["cases"], fair["repairs"], fair["exact"])
        for arm in ARMS:
            arm_data = results[arm]
            print(arm, arm_data["cases"], arm_data["repairs"], "forecast chosen", arm_data["chose_forecast"])
    hashes = source_hashes(HOME, ["cover_stats.py", "cover_scores.json"])
    result = dict(hashes=hashes, groups=groups, seed=SEED, samples=20000,
                  fair_pass=all(g["geometry"] for g in groups.values()),
                  scrambled_pass=all(g["scrambled"] for g in groups.values()))
    seal("cover_results.json", encode(result), write)
    return result
