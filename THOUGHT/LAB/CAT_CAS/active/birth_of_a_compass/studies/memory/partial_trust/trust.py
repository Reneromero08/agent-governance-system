"""Compare partial trust against the previous update without announcing the changes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B trust.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256

from surfaces import (ARMS, IDS, HERE, WARM, PRIMARY, TAPE, buyer, digest, encode, journal,
                      load, plan, require, seal, view)
from beliefs import BASE, translations, vote, update
from tracker import MODES, reference, forecast, initialize, learn
from scoring import comparisons, events, score, summarize

RESULT, PATHS = HERE / "results.json", HERE / "forecasts.jsonl"


def sources():
    return {n: digest(HERE / n) for n in ("tape.json", "tracker.py", "scoring.py", "trust.py")}


def windows(arm, i, p):
    if arm == "stable":
        return [arm]
    if i < p["start"]:
        return []
    if arm in ("replace", "shuffle"):
        return [arm if i < p["back"] else arm+"_return"]
    if arm == "step":
        return ["step_late" if i >= p["back"] else "step_early"]
    return [arm]+["primary"]*(arm in PRIMARY)+[arm+"_last"]*(i >= 80)


def device(row, rules, ref, weights, p, counters):
    # Only the common public view and the buyer's own past enter its forecast.
    # Cache identical beliefs across simulated arms at this single device.
    @cache
    def prior(m, w):
        return forecast(m, w, rules, ref)

    @cache
    def advance(m, decision, j, y):
        return learn(m, decision, rules, ref, j, y)

    @cache
    def grade(pred, truth):
        return score(pred, truth, rules[ref])

    predictions = {key: prior(key[1], w) for key, w in weights.items()}
    paired = []
    for arm in ARMS:
        word = row["truth"][arm]
        j = row["mapped" if arm == "shuffle" else "q"]
        n = buyer(row, word)(j)
        y = vote(n)
        counters["purchases"] += 1
        if arm in ("replace", "shuffle"):
            paired.append((rules[p["a"]] >> j & 1, y))
        if row["i"] >= p["start"] and arm in (*PRIMARY, "fourteen", "step", "shuffle"):
            if arm != "shuffle" or row["i"] < p["back"]:
                counters[arm+"_incidental"] += word in rules
        for m in MODES:
            key = arm, m
            before = predictions[key]
            c, low = grade(before.prediction, word)
            weights[key] = post = advance(m, before, j, y)
            high = len(post) >= 96 and 5*post[p["b"]] >= 4*sum(post)
            yield arm, m, c, low, high, j, n
    require(paired[0] == paired[1], "Reference audit outcomes differ")
    if row["i"] < p["start"]:
        require(all(weights[arm, m] == weights["stable", m] for arm in ARMS for m in MODES),
                "Future change leaked")
    if p["start"] <= row["i"] < p["back"]:
        counters["paired_sensors"] += 1
        counters["distinct_sites"] += row["q"] != row["mapped"]
        if ref == p["a"]:
            require(weights["replace", "rate"] == weights["shuffle", "rate"],
                    "Identical hit sequences gave different scalar estimates")
            counters["paired_learned"] += 1


def replay(write=False):
    hashes, rows = sources(), iter(load())
    totals = defaultdict(lambda: defaultdict(Counter))
    traces, plans, counters = defaultdict(dict), {}, Counter()
    path, streams = [], []
    for s in IDS:
        p = plans[s] = plan(s)
        warm = BASE
        scores = {k: {m: Counter() for m in MODES} for k in ("primary", "replace")}
        for i in range(96):
            row = next(rows)
            require((row["s"], row["i"]) == (s, i), "Unexpected order")
            rules = translations(view(row))
            if i < WARM:
                j = row["q"]
                n = buyer(row, row["truth"]["stable"])(j)
                warm = update(warm, rules, j, vote(n))
                counters["warmup"] += 1
                if i == WARM-1:
                    ref = reference(warm)
                    counters["reference_hits"] += ref == p["a"]
                    weights = {(a, m): initialize(m, warm) for a in ARMS for m in MODES}
                continue
            entry = dict(s=s, i=i, anchor=ref, arms={})
            for arm, m, c, low, high, j, n in device(row, rules, ref, weights, p, counters):
                if arm in ("two", "replace", "shuffle"):
                    traces[s, arm, m, "low"][i] = low
                    traces[s, arm, m, "acquired"][i] = high
                for group in windows(arm, i, p):
                    totals[group][m].update(c)
                    if group in scores:
                        scores[group][m].update({k: c[k] for k in ("brier", "mse", "devices")})
                if m == "partial":
                    entry["arms"][arm] = [j, n, c["actual"], c["estimated"], c["brier"], int(high)]
            path.append(entry)
        streams.append(dict(s=s, plan=p, anchor=ref, **scores))
        if (s+1) % 8 == 0:
            print(s+1-IDS.start, "streams", flush=True)
    require(next(rows, None) is None, "Unaccounted rows")
    timing = events(traces, plans, ("partial", "current", "decoy", "rate"))
    raw = journal(path)
    result = dict(hashes=hashes, counts=counters, forecasts=sha256(raw).hexdigest(),
                  scores={g: {m: summarize(c) for m, c in t.items()} for g, t in totals.items()},
                  timing=timing, streams=streams, **comparisons(streams, MODES, timing))
    require(hashes == sources(), "Source drift")
    seal(PATHS, raw, write)
    seal(RESULT, encode(result), write)
    print("Primary", result["primary_passed"], "replacement", result["replacement_passed"],
          {k: v["brier"] for k, v in result["scores"]["primary"].items()}, counters, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
