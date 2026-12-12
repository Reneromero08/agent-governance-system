"""Read-only replay of the sealed Partial Trust journal at 4bfc93e7.

FRAME: calibration. Run from THOUGHT/LAB with
python3 -B -m CAT_CAS.tools.replay_partial_trust
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from CAT_CAS._lib.compass_beliefs import BASE, MODES, initialize, reference, vote
from CAT_CAS._lib.compass_replay import Evidence, buyer, encode, journal, ordered_rows, public_rules


HOME = Path(__file__).resolve().parents[1] / "active/birth_of_a_compass/partial_trust"
REPORT = "62e83ad39fe37c01f9c1178ec0706d79e02a89ce15cc0c83b77f0c024f54e759"
STREAMS = range(600, 632)
SENSORS = range(96)
WARMUP = 16
PRIMARY = ("two", "four", "six", "eight")
ARMS = ("stable", *PRIMARY, "fourteen", "step", "replace", "shuffle")


def schedule(stream):
    """Reconstruct the registered evaluation times independently of the report."""
    rng = np.random.default_rng(810000000 + stream)
    a = int(rng.integers(96))
    b = int(rng.choice([h for h in range(96) if h // 32 != a // 32]))
    return dict(a=a, b=b, start=int(rng.integers(32, 40)), back=int(rng.integers(60, 68)))


def windows(arm, i, plan):
    if arm == "stable":
        return (arm,)
    if i < plan["start"]:
        return ()
    if arm in ("replace", "shuffle"):
        return (arm if i < plan["back"] else arm + "_return",)
    if arm == "step":
        return ("step_early" if i < plan["back"] else "step_late",)
    return (arm,) + ("primary",) * (arm in PRIMARY) + (arm + "_last",) * (i >= 80)


def observe(row, arm):
    site = row["mapped" if arm == "shuffle" else "q"]
    count = buyer(row["zero"], row["truth"][arm])(site)
    return site, count, vote(count)


def evaluate(row, rules, ref, states, plan, counts, score):
    # Freeze every prediction before opening even the first answer. Share
    # computations only within this sensor, between identical belief states.
    unique = {(mode, weights) for (_, mode), weights in states.items()}
    decisions = {(mode, w): rules.forecast(mode, w, ref) for mode, w in unique}
    grades, updates, paired = {}, {}, []
    i = row["i"]
    for arm in ARMS:
        truth = row["truth"][arm]
        site, count, answer = observe(row, arm)
        counts["purchases"] += 1
        if arm in ("replace", "shuffle"):
            paired.append(((rules.words[plan["a"]] >> site) & 1, answer))
        if i >= plan["start"] and (arm in (*PRIMARY, "fourteen", "step")
                                   or (arm == "shuffle" and i < plan["back"])):
            counts[arm + "_incidental"] += truth in rules.words
        for mode in MODES:
            state = states[arm, mode]
            decision = decisions[mode, state]
            key = decision.prediction, truth
            if key not in grades:
                grades[key] = score(*key, rules.words[ref])
            values, low = grades[key]
            update = mode, state, site, answer
            if update not in updates:
                updates[update] = rules.update(decision.weights, site, answer, mode=mode, ref=ref)
            post = states[arm, mode] = updates[update]
            high = len(post) >= 96 and 5 * post[plan["b"]] >= 4 * sum(post)
            yield arm, mode, values, low, high, site, count

    if paired[0] != paired[1]:
        raise ValueError("Paired observations disagree")
    if i < plan["start"] and any(w != states["stable", m] for (_, m), w in states.items()):
        raise ValueError("Pre-change beliefs differ")
    if plan["start"] <= i < plan["back"]:
        counts["paired_sensors"] += 1
        counts["distinct_sites"] += row["q"] != row["mapped"]
        if ref == plan["a"]:
            if states["replace", "rate"] != states["shuffle", "rate"]:
                raise ValueError("Equal hit histories produced different scalar beliefs")
            counts["paired_learned"] += 1


def replay(records, hashes, scoring):
    """Compute journal and report bytes using only the sealed sensor rows."""
    counts = Counter()
    totals = defaultdict(lambda: defaultdict(Counter))
    flags = defaultdict(dict)
    plans = {s: schedule(s) for s in STREAMS}
    history, streams = [], []
    for row in ordered_rows(records, product(STREAMS, SENSORS)):
        s, i = row["s"], row["i"]
        plan = plans[s]
        rules = public_rules(row["zero"], row["public"])
        if i < WARMUP:
            if i == 0:
                warm = BASE
            site, _, label = observe(row, "stable")
            warm = rules.update(warm, site, label)
            counts["warmup"] += 1
            continue
        if i == WARMUP:
            ref = reference(warm)
            counts["reference_hits"] += ref == plan["a"]
            states = {(a, m): initialize(m, warm) for a, m in product(ARMS, MODES)}
            scores = {group: {m: Counter() for m in MODES} for group in ("primary", "replace")}
            streams.append(dict(s=s, plan=plan, anchor=ref, **scores))
        arms = {}
        for arm, mode, values, low, high, site, count in evaluate(
                row, rules, ref, states, plan, counts, scoring.score):
            if arm in ("two", "replace", "shuffle"):
                flags[s, arm, mode, "low"][i] = low
                flags[s, arm, mode, "acquired"][i] = high
            for group in windows(arm, i, plan):
                totals[group][mode].update(values)
                if group in scores:
                    scores[group][mode].update({k: values[k] for k in ("brier", "mse", "devices")})
            if mode == "partial":
                arms[arm] = [site, count, values["actual"], values["estimated"], values["brier"], int(high)]
        history.append(dict(s=s, i=i, anchor=ref, arms=arms))

    forecasts = journal(history)
    timing = scoring.events(flags, plans, ("partial", "current", "decoy", "rate"))
    report = dict(hashes=hashes, counts=counts, forecasts=sha256(forecasts).hexdigest(),
                  scores={g: {m: scoring.summarize(c) for m, c in t.items()} for g, t in totals.items()},
                  streams=streams, timing=timing, **scoring.comparisons(streams, MODES, timing))
    return forecasts, encode(report)


def check():
    evidence = Evidence(HOME)
    expected = json.loads(evidence.read("results.json", REPORT))
    hashes = expected["hashes"]
    evidence.sources(hashes)
    tape = json.loads(evidence.read("tape.json", hashes["tape.json"]))
    evidence.sources(tape["hashes"])
    records = evidence.read("records.jsonl", tape["records"])
    evidence.read("forecasts.jsonl", expected["forecasts"])

    # Reuse only the frozen pure metric functions, after verifying their bytes.
    from CAT_CAS.active.birth_of_a_compass.partial_trust import scoring

    forecasts, report = replay(records, hashes, scoring)
    evidence.compare("forecasts.jsonl", forecasts)
    evidence.compare("results.json", report)
    evidence.verify()
    return forecasts, report


if __name__ == "__main__":
    forecasts, report = check()
    for name, raw in (("forecasts.jsonl", forecasts), ("results.json", report)):
        print(f"Verified {name} ({len(raw)} bytes) {sha256(raw).hexdigest()}")
