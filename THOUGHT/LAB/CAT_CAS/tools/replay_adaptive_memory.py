"""FRAME: calibration. Replay Adaptive Memory at 94ee5372 without the generators.

Run from THOUGHT/LAB with python3 -B -m CAT_CAS.tools.replay_adaptive_memory.
Issue every forecast from the paid journal before loading any hidden face.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from statistics import median

import numpy as np

from CAT_CAS._lib import compass_beliefs as beliefs
from CAT_CAS._lib.compass_map import AREA, SCALE, UNIT, History, aligned, delay
from CAT_CAS._lib.compass_measurements import ADAPTIVE as HOME, Measurements
from CAT_CAS._lib.compass_replay import encode, journal


REPORT = "e0459f3ea780770b02228fbf905b5c6208c079c27768213349d090120f044579"
TRAIN = "8c04713189b8833ddd263364304ea2dc832f681c6a3e2fd865c64e4f2387df7f"
STREAMS = {"train": range(1000, 1032), "test": range(1100, 1132)}
METHODS = ("learned", "delayed", *(f"r{k}" for k in range(17)), "flat", "half", "full")
LOSS = AREA * UNIT**2
RATES = tuple(Fraction(k, 16) for k in range(17))


def schedule(s):
    rng = np.random.default_rng(2700000000 + s)
    if s in STREAMS["train"]:
        a, b = map(int, rng.integers(20, 29, size=2))
    else:
        a = int(rng.choice([*range(14, 20), *range(29, 37)]))
        b = int(rng.choice([*range(8, 20), 29, 30]))
    return 16 + a, 16 + a + b, rng.integers(2, size=80).tolist()


def worlds(plan, i, test):
    if i < 16:
        return [True]
    first, second, coin = plan
    middle = first <= i < second
    return [not middle, middle, True, False] + ([bool(coin[i - 16])] if test else [])


def panels(inputs, split, plans):
    order = product(STREAMS[split], range(96))
    return inputs.paired_rows(HOME, split, order, lambda s, i: worlds(plans[s], i, split == "test"))


def blind(paid, table):
    rows = iter(map(json.loads, paid.splitlines()))
    actions, issued = [], []
    commitment = sha256()
    for _ in STREAMS["test"]:
        warm = beliefs.BASE
        for _ in range(16):
            public, ((site, bit),) = next(rows)
            warm = beliefs.Rules(public).update(warm, site, bit)
        ref = beliefs.reference(warm)
        state = [beliefs.initialize("partial", warm)] * 5
        memory = [[History()] * 19 for _ in range(5)]
        previous = [12] * 5
        for _ in range(80):
            public, answers = next(rows)
            rules = beliefs.Rules(public)
            anchor = rules.words[ref]
            panel, batch = [], []
            for prior, bank in zip(state, memory, strict=True):
                choice = rules.forecast("partial", prior, ref)
                values = aligned(choice.prediction, anchor)
                mean = sum(values) // 16
                delta = tuple(v - mean for v in values)
                weights = [history.weight() for history in bank] + [0, UNIT // 2, UNIT]
                panel.append((choice.weights, mean, delta, weights))
                commitment.update(journal([[anchor, mean, delta, weights]]))
            for arm, (forecast, answer) in enumerate(zip(panel, answers, strict=True)):
                prior, mean, delta, weights = forecast
                j, bit = answer
                state[arm] = rules.update(prior, j, bit, mode="partial", ref=ref)
                residual = mean - SCALE * int((anchor >> j & 1) == bit)
                gain = -16 * delta[j] * (2 * residual + delta[j])
                spread = sum(d*d for d in delta)
                band = sum(gain >= cut for cut in (-AREA // 4, 0, AREA // 8))
                k = table[band]
                rates = (k, previous[arm], *range(17))
                memory[arm] = [h.add(gain, spread, RATES[r])
                               for h, r in zip(memory[arm], rates, strict=True)]
                previous[arm] = k
                batch.append([*weights[:19], k, band, gain, spread])
                issued.append((anchor, mean, delta, weights, k, spread))
            actions.append(batch)
    if next(rows, None) is not None:
        raise ValueError("Extra paid records")
    return issued, commitment.hexdigest(), journal(actions)


def score(forecast, truth):
    # Expand squared loss once per face, then evaluate all 22 weights.
    anchor, mean, delta, weights, k, spread = forecast
    errors = anchor ^ truth
    base = errors.bit_count() * mean**2 + (16 - errors.bit_count()) * (mean - SCALE)**2
    cross = SCALE * sum(d for j, d in enumerate(delta) if errors >> j & 1)
    c = Counter(n=1, retained=k, rapid=int(k <= 4), reset=int(k == 0), weight=weights[0])
    for method, w in zip(METHODS, weights, strict=True):
        c[method] = base * UNIT**2 + 2 * cross * UNIT * w + spread * w**2
    return c


def group_names(arm, elapsed, stage, age, direct, reset):
    if arm == 4:
        return ["coin"]
    if arm >= 2:
        name = "rule" if direct else "shuffle"
        groups = [name]
        if elapsed >= 12:
            groups.append("mature_" + name)
            if elapsed > 12 and reset:
                groups.append("after_reset_" + name)
        if stage == 1 and age < 4:
            opposite = "to_shuffle" if direct else "to_rule"
            groups.append("continued_" + opposite)
            if not age:
                groups.append("unchanged_" + opposite)
        return groups
    groups = ["primary"]
    if stage and age < 4:
        direction = "to_rule" if direct else "to_shuffle"
        groups.extend(("first4", direction, f"step{age+1}", f"{direction}_{age+1}"))
        if age:
            groups.extend(("two_four", direction + "_two_four"))
        if stage == 1:
            groups.append("changed_" + direction)
            if not age:
                groups.append("instant_" + direction)
    return groups


def stream(s, plan, rows, forecasts, totals, fixed):
    first, second, _ = plan
    reference = {"learned": 0, "delayed": 1, "parent": 14, "fixed": 2 + fixed}
    streaks = defaultdict(list)
    reset = [False] * 5
    sample = dict(s=s, switches=[first, second], primary=Counter(), first4=Counter(), lag={})
    for i in range(96):
        row = next(rows)
        if i < 16:
            continue
        stage = (i >= first) + (i >= second)
        age = i - (16, first, second)[stage]
        for arm, direct in enumerate(worlds(plan, i, True)):
            issued = next(forecasts)
            values = score(issued, row["truth"][int(not direct)])
            for group in group_names(arm, i - 16, stage, age, direct, reset[arm]):
                totals[group].update(values)
                if group in ("primary", "first4"):
                    sample[group].update(values)
            reset[arm] = bool(values["reset"])
            if arm < 2 and stage:
                direction = "to_rule" if direct else "to_shuffle"
                for key, index in reference.items():
                    weight = issued[3][index]
                    streaks[direction + "_" + key, stage].append(2*weight > UNIT if direct else 2*weight < UNIT)
    for (key, stage), values in sorted(streaks.items()):
        sample["lag"].setdefault(key, []).append(delay(values))
    return sample


def summarize(c):
    n = c["n"]
    return dict(n=n, retention=round(c["retained"] / (16*n), 10), weight=round(c["weight"] / (UNIT*n), 10),
                rapid=c["rapid"], reset=c["reset"], brier={m: round(c[m] / (LOSS*n), 10) for m in METHODS})


def report(totals, samples, model):
    paired = {}
    for group in ("first4", "primary"):
        paired[group] = {}
        for name in METHODS[1:]:
            diffs = [s[group]["learned"] - s[group][name] for s in samples]
            paired[group][name] = dict(wins=sum(d < 0 for d in diffs), ties=diffs.count(0),
                                       losses=sum(d > 0 for d in diffs),
                                       delta=round(sum(diffs) / (LOSS * totals[group]["n"]), 10))
    delays = {}
    for key in samples[0]["lag"]:
        values = [v for s in samples for v in s["lag"][key]]
        seen = [v for v in values if v is not None]
        delays[key] = dict(events=len(seen), censored=values.count(None), median=median(seen) if seen else None)
    groups = ("primary", "first4", "mature_rule", "mature_shuffle", "coin")
    hindsight = {g: min(range(17), key=lambda k: totals[g][f"r{k}"]) for g in groups}
    early, overall = totals["first4"], totals["primary"]
    fixed = f"r{model['constant']}"

    def recovery(name):
        return (early["learned"] < early[name] and paired["first4"][name]["wins"] >= 20
                and overall["learned"] <= overall[name])

    stable = all(500 * (c["learned"] - c["r12"]) <= LOSS * c["n"]
                 for c in (totals["mature_rule"], totals["mature_shuffle"]))
    timing = len(set(model["table"])) > 1 and recovery(fixed) and early["learned"] < early["delayed"]
    gates = dict(recovery=recovery("r12"), stability=stable, timing=timing)
    return dict(gates=gates, passed=all(gates.values()), hindsight=hindsight, paired=paired,
                summary={g: summarize(c) for g, c in totals.items()}, totals=totals, streams=samples,
                delays=delays, table=model["table"], trained_fixed=fixed)


def check():
    inputs = Measurements()
    expected = inputs.record(HOME / "results.json", REPORT)
    public = inputs.record(HOME / "public.json")
    model = inputs.record(HOME / "policy.json")
    issued, digest, actions = blind(inputs.read(HOME / "test_paid.jsonl"), model["table"])
    if (digest, len(issued), list(METHODS)) != (public["commitment"], public["faces"], public["methods"]):
        raise ValueError("Blind forecast commitment differs")
    inputs.compare(HOME / "actions.jsonl", actions)

    # Only the evaluator reads schedules and unpurchased answers.
    inputs.record(HOME / "train_tape.json", TRAIN)
    inputs.verify()
    plans = {s: schedule(s) for split in STREAMS.values() for s in split}
    panels(inputs, "train", plans)
    rows = iter(panels(inputs, "test", plans))
    forecasts = iter(issued)
    totals = defaultdict(Counter)
    samples = [stream(s, plans[s], rows, forecasts, totals, model["constant"]) for s in STREAMS["test"]]
    if next(rows, None) is not None or next(forecasts, None) is not None:
        raise ValueError("Extra sensors or forecasts")
    data = report(totals, samples, model)
    data.update({k: expected[k] for k in ("tape", "public", "code", "scoring")})
    outputs = {"actions.jsonl": actions, "results.json": encode(data)}
    inputs.compare(HOME / "results.json", outputs["results.json"])
    inputs.verify()
    return outputs


if __name__ == "__main__":
    for name, raw in check().items():
        print(f"Verified {name} ({len(raw)} bytes) {sha256(raw).hexdigest()}")
