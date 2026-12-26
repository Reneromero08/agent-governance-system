"""Fixed rankings, confidence-dependent choices and paired evaluation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from random import Random
import json

from controls import hist_text
from observers import choices, observe, pick, public_keys
from worlds import OPTIONS, draw, frame, measure, recode, require
from votes import (HIGH, LEVELS, LOW, confidence, correct, coverage, describe, histogram,
                   information, symmetry_count)

BASELINES = ("R", "E", "ratio", "information", "coupling", "excess", "negative_dissent")


def credit(values, choice):
    return (values[0]+values[1])/2 if choice == 2 else values[choice]


def number(x):
    return round(float(x), 9)


def prior(routes, pair):
    solos = [(information(histogram((r,), pair)), symmetry_count((r,))) for r in routes]
    options = [describe((routes[i], routes[j]), pair, (solos[i], solos[j])) for i, j in OPTIONS]
    hist, metrics = zip(*options, strict=True)
    static = {name: pick(row[name] for row in metrics) for name in BASELINES}
    utility = {t: [coverage(h, t) for h in hist] for t in LEVELS}
    static["fixed_oracle"] = pick(a+b for a, b in zip(utility[LOW], utility[HIGH]))
    return hist, utility, static, max(abs(s[0]) for s in solos) < 1e-10


def assess(hist, t, votes, truth, decisions):
    use = [coverage(h, t) for h in hist]
    good = [correct(h, t) for h in hist]
    seen = [F(confidence(v) >= t) for v in votes]
    hit = [s*int((v > F(1, 2)) == truth) for s, v in zip(seen, votes)]
    return {name: tuple(credit(items, arm) for items in (use, good, seen, hit))
            for name, arm in decisions.items()}


def pool(samples):
    if not samples:
        return {}
    out = {}
    for name in samples[0]:
        values = [s[name] for s in samples]
        use, good, actual, hit = [sum(col)/len(col) for col in zip(*values, strict=True)]
        out[name] = dict(coverage=number(use), correct_mass=number(good),
                         accuracy=number(good/use) if use else None,
                         realized_coverage=number(actual),
                         realized_accuracy=number(hit/actual) if actual else None)
    return out


def intervals(rows, seed):
    # Same resampled menus for each comparator, preserving both thresholds.
    rng = Random(seed)
    n = len(rows)
    names = ("fixed_oracle", "reliability", "discovery", "R", "random", "oracle")
    means = {name: [] for name in names}
    gains = {name: [float(row["adaptive"]-row[name]) for row in rows] for name in names}
    for _ in range(2000):
        ids = rng.choices(range(n), k=n)
        for name in names:
            means[name].append(sum(gains[name][i] for i in ids)/n)
    result = {}
    for name, estimates in means.items():
        estimates.sort()
        result[name] = dict(gain=number(sum(gains[name])/n),
                            interval=[number(estimates[49]), number(estimates[1949])])
    return result


def evaluate(bench, tables, kind, count, seed, bootstrap):
    rng, renames = Random(seed), Random(seed+100)
    samples = defaultdict(list)
    harder = defaultdict(list)
    fallback, stats = Counter(), Counter()
    controls = Counter()
    rows, evidence = [], sha256()
    first_conflict = None
    for k in range(count):
        trial = draw(10, rng, kind, k)
        routes, pair = trial.routes, trial.pair
        keys = public_keys(routes, pair)
        fallback.update(tables[0].lookup(key)[1] for key in keys)
        renamed, shifted = recode(routes, pair, frame(10, renames))
        swapped = public_keys((renamed[0], renamed[2], renamed[1]), shifted)
        choices_by_t = {t: choices(tables, keys, t) for t in LEVELS}
        for t, plans in choices_by_t.items():
            reverse = tables[0].plan(swapped, t)
            stats["recoding_changes"] += int(reverse != {0: 1, 1: 0, 2: 2}[plans["adaptive"]])
            stats["independent_disagreements"] += int(plans["independent"] != plans["adaptive"])
            stats["choices"] += 1
        # The learner has committed. Even full-prior baselines never see a reply.
        hist, utility, static, balanced = prior(routes, pair)
        stats["silent_singles"] += int(balanced)
        if kind == "matching":
            require(balanced, "Single probe leaked the answer")
        for t, plans in choices_by_t.items():
            plans.update(static, oracle=pick(utility[t]))
        lo, hi = choices_by_t[LOW], choices_by_t[HIGH]
        conflict = {lo["oracle"], hi["oracle"]} == {0, 1}
        stats["strict_conflicts"] += int(conflict)
        stats["policy_changes"] += int(lo["adaptive"] != hi["adaptive"])
        if conflict:
            stats["learned_both_optima"] += int(
                lo["adaptive"] == lo["oracle"] and hi["adaptive"] == hi["oracle"])
            controls["R_prefers_reliability"] += int(lo["R"] == lo["oracle"])
            controls["R_prefers_discovery"] += int(hi["R"] == hi["oracle"])
            controls["R_ties"] += int(lo["R"] == 2)
        replies = measure(bench, trial, kind)
        votes, truth = observe(trial, replies)
        for t, plans in choices_by_t.items():
            outcome = assess(hist, t, votes, truth, plans)
            samples[t].append(outcome)
            if conflict:
                harder[t].append(outcome)
        rows.append({name: (samples[LOW][-1][name][0]+samples[HIGH][-1][name][0])/2
                     for name in lo})
        trace = dict(index=k, routes=routes, pair=pair, x=trial.x, replies=replies,
                     votes=list(map(str, votes)), truth=truth, keys=keys,
                     distributions=list(map(hist_text, hist)),
                     choices={str(t): v for t, v in choices_by_t.items()})
        evidence.update(json.dumps(trace, sort_keys=True).encode())
        if conflict and first_conflict is None:
            first_conflict = trace
    require(stats["recoding_changes"] == 0, "Coordinate-dependent choice")
    return dict(menus=count, seed=seed, stats=dict(stats), fallback=dict(fallback),
                two_thresholds=pool(samples[LOW]+samples[HIGH]),
                thresholds={str(t): pool(samples[t]) for t in LEVELS},
                strict=dict(by_R=dict(controls), two_thresholds=pool(harder[LOW]+harder[HIGH]),
                            thresholds={str(t): pool(harder[t]) for t in LEVELS},
                            example=first_conflict),
                adaptive_gains=intervals(rows, bootstrap), trace_sha256=evidence.hexdigest())
