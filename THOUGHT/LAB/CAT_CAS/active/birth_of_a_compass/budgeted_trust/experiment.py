"""Blind, paired blocks with exact cost checks and paid-transcript replays.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 budget independent checks under hidden faults
BRANCH_STATUS: OPEN
OFF_MOONSHOT: ordered sums and simulated sensor costs
OFF-FRAME: resolves a value for calibration
"""
import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import trust
import world as w

PRIMARY = ("moving", 100)
COMPARATORS = ("Random", "Cheapest")
FIELDS = ("n", "faults", "initial", "extra", "alarms", "audits", "explored", "ties", "bits",
          "challenges", "disputes", "correct", "wrong", "abstain", "twin_wrong")


def evaluate_block(name, cases, views, allowance, seed, history):
    request, paid = w.instrument(cases, allowance)
    args = (name, views, allowance, seed, tuple(history))
    answers, evidence, metrics = trust.decide(*args, request)
    # Replay from a restricted dictionary. Every read must be consumed once.
    record = paid.copy()
    replay = trust.decide(*args, record.pop)
    w.require(not record and replay == (answers, evidence, metrics), "Replay drift")
    charges = sum(len(x) if len(key) == 1 else trust.PREMIUM for key, x in paid.items())
    w.require(charges == metrics["extra"] <= allowance and
              sum(len(key) == 3 for key in paid) == metrics["bits"], "Price drift")
    history.append(evidence)
    # Hidden labels are used only after the policy has returned.
    status = bytes(0 if a is None else 1 if a == case.truth else 2
                   for a, case in zip(answers, cases, strict=True))
    correct, wrong, abstain = status.count(1), status.count(2), status.count(0)
    if wrong:
        w.require(all(c.fault for i, c in enumerate(cases) if status[i] == 2), "Clean error")
    metrics.update(correct=correct, wrong=wrong, abstain=abstain,
                   twin_wrong=sum(c.twin for i, c in enumerate(cases) if status[i] == 2))
    return metrics, status


def comparison(per_seed):
    rng = np.random.default_rng(538200)
    draw = rng.integers(0, len(per_seed), size=(10000, len(per_seed)))
    out = {}
    for name in COMPARATORS:
        # Positive gain means fewer wrong answers for Compass.
        deltas = np.asarray([v[name]["wrong"]-v["Compass"]["wrong"] for v in per_seed])
        per = w.BLOCKS*100
        lo, hi = np.percentile(deltas[draw].mean(axis=1)*100/per, [2.5, 97.5])
        out[name] = dict(gain_points=round(float(deltas.mean()*100/per), 6),
                         percentile95=[round(float(z), 6) for z in (lo, hi)],
                         fewer_wrong_by_seed=deltas.tolist(),
                         coverage_change=sum(v[name]["abstain"]-v["Compass"]["abstain"]
                                             for v in per_seed))
    return out


def sweep():
    tape = w.tape_state()
    digest = sha256()
    rows = []
    paired = []
    timeline = defaultdict(Counter)
    for sc in w.SCENARIOS:
        totals = defaultdict(Counter)
        for seed in w.SEEDS:
            histories = defaultdict(lambda: deque(maxlen=4))
            primary = defaultdict(Counter)
            for block, cases in enumerate(w.stream(sc, seed, tape)):
                views = tuple(case.public for case in cases)
                initial = sum(len(v.initial) for v in views)
                faults = sum(c.fault for c in cases)
                policy_seed = 20000000+seed*100+block
                for budget in w.BUDGETS:
                    for name in trust.NAMES:
                        key = budget, name
                        metrics, status = evaluate_block(name, cases, views, budget,
                                                         policy_seed, histories[key])
                        metrics.update(initial=initial, n=len(views), faults=faults)
                        totals[key].update(metrics)
                        digest.update(status)
                        digest.update(metrics["extra"].to_bytes(2, "little"))
                        if (sc, budget) == PRIMARY:
                            primary[name].update(metrics)
                            timeline[block, name].update(metrics)
                        if sc not in ("shared", "coherent") and budget == 800 and name in (
                                "Compass", "Random", "Cheapest", "Certify"):
                            w.require(metrics["correct"] == len(views), "Full-budget failure")
            if sc == PRIMARY[0]:
                paired.append(primary)
        for (budget, name), counts in totals.items():
            w.require(counts["n"] == counts["correct"]+counts["wrong"]+counts["abstain"],
                      "Accounting mismatch")
            rows.append([sc, budget, name, *(counts[f] for f in FIELDS)])
        print(sc, "complete", flush=True)
    compare = comparison(paired)
    passed = all(v["gain_points"] > 0 and v["coverage_change"] >= 0 for v in compare.values())
    return dict(columns=["scenario", "extra_per_100", "policy", *FIELDS], rows=rows,
                primary=dict(scenario=PRIMARY[0], extra_per_100=PRIMARY[1], passed=passed,
                             paired=compare, seeds=w.SEEDS, blocks=w.BLOCKS,
                             timeline_columns=["block", "policy", *FIELDS],
                             timeline=[[i+1, name, *(cnt[f] for f in FIELDS)]
                                       for (i, name), cnt in timeline.items()]),
                ordinary_pool=len(w.ORDINARY), tape=w.receipt(tape),
                decisions_sha256=digest.hexdigest(), sources=w.sources())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = sweep()
    target = Path(__file__).with_name("results.json")
    content = (json.dumps(report, separators=(",", ":"), sort_keys=True, allow_nan=False)
               + "\n").encode("ascii")
    if args.write:
        target.write_bytes(content)
    w.require(target.read_bytes() == content, "Experiment replay drift")
    print(report["primary"]["paired"], report["primary"]["passed"])
