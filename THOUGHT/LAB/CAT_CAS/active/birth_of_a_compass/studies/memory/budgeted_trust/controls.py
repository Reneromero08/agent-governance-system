"""Exploratory controls after the frozen run. No retuning of the policy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B controls.py --check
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
from random import Random

import experiment
import world as w

MODES = ("unchanged", "rename_each_block", "alarms_only", "exploration_only", "no_memory")


def run():
    tape = w.tape_state()
    summary = {}
    for sc in ("moving", "silent"):
        totals = defaultdict(Counter)
        for seed in w.SEEDS:
            histories = {name: deque(maxlen=4) for name in MODES}
            labels = Random(seed+564121)
            for block, cases in enumerate(w.stream(sc, seed, tape)):
                keys = labels.sample(range(4), 4)
                views = tuple(c.public for c in cases)
                renamed = tuple(v._replace(bank=keys[v.bank]) for v in views)
                for mode in MODES:
                    history = histories[mode]
                    public = renamed if mode == "rename_each_block" else views
                    stats, _ = experiment.evaluate_block("Compass", cases, public, 100,
                                                         20000000+seed*100+block, history)
                    if mode == "no_memory":
                        history.clear()
                    if mode == "alarms_only":
                        history[-1] = tuple((a, 0, 0) for a, _, _ in history[-1])
                    if mode == "exploration_only":
                        history[-1] = tuple((0, n, d) for _, n, d in history[-1])
                    totals[mode].update(stats)
        summary[sc] = totals

    frozen = (w.HERE/"results.json").read_bytes()
    data = json.loads(frozen)
    for row in data["rows"]:
        sc, price, policy = row[:3]
        if sc in summary and policy == "Compass" and price == 100:
            original = dict(zip(data["columns"], row, strict=True))
            w.require(all(original[k] == v for k, v in summary[sc]["unchanged"].items()),
                      "Control replay changed")
    return dict(controls=summary, tape=w.receipt(tape),
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                frozen_sha256=sha256(frozen).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    path = w.HERE/"controls.json"
    if args.write:
        path.write_bytes(w.encode(report))
    w.require(w.encode(report) == path.read_bytes(), "Control drift")
    for sc, record in report["controls"].items():
        print(sc, {key: (t["wrong"], t["abstain"], t["extra"]) for key, t in record.items()})
