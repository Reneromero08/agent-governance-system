"""Score blind dependency discovery after each controller is frozen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import learner
import population as pop

HERE = Path(__file__).resolve().parent
STRATEGIES = ("fixed", "order", "adaptive")


def sources():
    paths = ("PROTOCOL.md", "learner.py", "population.py", "experiment.py",
             "../new_measurements/results.json", "../selective_resolution/run.py",
             "../selective_resolution/policy.py", "../automorphic_instruments/apparatus.py",
             "../automorphic_instruments/inputs.py")
    return {s: sha256((HERE/s).read_bytes()).hexdigest() for s in paths}


def run_paid(predict, pay):
    paid = {}

    def ask(i):
        if i in paid:
            raise ValueError("Duplicate purchase")
        paid[i] = pay(i)
        return paid[i]

    result = predict(ask)
    saved = iter(paid.items())

    def replay(i):
        j, answer = next(saved)
        pop.require(i == j, "Divergent query")
        return answer

    pop.require(predict(replay) == result and next(saved, None) is None, "Replay mismatch")
    return result, paid


def structure(model, board):
    axes = pop.powers(board.widths)
    related = {(m, n) for m, p in axes.items() for n, q in axes.items() if m < n and p == q}
    if model is None:
        return dict(compiled=False, exact_set=False, exact_graph=False, kept=0)
    kept = {board.widths[i] for i in learner.indices(model.kept)}
    edges = {tuple(sorted((board.widths[i], board.widths[j]))) for i, j in model.related}
    return dict(compiled=True, exact_set=kept == set(axes), exact_graph=edges == related,
                kept=len(kept), extra=len(kept-set(axes)), missing=len(set(axes)-kept),
                spurious=len(edges-related), omitted=len(related-edges))


def evaluate():
    tape = pop.tape_state()
    runs = defaultdict(list)
    counts = defaultdict(lambda: defaultdict(Counter))
    digest = sha256()
    examples = {}
    for seed in pop.SEEDS:
        for condition, board, training, tests in pop.cases(seed, tape):
            model = learner.fit(training)
            predictors = {s: learner.planner(model, s) for s in STRATEGIES}
            report = structure(model, board)
            totals = Counter()
            for test, rows in tests.items():
                for i, row in enumerate(rows):
                    for name, fn in predictors.items():
                        prediction, paid = run_paid(fn, row.__getitem__)
                        digest.update(bytes(paid))
                        digest.update(prediction or b"abstain")
                        totals[name] += len(paid)
                        if name == "adaptive" and prediction != row:
                            totals["failures"] += 1
                        stats = counts[condition][name]
                        stats["cases"] += 1
                        stats["buttons"] += len(row)
                        stats["paid"] += len(paid)
                        stats["max_paid"] = max(stats["max_paid"], len(paid))
                        stats["min_paid"] = min(stats.get("min_paid", len(paid)), len(paid))
                        stats["abstain"] += prediction is None
                        stats["exact"] += prediction == row
                        stats[test+"_exact"] += prediction == row
                        stats[test+"_cases"] += 1
                        if prediction is not None:
                            stats["wrong"] += prediction != row
                            stats["wrong_bits"] += sum(x != y for x, y in zip(prediction, row, strict=True))
                        if seed == pop.SEEDS[0] and condition == "rich" and i == 0 and name == "adaptive":
                            examples[test] = dict(purchased=list(paid), read=list(paid.values()),
                                                  after_scoring=[board.widths[j] for j in paid],
                                                  correct=prediction == row)
            report.update(seed=seed, calibration_bits=len(training)*len(board.widths),
                          payments=dict(totals))
            report["pass"] = (report["exact_set"] and report["exact_graph"] and
                              totals["failures"] == 0 and totals["adaptive"] < totals["fixed"])
            if model and seed == pop.SEEDS[0] and condition == "rich":
                examples["widths_after_fit"] = list(board.widths)
                examples["flips_after_fit"] = list(board.flips)
                examples["kept_indices"] = list(learner.indices(model.kept))
                examples["gates"] = model.gates
                examples["related"] = model.related
            runs[condition].append(report)
    return dict(primary=all(t["pass"] for t in runs["rich"]), devices=runs,
                scores=counts, example=examples, decisions_sha256=digest.hexdigest(),
                tape=pop.receipt(tape), sources=sources())


def save(result, path, write):
    raw = (json.dumps(result, indent=2, sort_keys=True)+"\n").encode("ascii")
    if write:
        path.write_bytes(raw)
    pop.require(path.read_bytes() == raw, "Evidence drift")


def options():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = options()
    data = evaluate()
    save(data, HERE/"results.json", args.write)
    for kind, rows in data["devices"].items():
        print(kind, "exact sets", sum(r["exact_set"] for r in rows), "graphs",
              sum(r["exact_graph"] for r in rows), "passes", sum(r["pass"] for r in rows))
        for policy, s in data["scores"][kind].items():
            print(policy, s["cases"], s["exact"], s["abstain"], s["paid"])
