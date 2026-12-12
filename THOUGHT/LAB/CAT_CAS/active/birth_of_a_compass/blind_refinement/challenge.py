"""Out-of-sample test of chance coincidences and deliberately missing examples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B challenge.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
from collections import Counter, defaultdict
from hashlib import sha256
from math import prod, lcm
from random import Random

import numpy as np

import experiment as exp
import learner
import population as pop
import screen


def batches(seed, tape):
    board = pop.device(pop.MAIN, Random(seed))
    dims = pop.levels(board.widths)
    maximum = lcm(*board.widths)
    special = (board.measure(17*19),)
    witnesses = tuple(board.measure(s) for m, p in sorted(pop.powers(board.widths).items())
                      for s in (m//p, m))
    reserved = set(witnesses+special)
    rng = np.random.default_rng(seed)

    def batch(count, offset, kind, exclude):
        random = Random(seed+offset)
        rows = []
        while len(rows) < count:
            shift = (random.randrange(1, maximum+1) if kind == "uniform" else
                     prod(p**random.randrange(e+1) for p, e in dims))
            if kind == "restricted" and shift % (17*19) == 0:
                continue
            row = board.measure(shift)
            if row not in exclude:
                rows.append(row)
        return pop.transport(rows, rng, tape)

    training = {k: batch(2048, i, k, reserved) for i, k in enumerate(("uniform", "restricted"), 1)}
    probes = {k: batch(64, i, k, reserved) for i, k in enumerate(("uniform", "rich"), 3)}
    exclude = reserved.union(*training.values(), *probes.values())
    tests = dict(rich=batch(256, 5, "rich", exclude), uniform=batch(256, 6, "uniform", exclude),
                 witnesses=pop.transport(witnesses, rng, tape), special=pop.transport(special, rng, tape))
    return board, training, probes, tests


def checked(model, rows, probes, digest):
    kept = screen.screen(model, rows)
    yield "screen", screen.restrict(model, kept), 0
    for name, samples in probes.items():
        edges, cost = kept, 0
        for row in samples:
            if not edges:
                break

            def check(ask):
                return screen.challenge(edges, ask)

            edges, paid = exp.run_paid(check, row.__getitem__)
            cost += len(paid)
            digest.update(bytes(paid))
            digest.update(bytes(paid.values()))
        yield name+"_probes", screen.restrict(model, edges), cost


ORIGINAL = tuple(range(882101, 882117))
# Keep the original experiment. Also repeat with nonoverlapping random
# stream seeds across devices, including every within-device offset.
REPEAT = tuple(range(892100, 893700, 100))


def evaluate(seeds=ORIGINAL):
    tape = pop.tape_state()
    totals = defaultdict(lambda: defaultdict(Counter))
    detail = defaultdict(list)
    digest = sha256()
    for seed in seeds:
        board, training, probes, tests = batches(seed, tape)
        for kind, rows in training.items():
            original = learner.fit(rows)
            methods = [("fixed", original, 0), ("adaptive", original, 0),
                       *checked(original, rows, probes, digest)]
            device = {"seed": seed}
            for name, model, cost in methods:
                predict = learner.planner(model, "fixed" if name == "fixed" else "adaptive")
                stats = Counter()
                for population, batch in tests.items():
                    for row in batch:
                        prediction, paid = exp.run_paid(predict, row.__getitem__)
                        digest.update(bytes(paid))
                        digest.update(prediction or b"abstain")
                        stats["paid"] += len(paid)
                        stats["cases"] += 1
                        stats["abstain"] += prediction is None
                        stats["wrong"] += prediction is not None and prediction != row
                        stats["exact"] += prediction == row
                        stats[population+"_exact"] += prediction == row
                found = exp.structure(model, board)
                stats["exact_graph"] = int(found["exact_graph"])
                stats["exact_set"] = int(found["exact_set"])
                stats["probe_cost"] = cost
                stats["calibration"] = len(rows)*len(board.widths)
                stats["paid_with_probes"] = stats["paid"]+cost
                device[name] = dict(structure=found, scores=dict(stats))
                totals[kind][name].update(stats)
            detail[kind].append(device)
    primary = totals["uniform"]
    success = (primary["screen"]["wrong"] < primary["adaptive"]["wrong"]
               and primary["screen"]["paid"] < primary["fixed"]["paid"]
               and primary["screen"]["abstain"] == 0)
    names = ("CHALLENGE.md", "challenge.py", "screen.py", "results.json")
    return dict(primary=success, scores=totals, devices=detail, decisions_sha256=digest.hexdigest(),
                tape=pop.receipt(tape), sources={s: sha256((exp.HERE/s).read_bytes()).hexdigest()
                                                for s in names})


def report(result):
    for condition, methods in result["scores"].items():
        for name, row in methods.items():
            print(condition, name, *(row[f] for f in ("cases", "exact", "wrong", "abstain",
                  "exact_graph", "special_exact", "paid", "probe_cost", "paid_with_probes")))


if __name__ == "__main__":
    args = exp.options()
    for run, seeds in (("challenge", ORIGINAL), ("repeat", REPEAT)):
        print(run)
        result = evaluate(seeds)
        exp.save(result, exp.HERE/(run+".json"), args.write)
        report(result)
