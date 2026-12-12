"""Test an anonymous stopping rule, remove its assumptions and audit every rule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B sweep.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
from collections import Counter, defaultdict
from hashlib import sha256
from math import lcm, prod
from random import Random

import numpy as np

import active
import audit
import challenge
import experiment as exp
import learner
import population as pop

PANELS = (tuple(range(2, 32)), pop.MAIN, pop.REPLACED, tuple(range(2, 128)),
          pop.REPLACED[:-1]+(211,))


def score(model, board, rows, digest):
    audit_stats, witness = audit.check_model(model, board)
    stats = Counter(audit_stats)
    found = exp.structure(model, board)
    stats.update(exact_set=int(found["exact_set"]), exact_graph=int(found["exact_graph"]))
    predict = learner.planner(model, "adaptive")
    for row in rows:
        answer, paid = exp.run_paid(predict, row.__getitem__)
        stats["tested"] += 1
        stats["exact"] += answer == row
        stats["withheld"] += answer is None
        stats["wrong"] += answer is not None and answer != row
        stats["paid"] += len(paid)
        digest.update(bytes(paid))
        digest.update(bytes(paid.values()))
        digest.update(answer or b"abstain")
    stats["pass"] = int(found["exact_set"] and found["exact_graph"]
                        and stats["valid_adaptive"] and stats["exact"] == stats["tested"])
    return stats, witness


def diagnose(tape, digest):
    totals = defaultdict(Counter)
    changed = []
    for seed in challenge.REPEAT:
        board, train, probes, tests = challenge.batches(seed, tape)
        rows = train["uniform"]
        original = learner.fit(rows)
        raw = list(challenge.checked(original, rows, probes, digest))[-1]
        pop.require(raw[0] == "rich_probes", "Wrong probes")
        model = raw[1]
        closed = active.closure(model)
        if set(model.related) != set(closed.related):
            added = sorted(tuple(sorted((board.widths[i], board.widths[j])))
                           for i, j in set(closed.related)-set(model.related))
            changed.append(dict(seed=seed, added=added))
        for method, plan in (("screen_probes", model), ("closed", closed)):
            stats, _ = score(plan, board, sum(tests.values(), ()), digest)
            totals[method].update(stats)
    return dict(changes=changed, scores=totals)


def obtain(board, stride, rng, tape, digest):
    transcript = []

    def read():
        row = pop.transport((board.measure(stride*len(transcript)),), rng, tape)[0]
        transcript.append(row)
        digest.update(row)
        return row

    result = active.collect(read, 256)
    replay = iter(transcript)
    pop.require(active.collect(replay.__next__, 256) == result and next(replay, None) is None,
                "Unreplayable calibration")
    return result, tuple(transcript)


def test_rows(board, seed, excluded, rng, tape):
    dims = pop.levels(board.widths)
    maximum = lcm(*board.widths)
    rows = []
    for i in (1, 2):
        random = Random(seed+i)
        while len(rows) < i*256:
            d = (prod(p**random.randrange(e+1) for p, e in dims)
                 if i == 1 else random.randrange(1, maximum+1))
            row = board.measure(d)
            if row not in excluded:
                rows.append(row)
    return pop.transport(rows, rng, tape)


def evaluate():
    tape = pop.tape_state()
    digest = sha256()
    diagnostic = diagnose(tape, digest)
    totals = defaultdict(lambda: defaultdict(Counter))
    devices = []
    for j, panel in enumerate(PANELS):
        for i in range(8):
            seed = 912000 + 10000*j + 100*i
            board = pop.device(panel, Random(seed))
            rng = np.random.default_rng(seed)
            use, unit = obtain(board, 1, rng, tape, digest)
            skip, double = obtain(board, 2, rng, tape, digest)
            tests = test_rows(board, seed, set(unit+double), rng, tape)
            entry = dict(seed=seed, ceiling=max(panel), size=len(panel), steps=len(unit)-1,
                         double_steps=len(double)-1, methods={})
            arms = dict(sweep=(use, len(unit)), early=(unit[:-1], len(unit)-1),
                        no_reference=(unit[1:], len(unit)), double=(skip, len(double)))
            for name, (calibration, purchases) in arms.items():
                training = list(calibration or ())
                Random(seed+3).shuffle(training)
                plan = learner.fit(training) if training else None
                stats, failure = score(plan, board, tests, digest)
                stats["calibration"] = purchases*len(panel)
                stats["timeout"] = int(calibration is None)
                entry["methods"][name] = dict(scores=stats, witness=failure)
                totals[str(max(panel))][name].update(stats)
            devices.append(entry)
    paths = ("SWEEP.md", "active.py", "sweep.py", "audit.json")
    return dict(primary=all(t["sweep"]["pass"] == 8 for t in totals.values()),
                diagnostic=diagnostic, scores=totals, devices=devices, tape=pop.receipt(tape),
                decisions_sha256=digest.hexdigest(),
                sources={s: sha256((exp.HERE/s).read_bytes()).hexdigest() for s in paths})


if __name__ == "__main__":
    args = exp.options()
    data = evaluate()
    exp.save(data, exp.HERE/"sweep.json", args.write)
    print(data["diagnostic"])
    fields = ("pass", "exact_set", "exact_graph", "valid_adaptive", "wrong", "withheld",
              "exact", "calibration", "paid")
    print("ceiling arm", *fields)
    for maximum, arms in data["scores"].items():
        for name, stats in arms.items():
            print(maximum, name, *(stats[f] for f in fields))
