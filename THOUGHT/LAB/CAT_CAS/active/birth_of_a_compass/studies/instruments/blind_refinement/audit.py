"""After freezing a plan, exhaust its local truth tables over all shifts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from math import lcm

import challenge
import experiment as exp
import learner
import population as pop


def local_cases(board, buttons):
    """Return the least positive shift for each attainable local pattern.

    Undo the wiring after fitting. Blind.auditWitness covers both implications.
    This computation does not call the simulator's measure function.
    """
    widths = [board.widths[i] for i in buttons]
    for hits in product((0, 1), repeat=len(widths)):
        d = lcm(*(m for m, hit in zip(widths, hits) if hit))
        if any(d % m == 0 for m, hit in zip(widths, hits) if not hit):
            continue
        yield tuple(hit ^ board.flips[i] for hit, i in zip(hits, buttons)), d


def check_model(model, board):
    """Check all directed effects actually used, including each self-read."""
    if model is None:
        return dict(abstain=1), None
    n = len(board.widths)
    full = (1 << n)-1
    known = model.kept
    pop.require(model.size == n and known & ~full == 0, "Invalid panel")
    pop.require(set(model.effects) == set(learner.indices(known)), "Missing effects")
    stats = Counter(models=1, gates=0, invalid_gates=0, implications=0, invalid_implications=0)
    failures = []
    for i, replies in model.effects.items():
        pop.require(len(replies) == 2, "Missing reply")
        for bit, (fixed, ones) in enumerate(replies):
            pop.require(not (ones & ~fixed or fixed & ~known), "Unknown target")
            pop.require((fixed >> i) & 1 and (ones >> i) & 1 == bit, "Unfaithful self-read")
            for j in learner.indices(fixed ^ (1 << i)):
                stats["implications"] += 1
                expected = (ones >> j) & 1
                for (a, b), d in local_cases(board, (i, j)):
                    if a == bit and b != expected:
                        stats["invalid_implications"] += 1
                        failures.append((d, "implication", board.widths[i], board.widths[j]))
                        break
    for out, i, j, code in model.gates:
        pop.require(0 <= out < n and not ((known >> out) & 1), "Repeated output")
        pop.require((known >> i) & (known >> j) & 1, "Unread inputs")
        pop.require(i != j and 0 <= code <= 15, "Invalid gate")
        stats["gates"] += 1
        for (a, b, c), d in local_cases(board, (i, j, out)):
            if (code >> (2*a+b)) & 1 != c:
                stats["invalid_gates"] += 1
                failures.append((d, "gate", board.widths[i], board.widths[j], board.widths[out]))
                break
        known |= 1 << out
    pop.require(known == full, "Incomplete program")
    stats["valid_fixed"] = int(stats["invalid_gates"] == 0)
    stats["valid_adaptive"] = int(not failures)
    return dict(stats), min(failures, default=None)


def evaluate():
    tape = pop.tape_state()
    totals = defaultdict(Counter)
    witnesses = {}
    digest = sha256()

    def record(tag, seed, model, board):
        stats, failure = check_model(model, board)
        totals[tag].update(stats)
        digest.update(repr((tag, seed, board, model, stats, failure)).encode("ascii"))
        if failure:
            witnesses.setdefault(tag, {})[seed] = failure

    for seed in pop.SEEDS:
        for kind, board, rows, _ in pop.cases(seed, tape):
            record("base/"+kind, seed, learner.fit(rows), board)

    for run, seeds in (("challenge", challenge.ORIGINAL), ("repeat", challenge.REPEAT)):
        for seed in seeds:
            board, training, probes, _ = challenge.batches(seed, tape)
            for kind, rows in training.items():
                original = learner.fit(rows)
                record(f"{run}/{kind}/raw", seed, original, board)
                for name, model, _ in challenge.checked(original, rows, probes, digest):
                    record(f"{run}/{kind}/{name}", seed, model, board)
    paths = ("audit.py", "results.json", "challenge.json", "repeat.json", "verification.json")
    return dict(totals=totals, counterexamples=witnesses, models_sha256=digest.hexdigest(),
                tape=pop.receipt(tape), sources={s: sha256((exp.HERE/s).read_bytes()).hexdigest()
                                                for s in paths})


if __name__ == "__main__":
    args = exp.options()
    result = evaluate()
    exp.save(result, exp.HERE/"audit.json", args.write)
    print("condition compiled valid_fixed valid_adaptive invalid_gates invalid_implications")
    for name, row in result["totals"].items():
        print(name, *(row[k] for k in ("models", "valid_fixed", "valid_adaptive",
                                       "invalid_gates", "invalid_implications")))
