"""Recover the joint calibration family for an operation that might be shifted.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random

import shifted_lab as lab
from shifted_lab import boundary, bench, pop, require, swaps
import counterpart
import equivalence
import identities


def old_pairs(device, start):
    if start == 1681000:
        yield counterpart.worlds(device, range(device.model.size))[1]
    elif start == 1781000:
        for name, pair in boundary.paired_cases(device):
            if name != "silent":
                yield pair
    else:
        raise ValueError(start)


def fresh_conditions(device):
    shifts, rng, biases = (Random(device.seed+k) for k in (10, 11, 12))
    for _ in range(4):
        x = tuple(shifts.randrange(device.period) for _ in range(2))
        laws = swaps.change(device.laws, 8, rng)
        for name, offset in (("zero", 0), ("32", 32), ("half", device.period//2),
                             ("arbitrary", biases.randrange(device.period))):
            yield "random_"+name, x, laws, offset


def score(device, plan, compiled, x, laws, c):
    trial = lab.Instrument(device, x, laws, c)
    family = lab.purchase(trial, plan, compiled)
    verdict = identities.verdict(family, device.zero)
    truth = equivalence.verify(trial, c, family)
    faithful = c % device.period == 0
    require((truth[2] == device.zero) == faithful, "Bad reference")
    stats = Counter(trial.cost)
    stats.update(cases=1, exact=1, joint_tie=int(len(family) == 2),
                 row_tie=int(len({t[:2] for t in family}) > 1),
                 identity_tie=int(len({t[2] for t in family}) > 1),
                 false_certificate=int(verdict == "faithful" and not faithful),
                 false_accusation=int(verdict == "faulty" and faithful))
    stats[verdict] += 1
    return stats, (trial.digest.digest(), family, verdict)


def evaluate():
    digest, tape = sha256(), pop.tape_state()
    totals = defaultdict(Counter)
    setup, checks, records = Counter(), Counter(), []
    for start in (1681000, 1781000, 1881000):
        for index in range(12):
            device, plan, compiled, cost = lab.train(index, start+1000*index, tape, digest)
            setup.update(cost)
            scores = defaultdict(Counter)

            def run(label, x, laws, c):
                result, trace = score(device, plan, compiled, x, laws, c)
                scores[label].update(result)
                totals[label].update(result)
                digest.update(trace[0])
                for choice in trace[1]:
                    for row in choice:
                        digest.update(row)
                return trace

            if start == 1881000:
                for condition in fresh_conditions(device):
                    run(*condition)
            else:
                h = device.period//2
                offsets = {"zero": 0, "32": 32, "half": h, "half_plus_32": h+32, "one": 1}
                for (x, first), (y, second) in old_pairs(device, start):
                    results = {c: run(name, y, second, c) for name, c in offsets.items()}
                    for label, c in offsets.items():
                        left = run(label, x, first, c)
                        other, changed, twin_c = equivalence.change(device, first, x, c)
                        require((other, changed) == (y, second), "Original twin mismatch")
                        require(left == results[twin_c], "Changed transcript or answer")
                        checks["matched_pairs"] += 1
                        checks["trees"] += equivalence.trees(device, x, c, y, twin_c)
            records.append(dict(seed=device.seed, scores=scores))

    overall = sum(totals.values(), Counter())
    primary = (overall["exact"] == overall["cases"] == 912 and
               not overall["false_certificate"] and not overall["false_accusation"] and
               checks["matched_pairs"] == 360 and checks["trees"] == 360*550 and
               totals["32"]["faulty"] == totals["zero"]["open"] == totals["half"]["open"] == 144)
    files = ("PROTOCOL.md", "experiment.py", "identities.py", "shifted_lab.py",
             "equivalence.py", "../moving_reference/verification.json")
    return dict(primary=primary, checks=checks, total=overall, setup=setup,
                scores=totals, records=records, results_sha256=digest.hexdigest(),
                tape=pop.receipt(tape), sources=lab.sources(files))


if __name__ == "__main__":
    args = bench.options()
    report = evaluate()
    lab.save(report, "identity.json", args.write)
    print(report["primary"], report["checks"], report["total"], report["setup"])
    for group, stats in report["scores"].items():
        print(group, stats)
