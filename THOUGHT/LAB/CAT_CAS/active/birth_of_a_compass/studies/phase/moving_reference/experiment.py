"""Which original and relative rows are identified by two moving preparations?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import median_low

import lab
from lab import bench, pop, require
import oracle


def paired(device, memory):
    shifts, laws = oracle.transform(device, device.laws, (0, 0), device.period-1)
    first = lab.Session(device, 0, 0, device.laws, sha256())
    second = lab.Session(device, *shifts, laws, sha256())
    before, after = (lab.observe(s, memory) for s in (first, second))
    require(before == after and first.digest.digest() == second.digest.digest(), "Twin leak")
    target = device.live.measure(shifts[1])
    changed = [m for m, a, b in zip(device.live.widths, device.zero, target, strict=True) if a != b]
    return dict(seed=device.seed, original=0, changed=shifts[1], differing=sorted(changed),
                identical=first.digest.hexdigest(), pulses_each=first.cost["pulses"])


def score(session, old, memory):
    target = session.device.live.measure
    r, d = session.shifts
    market = lab.OldMarket(session)
    baseline, _ = bench.execute(market, lambda ask: old("joint", ask), session.digest)
    answer = lab.observe(session, memory)
    count = oracle.audit(session, answer)
    stats = Counter(session.cost)
    stats.update(cases=1, axes=count, buttons=len(target(r)),
                 relative=int(answer.relative == target(d-r)),
                 prior_relative=int(baseline.prediction == target(d-r)),
                 prior_absolute=int(baseline.prediction == target(d)),
                 prior_repairs=len(baseline.repairs), prior_pulses=market.costs["pulses"],
                 dependent=int(answer.sizes[0]*answer.sizes[1] > answer.sizes[2]))
    for key, x, bounds in zip(("reset", "task"), (r, d), answer.bounds, strict=True):
        fixed = [(a, truth) for a, b, truth in zip(*bounds, target(x), strict=True) if a == b]
        stats[key+"_fixed"] = len(fixed)
        stats[key+"_wrong"] = sum(a != truth for a, truth in fixed)
        stats[key+"_whole"] = int(bounds[0] == bounds[1])
    return stats, answer


def evaluate():
    tape, digest = pop.tape_state(), sha256()
    scores, sizes = defaultdict(Counter), defaultdict(list)
    setup = Counter()
    examples, twins, details = {}, [], []
    for index in range(12):
        device = lab.setup(index, 1581000+1000*index, tape)
        old = lab.witness.controller(device.model)
        memory, cost = lab.remember(device, digest)
        setup.update(device.costs)
        setup["memory_pulses"] += cost["pulses"]
        twins.append(paired(device, memory))
        record = defaultdict(Counter)
        for name, r, d, laws in lab.cases(device):
            session = lab.Session(device, r, d, laws, digest)
            stats, answer = score(session, old, memory)
            scores[name].update(stats)
            record[name].update(stats)
            sizes[name].append(answer.sizes)
            if name not in examples:
                examples[name] = dict(seed=device.seed, reset=r, task=d, sizes=answer.sizes,
                                      axes=answer.axes, relative=list(answer.relative))
            if name == "moving_unchanged":
                previous = answer
            if name == "moving_reshuffled":
                require(previous == answer, "Wiring leak")
        details.append(dict(seed=device.seed, scores=record, training=cost))
    counts = {name: [dict(low=min(seq), median_lower=median_low(seq), high=max(seq))
                     for seq in zip(*rows)] for name, rows in sizes.items()}
    primary = all(row["relative"] == row["cases"] and not row["reset_wrong"] and
                  not row["task_wrong"] for row in scores.values())
    names = ("PROTOCOL.md", "lab.py", "observer.py", "experiment.py", "oracle.py",
             "../calibration_drift/speed.json")
    return dict(primary=primary, scores=scores, sizes=counts, setup=setup, devices=details,
                examples=examples, reflected=twins, word_test=oracle.word_test(),
                decisions_sha256=digest.hexdigest(), tape=pop.receipt(tape), sources=lab.sources(names))


if __name__ == "__main__":
    args = bench.options()
    data = evaluate()
    lab.save(data, "families.json", args.write)
    print("primary", data["primary"], "setup", data["setup"])
    for name, row in data["scores"].items():
        print(name, dict(row), data["sizes"][name])
    print("reflected differences", [len(t["differing"]) for t in data["reflected"]])
    print(data["word_test"])
