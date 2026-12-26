"""Matched prices, faults and negative controls for an anonymous Compass.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from math import lcm, prod
from random import Random

import bench
from bench import require, pop
import guard

METHODS = ("frozen", "guard", "cover")


def cases(device, historical, stress):
    n = device.model.size
    if historical:
        for multiplier in (1, 59):
            shift = prod(bench.rig.P)*multiplier
            yield "historical_clean", shift, {}
            swaps = [bench.reverse_task(device, i, shift) for i in range(n)]
            for i, other in enumerate(swaps):
                yield "historical_single", shift, {i: other}
            if stress and multiplier == 1:
                for i, j in combinations(range(n), 2):
                    yield "historical_double", shift, {i: swaps[i], j: swaps[j]}
        return
    mixer = Random(device.seed+12)
    dims = pop.levels(device.live.widths)
    period = lcm(*device.live.widths)
    for offset, name in ((10, "ordinary"), (11, "rich")):
        rng = Random(device.seed+offset)
        for _ in range(32):
            shift = (rng.randrange(1, period+1) if name == "ordinary" else
                     prod(p**rng.randrange(e+1) for p, e in dims))
            yield name+"_clean", shift, {}
            i = mixer.randrange(n)
            yield name+"_single", shift, {i: bench.random_swap(device, i, mixer)}


def trial(device, controller, method, digest, shift, faults, target, raw):
    market = bench.Market(device, shift, faults)
    result, reports = bench.execute(market, lambda ask: controller(method, ask), digest)
    require(set(result.repairs) <= faults.keys(), "False repair")
    for i in result.repairs:
        require(bench.rig.hit(device.row, 0, faults[i], (market.anchors[i],)), "Unrepaired site")
    pred = result.prediction
    stats = Counter(market.costs)
    stats.update(cases=1, exact=int(pred == target), wrong=int(pred is not None and pred != target),
                 withheld=int(pred is None), literal_exact=int(pred == raw), full=len(target),
                 changed=len(faults), repaired=len(result.repairs),
                 silent=len(faults)-len(result.repairs), fallback=int(result.fallback),
                 changed_bits=sum(x != y for x, y in zip(raw, target, strict=True)),
                 provisional=len(result.purchases), alternatives=result.alternatives,
                 planned=len(result.checks), shared=sum(t.kind == guard.TASK for t in result.checks))
    if pred is not None:
        stats["wrong_bits"] = sum(x != y for x, y in zip(pred, target, strict=True))
    return stats, result, reports


def record(result, reports, device, shift, swaps, target):
    return dict(seed=device.seed, shift=shift, swaps=sorted(swaps.items()),
                purchases=list(result.purchases), checks=list(result.checks),
                alternatives=result.alternatives, repairs=result.repairs,
                wrong_at=[i for i, b in enumerate(result.prediction or ()) if target[i] != b],
                answers=reports)


def evaluate():
    tape, digest = pop.tape_state(), sha256()
    scores = defaultdict(lambda: defaultdict(Counter))
    devices, examples = [], {}
    for historical in (True, False):
        for i in range(12):
            seed = 982000+100*i if historical else 1174000+1000*i
            device = bench.setup(i, seed, tape)
            controller = guard.controller(device.model)
            local = defaultdict(lambda: defaultdict(Counter))
            for group, shift, swaps in cases(device, historical, i == 0):
                faults = {j: bench.changed(device, j, other) for j, other in swaps.items()}
                target = device.live.measure(shift)
                raw = bytes(bench.rig.hit(device.row, shift, faults.get(j, law), (device.anchors[j],))
                            ^ device.live.flips[j] for j, law in enumerate(device.laws))
                for method in METHODS:
                    stats, result, reports = trial(device, controller, method, digest,
                                                   shift, faults, target, raw)
                    scores[group][method].update(stats)
                    local[group][method].update(stats)
                    if method != "cover":
                        continue
                    if stats["wrong"] and group not in examples:
                        examples[group] = record(result, reports, device, shift, swaps, target)
                    if group == "historical_clean" and "first" not in examples:
                        examples["first"] = record(result, reports, device, shift, swaps, target)
                    if group == "historical_single" and stats["repaired"] and "repair" not in examples:
                        examples["repair"] = record(result, reports, device, shift, swaps, target)
            devices.append(dict(seed=seed, size=device.model.size, setup=device.costs, scores=local))
    clean = [s for g, s in scores.items() if g.endswith("_clean")]
    positive = [s for g, s in scores.items() if not g.endswith("_double")]
    primary = (all(s["cover"]["exact"] == s["cover"]["cases"] for s in positive)
               and sum(s["cover"]["pulses"] for s in clean) < sum(s["guard"]["pulses"] for s in clean))
    pinned = ("PROTOCOL.md", "guard.py", "bench.py", "experiment.py", "../blind_refinement/reuse.json")
    return dict(primary=primary, scores=scores, examples=examples, devices=devices,
                tape=pop.receipt(tape), decisions_sha256=digest.hexdigest(), sources=bench.sources(pinned))


if __name__ == "__main__":
    args = bench.options()
    data = evaluate()
    bench.write_or_check(data, "results.json", args.write)
    print("primary", data["primary"])
    fields = ("cases", "exact", "wrong", "withheld", "repaired", "literal_exact", "pulses",
              "reference", "task", "search", "full")
    print("group method", *fields)
    for group, methods in data["scores"].items():
        for name, stats in methods.items():
            print(group, name, *(stats[k] for k in fields))
