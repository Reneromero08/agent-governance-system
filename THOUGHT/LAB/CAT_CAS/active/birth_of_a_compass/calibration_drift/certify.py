"""Challenge verified certificates on matched changes at every severity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import lcm, prod
from random import Random
from runpy import run_path

import bench
from bench import require, pop
import witness

# Load the original case generator by path because the earlier pulse
# implementation also has a module called experiment.
original = run_path(str(bench.HERE/"experiment.py"))["cases"]
METHODS = ("guard", "boundary", "joint")


def fresh(device):
    stream = Random(device.seed+12)
    dims = pop.levels(device.live.widths)
    maximum = lcm(*device.live.widths)
    for offset in (10, 11):
        rng = Random(device.seed+offset)
        for _ in range(32):
            shift = (rng.randrange(1, maximum+1) if offset == 10 else
                     prod(p**rng.randrange(e+1) for p, e in dims))
            order = stream.sample(range(device.model.size), device.model.size)
            swaps = {i: bench.random_swap(device, i, stream) for i in order}
            for name, count in (("clean", 0), ("two", 2), ("eight", 8), ("all", len(order))):
                yield "new_"+name, shift, {i: swaps[i] for i in order[:count]}


def trial(device, controller, method, shift, faults, digest):
    market = bench.Market(device, shift, faults)
    result, log = bench.execute(market, lambda ask: controller(method, ask), digest)
    target = device.live.measure(shift)
    require(set(result.repairs) <= faults.keys(), "False repair")
    require(len(set(result.checked)) == market.costs["reference"], "Reference charges")
    for i in result.checked:
        current = market.laws.get(i, device.laws[i])
        require(bench.rig.hit(device.row, 0, current, (market.anchors[i],)), "Stale certified reading")
    pred = result.prediction
    stats = Counter(market.costs)
    stats.update(cases=1, exact=int(pred == target), wrong=int(pred is not None and pred != target),
                 withheld=int(pred is None), changed=len(faults), repaired=len(result.repairs),
                 fallback=int(result.fallback), full=len(target))
    proof = result.proof
    if proof:
        stats["proofs"] += 1
        stats["bound_attained"] += int(proof.verified)
        stats["lower"] += proof.lower
        stats["pivots"] += proof.pivotal.bit_count()
        if not faults:
            cost = proof.lower if method == "joint" and proof.verified else proof.pivotal.bit_count()
            require(len(result.purchases)+cost == stats["pulses"], "Clean cost drift")
    return stats, result, log


def evaluate():
    earlier = json.loads((bench.HERE/"results.json").read_bytes())
    digest, tape = sha256(), pop.tape_state()
    devices = []
    scores = defaultdict(lambda: defaultdict(Counter))
    examples = {}
    for family in ("historical", "previous", "new"):
        for index in range(12):
            seed = {"historical": 982000+100*index, "previous": 1174000+1000*index,
                    "new": 1281000+1000*index}[family]
            device = bench.setup(index, seed, tape)
            controller = witness.controller(device.model)
            groups = (fresh(device) if family == "new" else
                      original(device, family == "historical", index == 0))
            details = defaultdict(lambda: defaultdict(Counter))
            for group, shift, swaps in groups:
                faults = {j: bench.changed(device, j, other) for j, other in swaps.items()}
                for method in METHODS:
                    stats, answer, log = trial(device, controller, method, shift, faults, digest)
                    scores[group][method].update(stats)
                    details[group][method].update(stats)
                    if method == "joint":
                        if group not in examples or stats["wrong"] and not examples[group]["wrong"]:
                            examples[group] = dict(seed=seed, shift=shift, swaps=sorted(swaps.items()),
                                                   purchases=answer.purchases, queries=log,
                                                   checked=answer.checked, repairs=answer.repairs,
                                                   fallback=answer.fallback, wrong=stats["wrong"],
                                                   proof=answer.proof)
            devices.append(dict(seed=seed, size=device.model.size, scores=details, setup=device.costs))
    for group, methods in earlier["scores"].items():
        for key in ("cases", "exact", "task", "reference", "search", "pulses", "repaired"):
            require(methods["guard"].get(key, 0) == scores[group]["guard"][key], "Earlier price drift")
    primary = (all(s["exact"] == s["cases"] for methods in scores.values() for s in methods.values())
               and all(scores["new_clean"][m]["pulses"] < scores["new_clean"]["guard"]["pulses"]
                       for m in ("boundary", "joint")))
    paths = ("CERTIFICATE.md", "witness.py", "certify.py", "results.json")
    return dict(primary=primary, scores=scores, devices=devices, examples=examples,
                decisions_sha256=digest.hexdigest(), tape=pop.receipt(tape), sources=bench.sources(paths))


if __name__ == "__main__":
    args = bench.options()
    result = evaluate()
    bench.write_or_check(result, "certified.json", args.write)
    print("primary", result["primary"])
    print("group cases guard boundary joint wrong withheld bound_attained fallback search")
    for group, methods in result["scores"].items():
        joint = methods["joint"]
        print(group, joint["cases"], *(row["pulses"] for row in methods.values()),
              *(joint[k] for k in ("wrong", "withheld", "bound_attained", "fallback", "search")))
