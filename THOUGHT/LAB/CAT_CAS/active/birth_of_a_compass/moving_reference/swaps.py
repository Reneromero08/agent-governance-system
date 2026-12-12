"""Measure absolute recovery and find indistinguishable command permutations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B swaps.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random

import align
import counterpart
import lab
from lab import bench, require, pop


def training(device, digest):
    """Reconstruct the purchase made in discovery for each accepted step."""
    prior = lab.Session(device, 0, 0, device.laws, sha256())
    session = lab.Session(device, 0, 0, device.laws, digest)
    cycles = []
    charts = {}
    for i, law in enumerate(device.laws):
        local = align.pulse.Local(device.anchors[i], device.steps[i])

        def recover(ask):
            cycle = tuple(ask(0, align.pulse.comparison(local, d)) for d in range(len(law)+1))
            require(cycle[0] == cycle[-1] == 1 and not any(cycle[1:-1]), "Short stored cycle")
            return cycle[:-1]

        cycles.append(prior.run(i, recover))
        charts[i] = session.run(i, lambda ask: align.chart(len(law), ask, local))
    require(prior.cost["pulses"] <= device.costs["discovery"], "Unfunded training")
    table = tuple(bytes(seq[t % len(seq)] ^ bit for seq, bit in zip(cycles, device.live.flips, strict=True))
                  for t in range(max(map(len, cycles))+1))
    require(table[0] == device.zero, "Orientation drift")
    return table, charts, session.cost


def plan_for(device, table, original, full):
    def consult(i, target):
        old = original[i]
        observed = [r[target] for r in table[:len(old.effects)]]
        return align.protection(old, observed)

    return align.select(device.model, device.zero, table, full, consult)


def trial(device, session, original, table, plan, budget):
    acquired = {}
    messages = []
    for i in sorted(set(plan.witnesses)):
        size = len(session.laws[i])
        current = session.run(i, lambda ask: align.chart(size, ask))
        acquired[i] = tuple(align.candidates(original[i], current, budget))

    def consult(i, group):
        answers = frozenset(tuple(tuple(table[t][j] for j in group) for t in pair)
                            for pair in acquired[i])
        messages.append((i, group, answers))
        return answers

    result = align.predict(device.model, plan, consult)
    history = iter(messages)

    def replay(i, group):
        j, saved, answers = next(history)
        require(i == j and group == saved, "Different local query")
        return answers

    require(align.predict(device.model, plan, replay) == result and next(history, None) is None,
            "Replay failure")
    truth = tuple(device.live.measure(x) for x in session.shifts)
    return result, Counter(session.cost, cases=1, correct=int(result == truth),
                           wrong=int(result is not None and result != truth), withheld=int(result is None))


def change(laws, budget, rng):
    altered = []
    for law in laws:
        updated = list(law)
        for _ in range(budget):
            j, k = rng.sample(range(len(law)), 2)
            updated[j], updated[k] = updated[k], updated[j]
        altered.append(tuple(updated))
    return tuple(altered)


def evaluate():
    tape, digest = pop.tape_state(), sha256()
    details, totals, setup = [], defaultdict(lambda: defaultdict(Counter)), Counter()
    for index in range(12):
        device = lab.setup(index, 1681000+1000*index, tape)
        table, old, extra = training(device, digest)
        entry = dict(seed=device.seed, size=device.model.size, costs=device.costs, archive=extra, plans={})
        setup.update(device.costs)
        setup["chart_pulses"] += extra["pulses"]
        uniform = Random(device.seed+10)
        cases = [tuple(uniform.randrange(1, device.period+1) for _ in range(2)) for _ in range(4)]
        for name in ("essential", "full"):
            rng = Random(device.seed+11)
            full = name == "full"
            plan = plan_for(device, table, old, full)
            stats = defaultdict(Counter)
            for label, limit in (("stable", 0), ("single", 1), ("limit", plan.bound)):
                for r, d in cases:
                    laws = change(device.laws, limit, rng)
                    session = lab.Session(device, r, d, laws, digest)
                    _, scores = trial(device, session, old, table, plan, limit)
                    stats[label].update(scores)
                    totals[name][label].update(scores)

            report, pair = counterpart.worlds(device, align.inventory(device.model, full))
            seen = []
            for (r, d), laws in pair:
                session = lab.Session(device, r, d, laws, sha256())
                result, scores = trial(device, session, old, table, plan, max(report["radii"]))
                stats["twins"].update(scores)
                totals[name]["twins"].update(scores)
                seen.append((result, session.digest.hexdigest()))
            require(seen[0] == seen[1], "Twin transcripts or decisions differ")
            report["trace"] = seen[0][1]
            report["sharp"] = max(report["radii"]) == plan.bound+1
            entry["plans"][name] = dict(bound=plan.bound, witnesses=len(set(plan.witnesses)),
                support=[(device.live.widths[g[-1]], device.live.widths[i], d)
                         for g, i, d in zip(plan.groups, plan.witnesses, plan.distances, strict=True)],
                obstruction=report, scores=stats)
        details.append(entry)
    primary = (all(v["correct"] == v["cases"] for methods in totals.values()
                   for name, v in methods.items() if name != "twins") and
               all(t["obstruction"]["sharp"] and t["scores"]["twins"]["withheld"] == 2
                   for entry in details for t in entry["plans"].values()))
    names = ("SWAPS.md", "swaps.py", "align.py", "counterpart.py", "families.json")
    return dict(primary=primary, setup=setup, scores=totals, devices=details,
                decisions_sha256=digest.hexdigest(), tape=pop.receipt(tape), sources=lab.sources(names))


if __name__ == "__main__":
    args = bench.options()
    data = evaluate()
    lab.save(data, "radius.json", args.write)
    print("primary", data["primary"], "setup", data["setup"])
    for name, groups in data["scores"].items():
        print(name, dict(groups))
        for entry in data["devices"]:
            plan = entry["plans"][name]
            proof = plan["obstruction"]
            print(entry["seed"], plan["bound"], proof["radii"], proof["component"], proof["scale"],
                  proof["different"], proof["sharp"])
