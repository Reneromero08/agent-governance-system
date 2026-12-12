"""Compare disjoint certificates against full chart acquisition.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B vote_trials.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import prod
from random import Random

import align
import counterpart
import lab
from lab import bench, pop, require
import swaps
import votes


def compile_all(old, table, plan, budget):
    services = {}
    for i, group in zip(plan.witnesses, plan.groups, strict=True):
        signals = tuple(tuple(row[j] for row in table[:len(old[i].effects)]) for j in group)
        services[i, group] = votes.compile_service(old[i], signals, budget)
    return services


def trial(session, plan, services, budget):
    device = session.device
    receipts, messages = {}, []

    def ask(i, group):
        service = services[i, group]
        depths = None
        if service is not None:
            depths, trace = session.run(i, lambda fire: votes.interrogate(service, fire))
            receipts[i, group] = trace
        messages.append((i, group, depths))
        return depths

    def read(f):
        return votes.read(device.model, device.zero, plan, budget, f)

    result = read(ask)
    history = iter(messages)

    def replay(i, group):
        saved_i, saved_group, depths = next(history)
        require(i == saved_i and group == saved_group, "Unstable request")
        return depths

    require(read(replay) == result and next(history, None) is None, "Incomplete replay")
    truth = tuple(device.live.measure(x) for x in session.shifts)
    spent = session.cost["pulses"]
    limit = sum(2*services[key].tree.cost for key in receipts)
    require(spent <= limit, "Overspent worst-case pulse allowance")
    wrong = result is not None and result != truth
    results = Counter(session.cost, cases=1, correct=int(result == truth), wrong=int(wrong),
                      withheld=int(result is None), ceiling=limit, questions=0, dissent=0)
    for trace in receipts.values():
        for _, _, replies in trace:
            results["questions"] += 1
            results["dissent"] += int(len(set(replies)) > 1)
    return results, receipts, result


def adversary(device, services, budget):
    """Exchange one label across adjacent ballots for the old top-level hit."""
    key, = [k for k in services if device.live.widths[k[1][-1]] == 64]
    i, group = key
    test = services[key].questions[-1]
    require(test.prefix == 0, "Expected full-width test")
    altered = list(device.laws)
    local = list(altered[i])
    for j in range(0, 2*budget, 2):
        x, y = (test.words[t][0] for t in (j, j+1))
        local[x], local[y] = local[y], local[x]
    altered[i] = tuple(local)
    require(align.distance(device.laws[i], local) == budget, "Attack spent wrong budget")
    return tuple(altered), key


def eligible_cases(device, plan):
    uniform = Random(device.seed+10)
    rng = Random(device.seed+11)
    cases = [tuple(uniform.randrange(1, device.period+1) for _ in range(2)) for _ in range(4)]
    for label, budget in (("stable", 0), ("single", 1), ("limit", plan.bound)):
        for r, d in cases:
            yield label, budget, r, d, swaps.change(device.laws, budget, rng)

    dims = pop.levels(device.live.widths)
    shifts = Random(device.seed+20)
    rng = Random(device.seed+21)

    def draw():
        return prod(p**shifts.randrange(depth+1) for p, depth in dims)

    for _ in range(8):
        yield "rich", plan.bound, draw(), draw(), swaps.change(device.laws, plan.bound, rng)


def measure(device, full, table, old, digest, baseline):
    plan = swaps.plan_for(device, table, old, full)
    require(plan.bound == baseline["bound"], "Prior budget changed")
    services = {b: compile_all(old, table, plan, b) for b in (0, 1, plan.bound)}
    stats = defaultdict(Counter)
    peak = 0
    for label, budget, r, d, laws in eligible_cases(device, plan):
        session = lab.Session(device, r, d, laws, digest)
        scores, _, _ = trial(session, plan, services[budget], budget)
        stats[label].update(scores)
        if label == "limit":
            peak = max(peak, scores["pulses"])

    strongest = services[plan.bound]
    missing = sum(v is None for v in strongest.values())
    attack = None
    if not missing:
        altered, key = adversary(device, strongest, plan.bound)
        session = lab.Session(device, 1, 0, altered, digest)
        scores, traces, _ = trial(session, plan, strongest, plan.bound)
        stats["attack"].update(scores)
        attack, = [seq for side, pos, seq in traces[key] if side == align.TASK and pos == len(key[1])-1]
        require(attack == (0,)*(2*plan.bound)+(1,)*(2*plan.bound+1), "Unexpected targeted votes")

    report, worlds = counterpart.worlds(device, align.inventory(device.model, full))
    require(report["unit"] == baseline["obstruction"]["unit"], "Different twins")
    for label, budget in (("honest", max(report["radii"])), ("understated", plan.bound)):
        seen = []
        for (r, d), laws in worlds:
            session = lab.Session(device, r, d, laws, sha256())
            scores, _, result = trial(session, plan, strongest, budget)
            stats[label].update(scores)
            seen.append((session.digest.hexdigest(), result))
        require(seen[0] == seen[1], "Twin leak")
        digest.update(bytes.fromhex(seen[0][0]))
    return dict(scores=stats, max_limit=peak, attack=attack, missing=missing,
                ceiling=2*sum(s.tree.cost for s in strongest.values() if s is not None))


def evaluate():
    prior = json.loads((lab.HERE/"radius.json").read_bytes())
    tape, digest = pop.tape_state(), sha256()
    devices, totals = [], defaultdict(lambda: defaultdict(Counter))
    for index, previous in enumerate(prior["devices"]):
        device = lab.setup(index, 1681000+1000*index, tape)
        table, old, extra = swaps.training(device, digest)
        require((device.seed, device.costs, extra) == (previous["seed"], previous["costs"], previous["archive"]),
                "Nonmatching preparation")
        results = {}
        for name in ("essential", "full"):
            results[name] = measure(device, name == "full", table, old, digest, previous["plans"][name])
            for label, scores in results[name]["scores"].items():
                totals[name][label].update(scores)
        devices.append(dict(seed=device.seed, results=results))

    # discovery already includes each single-pulse anchor search.
    shared = prior["setup"]["discovery"] + prior["setup"]["chart_pulses"]
    require(pop.receipt(tape) == prior["tape"], "Training discrepancy")
    comparison = {}
    primary = True
    for name, stats in totals.items():
        before = prior["scores"][name]["limit"]["pulses"]
        after = stats["limit"]["pulses"]
        comparison[name] = dict(before=before, after=after, setup=shared, fraction=after/before,
                                setup_included=(shared+after)/(shared+before),
                                max_observed=max(d["results"][name]["max_limit"] for d in devices),
                                max_ceiling=max(d["results"][name]["ceiling"] for d in devices))
        primary &= (after*20 < before and
                    all(stats[k]["correct"] == stats[k]["cases"] == len(devices)*n
                        for k, n in (("stable", 4), ("single", 4), ("limit", 4), ("rich", 8), ("attack", 1))) and
                    stats["honest"]["withheld"] == len(devices)*2)
    names = ("VOTES.md", "votes.py", "vote_trials.py", "radius.json")
    return dict(primary=primary, devices=devices, scores=totals, comparison=comparison,
                decisions_sha256=digest.hexdigest(), sources=lab.sources(names), tape=pop.receipt(tape))


if __name__ == "__main__":
    args = bench.options()
    data = evaluate()
    lab.save(data, "votes.json", args.write)
    print("primary", data["primary"])
    for name, summary in data["comparison"].items():
        print(name, summary)
        for label, stats in data["scores"][name].items():
            print(label, dict(stats))
