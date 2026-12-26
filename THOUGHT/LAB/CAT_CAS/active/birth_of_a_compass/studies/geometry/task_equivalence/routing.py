"""Deploy the short decision trees against every single-copy error, then replay through pulses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routing.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from collections import Counter
from hashlib import sha256
import json
from random import Random

from discovery import infer, learn
from selection import compile_plan
from retarget import align, build, route, shorten
from route_audit import audit_tree, verify
from apparatus_tasks import Bench, HERE, Task, bench, pop, require


def sources():
    names = ("common.json", "../fault_depth/adaptive.json", "retarget.py",
             "route_audit.py", "routing.py")
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def play(tree, read):
    log = []
    while not isinstance(tree, int):
        p, j, mask, low, high = tree
        b = read(p, j, mask)
        require(b in (0, 1), "Nonbinary answer")
        log.append((p, j, mask, b))
        tree = (low, high)[b]
    return tree, tuple(log)


def score(rig, tree, added, truth):
    """Explicitly enumerate every installed fault, including off-path faults."""
    copies = [(p, j) for p in range(31) for j in range(3+int(p in added))]
    stats, paths = Counter(), []
    for x in range(62):
        for bad in [None]+copies:
            command, log = play(tree, lambda p, j, c: rig.reference(x, p, c) ^ ((p, j) == bad))
            require(truth[x] >> command & 1, "Wrong command in hidden world")
            stats.update(assignments=1, replies=len(log))
            stats["depth_"+str(len(log))] += 1
            if bad is None:
                straight = log
                used = {q[:2] for q in log}
                stats.update(clean_replies=len(log), clean=1, full_replies=len(copies))
            elif bad not in used:
                require(log == straight, "Unused fault changed path")
                continue
            else:
                require(log != straight, "Contacted fault had no effect")
            paths.append((x, bad, command, log))
    stats.update(tasks=1, added=len(added), paths=len(paths),
                 path_replies=sum(len(path[-1]) for path in paths))
    return stats, paths


def replay(rig, tree, additions, paths, index):
    members, setup = rig.install(additions, index)
    rng, totals = Random(2781000+index), [Counter(), Counter()]
    for x, bad, command, log in paths:
        def read(p, j, mask):
            invert = (p, j) == bad
            out = rig.fire(members, x, p, j, mask, rng, totals, invert)
            if invert:
                require(out[0] != out[1], "Failed physical inversion")
            return out[-1]

        require(play(tree, read) == (command, log), "Pulse path mismatch")
    require(totals[0]["replies"] == sum(len(row[-1]) for row in paths) and
            totals[1]["replies"] == len(paths)-62, "Wrong pulse bill")
    return dict(registrations=setup, paths=len(paths), honest_including_controls=totals[0],
                inversions=totals[1])


def deploy(rig, g, chart, template, n, index, prior):
    task = Task(rig, n, index)
    yes, _, _, log = learn(g, 64, task.act)
    record = bytes(v for row in log for v in row)
    plan = compile_plan(g, yes)
    raw = route(template, chart, plan)
    audit_tree(raw, g.symbols, yes, plan.additions)
    tree = shorten(raw, g.symbols, yes)
    payload, = rig.store((json.dumps(tree, separators=(",", ":")).encode(),))
    tree = json.loads(payload)
    audit = audit_tree(tree, g.symbols, yes, plan.additions)
    # Only after compilation compare with the old study and open the task oracle.
    require(sha256(record+json.dumps(plan).encode()).hexdigest() == prior["sha256"],
            "Different decisions or training purchases")
    truth = task.oracle()
    stats, paths = score(rig, tree, plan.additions, truth)
    require(stats["assignments"] == prior["results"]["correct"] and
            stats["paths"] == audit["settings_at_stops"], "Coverage")
    raw_cost = sum(len(play(raw, lambda p, j, c: rig.reference(x, p, c))[1]) for x in range(62))
    require(stats["clean_replies"] <= raw_cost, "Early exit increased depth")
    stats.update(uncut_clean_replies=raw_cost)
    stats.update(audit)
    return stats, sha256(payload).hexdigest(), paths, tree, plan.additions


def evaluate():
    files = sources()
    previous = json.loads((HERE/"common.json").read_bytes())
    for name, expected in previous["sources"].items():
        require(sha256((HERE/name).read_bytes()).hexdigest() == expected, name)
    original = json.loads((HERE.parent/"fault_depth/adaptive.json").read_bytes())["policy"]
    template = build(original)
    certificate = verify(original, template)
    rig = Bench()
    matrix, cost = rig.calibrate()
    g = infer(matrix)
    chart = align(g)
    aggregate, details, pulse, cases = Counter(), {}, {}, []
    for index, prior in enumerate(previous["cases"]):
        n = prior["gates"]
        stats, digest, paths, tree, added = deploy(rig, g, chart, template, n, index, prior)
        if index % 16 == 0:
            pulse[n] = replay(rig, tree, added, paths, index)
        details.setdefault(n, Counter()).update(stats)
        aggregate.update(stats)
        cases.append(dict(gates=n, index=index, tree_sha256=digest, results=stats))
    require(aggregate["tasks"] == 112 and aggregate["added"] == previous["totals"]["added"]
            and aggregate["assignments"] == previous["totals"]["cases"], "Coverage")
    require(files == sources(), "Changed inputs")
    return dict(sources=files, certificate=certificate, totals=aggregate, details=details,
                cases=cases, pulse=pulse, tape=pop.receipt(rig.tape), calibration=cost,
                probes_sha256=rig.digest.hexdigest())


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    print(result["certificate"], result["totals"], result["tape"])
    bench.write_or_check(result, str(HERE/"routes.json"), opts.write)
