"""Compare the nine and ten reply policies on identical calibration and task transcripts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B frontier.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from collections import Counter
from hashlib import sha256
import json

from discovery import infer, learn
from exclusion import certificate
from nine import easy, profiles, search
from profile_audit import exclusions, overlaps, witnesses
from quotient import compile_nine, layout
from retarget import align, build, route, shorten
from route_audit import audit_tree
from selection import compile_plan
from matched import challenge
from routing import replay, score
from apparatus_tasks import Bench, HERE, Task, bench, pop, require


def sources():
    names = ("routes.json", "frontier.py", "nine.py", "quotient.py", "profile_audit.py",
             "exclusion.py", "matched.py")
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def evaluate():
    inputs = sources()
    old = json.loads((HERE/"routes.json").read_bytes())
    common = json.loads((HERE/"common.json").read_bytes())
    for src in (old, common):
        for name, expected in src["sources"].items():
            require(sha256((HERE/name).read_bytes()).hexdigest() == expected, name)
    shapes = [h for n in range(4) for h in profiles(n)]
    rows = certificate([h for h in shapes if not easy(h)])
    lower = exclusions(rows)
    trees = {h: search(h) for h in shapes if easy(h)}
    upper = witnesses(trees)
    print(lower, upper, flush=True)

    base = build(json.loads((HERE.parent/"fault_depth/adaptive.json").read_bytes())["policy"])
    rig = Bench()
    matrix, calibration = rig.calibrate()
    require(sha256(b"".join(matrix)).hexdigest() == common["symbols_sha256"], "Different letters")
    g = infer(matrix)
    chart = align(g)
    projectors = overlaps(g, chart)
    totals, groups, pulse, cases, seen = Counter(), {}, {}, [], set()
    for index, prior in enumerate(common["cases"]):
        n = prior["gates"]
        task = Task(rig, n, index)
        yes, _, _, log = learn(g, 64, task.act)
        plan = compile_plan(g, yes)
        extra, _ = layout(chart, plan)
        limit = 9 if easy(extra) else 10
        fixed = shorten(route(base, chart, plan), matrix, yes)
        candidate = shorten(compile_nine(trees, chart, plan), matrix, yes) if limit == 9 else fixed
        raw, = rig.store((json.dumps(candidate, separators=(",", ":")).encode(),))
        tree = json.loads(raw)
        audit = audit_tree(tree, matrix, yes, plan.additions)
        oldcase = old["cases"][index]
        record = bytes(v for row in log for v in row)
        require(sha256(record+json.dumps(plan).encode()).hexdigest() == prior["sha256"] and
                digest(fixed) == oldcase["tree_sha256"], "Changed baseline")
        stats, paths = score(rig, tree, plan.additions, task.oracle())
        previous = oldcase["results"]
        worst = max(len(row[-1]) for row in paths)
        require(worst <= limit and stats["assignments"] == previous["assignments"]
                and stats["paths"] == audit["settings_at_stops"], "Incomplete coverage")
        stats.update(previous_clean=previous["clean_replies"], previous_replies=previous["replies"],
                     previous_max=10, actual_max=worst, shortened=int(worst < 10))
        category = min(3, len(extra)), limit
        if index % 16 == 0 or category not in seen:
            pulse[index] = replay(rig, tree, plan.additions, paths, index)
        seen.add(category)
        groups.setdefault(limit, Counter()).update(stats)
        totals.update(stats)
        cases.append(dict(index=index, hard=extra, bound=limit, maximum=worst,
                          tree_sha256=digest(tree), clean=stats["clean_replies"]))
    matched = challenge(rig, g, chart, trees, base)
    require(matched["by_mutual"] == projectors["mutual"], "Wrong measured split")
    print(matched["totals"], flush=True)
    require(totals["assignments"] == old["totals"]["assignments"] and
            totals["added"] == old["totals"]["added"] and inputs == sources(), "Drift")
    return dict(sources=inputs, disproofs=rows, exclusions=lower, witnesses=upper,
                trees=[dict(hard=h, sha256=digest(t)) for h, t in trees.items()],
                projectors=projectors, matched=matched, totals=totals, by_bound=groups,
                cases=cases, pulse=pulse,
                tape=pop.receipt(rig.tape), calibration=calibration, probes_sha256=rig.digest.hexdigest())


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    print(result["totals"], result["by_bound"], result["projectors"], result["tape"])
    bench.write_or_check(result, str(HERE/"frontier.json"), opts.write)
