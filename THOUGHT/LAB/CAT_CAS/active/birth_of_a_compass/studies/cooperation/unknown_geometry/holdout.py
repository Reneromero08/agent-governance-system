"""Try to break two summaries that fit the smaller apparatus. Verify both costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B holdout.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from partitions import compile_tree
from deeper import HERE, build_solver, cut, histogram, recover, sample, selection
from shared import check_policy, compare, signals
from solver import run
from rejections import demand
from panels import Bench, bench, pop


def sources():
    files = ("proof.json", "HOLDOUT.md", "holdout.py", "deeper.py", "shared.py",
             "policies.rs", "partitions.py", "census.json", "solver.py", "rejections.py")
    return {f: sha256((HERE/f).read_bytes()).hexdigest() for f in files}


def columns(shape):
    if shape == ".":
        return [()]
    from deeper import split
    a, b = split(shape)
    return [tuple(sorted(p+(y.count("."),))) for x, y in ((a, b), (b, a)) for p in columns(x)]


def buckets(keys, prices):
    sets = defaultdict(list)
    for shape, value in keys.items():
        sets[value].append(shape)
    mixed = [sorted(g) for g in sets.values() if len({prices[t] for t in g}) > 1]
    by_size = Counter(g[0].count(".") for g in mixed)
    return dict(groups=len(sets), collisions=sum(len(g) > 1 for g in sets.values()),
                mixed=len(mixed), sizes=by_size, disagreements=sorted(mixed, key=lambda g: (len(g[0]), g)))


def evaluate():
    files = sources()
    old = json.loads((HERE/"census.json").read_bytes())["census"]
    costs = {s: d for s, (_, d) in old.items()}
    baseline = dict(shallow=buckets({s: cut(s) for s in old}, costs),
                    frequencies=buckets({s: tuple(sorted(columns(s))) for s in old}, costs))
    demand(baseline["shallow"]["groups"] == 1596 and not baseline["shallow"]["mixed"] and
           baseline["frequencies"]["collisions"] == 6 and not baseline["frequencies"]["mixed"],
           "Old summaries not reproduced")
    sample_set, full = selection()
    shapes = sorted(sample_set, key=lambda t: (len(t), t))
    binary, source = build_solver()
    rig = Bench(2996000)
    mats, charts, prices, bags = {}, {}, {}, defaultdict(list)
    for k, shape in enumerate(shapes):
        matrix = rig.store(sample(shape, 2996000+k))
        chart = recover(matrix)
        demand(chart.shape == shape and histogram(matrix) == sample_set[shape], "Wrong calibration")
        mats[shape], charts[shape] = matrix, chart
        bags[histogram(matrix)].append(shape)
    print("Calibrated", len(mats), "panels", flush=True)
    stats, certificates = Counter(), {}
    for n in range(1, 26):
        batch = [s for s in shapes if s.count(".") == n]
        if not batch:
            continue
        plans, certificates[n] = run(binary, sorted(charts[s].shape for s in batch))
        for shape in batch:
            d, words = plans[shape]
            prices[shape] = d
            if shape in old:
                demand(d == costs[shape], "Incorrect depth on old geometry")
                stats.update(previous=1)
            for attempt in range(2):
                if attempt:
                    matrix = rig.store(sample(shape, 3996000+len(prices)))
                    g = recover(matrix)
                    demand(g.shape == shape and histogram(matrix) == sample_set[shape], "Renaming")
                    if len(bags[sample_set[shape]]) > 1:
                        demand(signals(matrix) == signals(mats[shape]), "Signal depends on names")
                else:
                    matrix, g = mats[shape], charts[shape]
                policy = compile_tree(g, matrix, words, d)
                stats.update(check_policy(policy, matrix, g, d))
                stats.update(policies=1)
        if n in (14, 23, 24, 25):
            print("Checked through", n, "families", stats, flush=True)
    short = buckets({t: cut(t) for t in shapes}, prices)
    freq = buckets(sample_set, prices)
    observations = compare(bags, prices, mats)
    demand(files == sources(), "Changed inputs")
    print("Two splits", short["sizes"], "frequency", freq["sizes"],
          "one shared setting", observations["totals"], flush=True)
    return dict(sources=files, baseline=baseline, generated=full, tested=len(shapes), depths=prices,
                shallow=short, frequency=freq, shared=observations, totals=stats,
                solver_sha256=sha256(source).hexdigest(), search=certificates,
                tape=pop.receipt(rig.tape), registration=rig.archive["tape"])


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"holdout.json"), opts.write)
    print(result["shared"]["example"])
