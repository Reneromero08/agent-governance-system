"""Measure once, infer each panel independently and test both optimality directions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from struct import pack, iter_unpack

from partitions import compile_tree, infer
from rejections import demand
from solver import synthesize
from stock import verify_code
from panels import Bench, HERE, bench, catalog, check_chart, conceal, pop, replay, score


def sources():
    keys = ("PROTOCOL.md", "experiment.py", "panels.py", "partitions.py", "stock.py",
            "solver.py", "policies.rs", "rejections.py", "../task_equivalence/opening.json")
    return {key: sha256((HERE/key).read_bytes()).hexdigest() for key in keys}


def pulse_examples(panels, plans):
    by_size = defaultdict(lambda: defaultdict(dict))
    for j, (panel, chart) in enumerate(panels):
        n, c = len(chart.columns), len(chart.extras)
        d, _ = plans[chart.shape]
        by_size[n][c].setdefault(d, j)
    chosen = {}
    for n, classes in sorted(by_size.items()):
        for c, depths in sorted(classes.items()):
            if len(depths) > 1:
                for d, index in sorted(depths.items()):
                    chosen[index] = (n, c, d)
                break
        else:
            if n in (1, 4, 31):
                for c, depths in classes.items():
                    for d, index in depths.items():
                        chosen[index] = (n, c, d)
    return chosen


def evaluate():
    files = sources()
    rig = Bench(2981000)
    archive, cost = rig.calibrate()
    cases = catalog()
    panels = []
    fingerprints = sha256()
    for j, (_, _, pivots) in enumerate(cases):
        panel = conceal(rig, archive, pivots, j)
        fingerprints.update(b"".join(panel.matrix))
        panels.append((panel, infer(panel.matrix)))
    # The search sees only the inferred shapes. Recover physical requests
    # from the corresponding private letter charts on the controller side.
    plans, certificate = synthesize(chart.shape for _, chart in panels)
    demand(len(plans) == len(cases) == 2278, "Missing geometry")
    print("Depth exclusions", certificate["checks"], flush=True)
    chosen = pulse_examples(panels, plans)
    totals, details, pulse, census = Counter(), {}, {}, {}
    pairs = defaultdict(Counter)
    for j, (panel, chart) in enumerate(panels):
        n, c = len(chart.columns), len(chart.extras)
        depth, words = plans[chart.shape]
        saved, = rig.store((pack(f"<{len(words)}H", *words),))
        tree = compile_tree(chart, panel.matrix, (v for v, in iter_unpack("<H", saved)), depth)
        fixed = [verify_code(chart, panel.matrix, f) for f in range(4)]
        demand(fixed == [1, 3, 5, 7], "Private pair should attain the distance")
        # Only the verifier can compare with the true wiring and count labels.
        shape, weight, pivots = cases[j]
        check_chart(rig, panel, chart, shape)
        result = score(rig, panel, tree, chart, depth)
        excess = 2*n*depth <= 1 << (depth-1)
        result.update(shapes=1, labeled=weight, extra_reply=int(excess),
                      labeled_extra=weight*int(excess), fixed_checks=len(fixed), settings=2*n)
        totals.update(result)
        details.setdefault(n, Counter()).update(result)
        pairs[n, c][depth] += 1
        census[shape] = [weight, depth]
        if j in chosen:
            data = replay(rig, panel, chart, tree, j)
            demand(data["paths"] == result["paths"], "Missing physical path")
            pulse[j] = dict(pivots=pivots, shape=shape, extras=c, depth=depth, data=data)
    split = {f"{n},{c}": d for (n, c), d in pairs.items() if len(d) > 1}
    print(totals, split, flush=True)
    demand(files == sources() and totals["labeled"] == (1 << 31)-1, "Incomplete census")
    return dict(sources=files, totals=totals, matched=split, sizes=details, census=census,
                pulse=pulse, calibration=cost, registration=rig.archive["tape"], tape=pop.receipt(rig.tape),
                search=certificate, symbols_sha256=sha256(b"".join(archive)).hexdigest(),
                panels_sha256=fingerprints.hexdigest(), pulses_sha256=rig.digest.hexdigest())


if __name__ == "__main__":
    options = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"census.json"), options.write)
    print("Physical examples", len(result["pulse"]), result["tape"])
