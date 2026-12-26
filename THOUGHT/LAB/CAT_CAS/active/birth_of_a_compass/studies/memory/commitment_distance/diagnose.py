"""Check scoring windows, the fixed cutoff comparison and sensitivity to the low threshold.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B diagnose.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
import json

import numpy as np

from paths import BASES, DEN, HOME, SCALE, TEST, encode, require, seal, source_hashes
from catalog import canonical, catalog, routes
from measure_distance import records
from acquire import schedule, worlds
from paid_paths import blind

METHODS = ("learned", "constant", "fixed4", "before", "wait")


def score_held_out(issued):
    grid, paths = catalog(), routes()
    scores = {name: Counter() for name in METHODS}
    for row in records():
        if row["i"] == 0:
            spec = schedule(row["s"])
        if row["i"] < 16:
            continue
        drafts, _ = next(issued)
        q = row["q"]
        for arm, truth in enumerate(worlds(row, spec)):
            for name in METHODS:
                for base in BASES:
                    for t in TEST:
                        path = canonical(base, grid[t][name])
                        d = drafts[arm*len(paths)+paths.index(path)]
                        use = d.run >= t
                        raw = ((d.word ^ truth).bit_count()*SCALE if use else
                               sum((p-DEN*(truth >> j & 1))**2 for j, p in enumerate(d.parent)))
                        probe = (d.probability(t, q)-DEN*(truth >> q & 1))**2
                        for phase in (["full", "post"] if row["i"] >= spec["fork"] else ["full"]):
                            c = scores[name]
                            c[phase] += 1
                            c[phase+"_uniform"] += probe*(1+use)
                            c[phase+"_all"] += raw*(1+use)
    require(next(issued, None) is None, "Extra data")
    return {name: {phase+"_"+metric: c[phase+"_"+metric]/(unit*c[phase]*SCALE)
                   for phase in ("full", "post") for metric, unit in (("all", 16), ("uniform", 1))}
            for name, c in scores.items()}


def explore(write=False):
    report = json.loads((HOME / "results.json").read_bytes())
    scores = score_held_out(iter(blind()))
    for name in METHODS:
        require(scores[name]["post_all"] == report["pooled"][name]["weighted"], "Wrong primary outcome")
    streams = list(map(json.loads, (HOME / "streams.jsonl").read_bytes().splitlines()))
    sample = np.random.default_rng(3700000000).integers(64, size=(20000, 64))

    def compare(p, q, thresholds):
        def total(stream, policy):
            return sum(sum(stream["cells"][f"{t}/{base}/"+str(report["menu"][str(t)][policy])][world][5:])
                       for t in thresholds for base in BASES for world in ("return", "shift", "face", "shuffle"))
        delta = np.array([(total(s, p)-total(s, q))/(16*SCALE) for s in streams])
        count = np.array([8*len(thresholds)*(96-s["fork"]) for s in streams])
        means = delta[sample].sum(axis=1)/count[sample].sum(axis=1)
        return dict(change=float(delta.sum()/count.sum()), interval=np.quantile(means, [.025, .975]).tolist(),
                    wins=int((delta < 0).sum()), losses=int((delta > 0).sum()))

    pairs = {p+"_vs_"+q: {tag: compare(p, q, subset) for tag, subset in
             [("all", TEST), ("upper", [7, 9]), ("three", [3]), ("seven", [7]), ("nine", [9])]}
             for p, q in (("before", "constant"), ("learned", "constant"), ("before", "fixed4"))}
    effect = pairs["before_vs_fixed4"]
    fraction = effect["three"]["change"]/(3*effect["all"]["change"])
    result = dict(status="exploratory", conditions=scores, pairs=pairs, low_share=fraction,
                  hashes=source_hashes(HOME, ("diagnose.py", "results.json", "streams.jsonl")))
    seal(HOME / "diagnosis.json", encode(result), write)
    print("Windows", scores, "share at 3", fraction)
    for name, row in pairs.items():
        print(name, row["all"], row["upper"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    explore(parser.parse_args().write)
