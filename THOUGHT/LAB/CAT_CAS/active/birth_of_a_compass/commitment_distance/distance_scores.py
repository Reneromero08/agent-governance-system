"""Pool paired stream totals, keep policy aliases visible and test the predeclared claims.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter

import numpy as np

from paths import BASES, SCALE, TEST, TRAIN, WORLDS
from catalog import catalog

SEED, TRIALS = 3700000000, 20000
FIELDS = ("n", "uses", "tests", "pivotal", "different4", "loss", "extra")
CONTRASTS = (("learned", "constant"), ("learned", "wrong_learned"),
             ("before", "fixed4"), ("before", "wrong_before"), ("before", "wait"))


def key(t, base, k):
    return f"{t}/{base}/{k}"


def cell(entries):
    rows = {}
    for w in WORLDS:
        counts = Counter()
        for e in entries:
            counts.update(dict(zip(FIELDS, e[w], strict=True)))
        rows[w] = counts
    pooled = Counter()
    for w in WORLDS:
        row = rows[w]
        pooled.update(row)
        row["affected"] = sum(e[w][1] > 0 for e in entries)
    for row in [*rows.values(), pooled]:
        row["brier"] = row["loss"]/(16*SCALE*row["n"])
        row["weighted"] = (row["loss"]+row["extra"])/(16*SCALE*row["n"])
    return dict(worlds=rows, total=pooled, prompt=sum(e["prompt"] for e in entries),
                immediate=sum(e["first"] == 0 for e in entries))


def comparison(diff, totals, sizes, draws):
    paired = [sum(line) for line in zip(*diff, strict=True)]
    values = np.array([v/(16*SCALE) for v in paired])
    means = values[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    quantiles = np.quantile(means, [.025, .975]).tolist()
    gains = {str(t): sum(line)/(16*SCALE*sum(sizes.tolist())//len(TEST))
             for t, line in zip(TEST, diff, strict=True)}
    wins, ties = sum(x < 0 for x in paired), paired.count(0)
    losses = len(paired)-wins-ties
    ok = sum(paired) < 0 and wins > losses and sum(x < 0 for x in gains.values()) >= 2
    return dict(change=sum(paired)/(16*SCALE*totals), interval=quantiles, wins=wins,
                losses=losses, ties=ties, by_threshold=gains, improved=ok)


def summarize(streams, fit):
    grid = catalog()
    groups = {label: cell([s["cells"][label] for s in streams]) for label in streams[0]["cells"]}
    sample = np.random.default_rng(SEED).integers(len(streams), size=(TRIALS, len(streams)))
    sizes = np.array([(96-s["fork"])*len(WORLDS)*len(BASES)*len(TEST) for s in streams])
    def raw(s, t, name):
        cells = [s["cells"][key(t, base, grid[t][name])] for base in BASES]
        return sum(c[w][5]+c[w][6] for c in cells for w in WORLDS)
    paired = {}
    for p, q in CONTRASTS:
        diffs = [[raw(s, t, p)-raw(s, t, q) for s in streams] for t in TEST]
        paired[p+"_vs_"+q] = comparison(diffs, int(sizes.sum()), sizes, sample)

    pooled = {}
    for name in grid[3]:
        cells = [groups[key(t, f, grid[t][name])] for t in TEST for f in BASES]
        n = sum(c["total"]["n"] for c in cells)
        plain = sum(c["total"]["loss"] for c in cells)
        extra = sum(c["total"]["extra"] for c in cells)
        pooled[name] = dict(n=n, weighted=(plain+extra)/(16*SCALE*n), brier=plain/(16*SCALE*n),
            stable_uses=sum(c["worlds"][w]["uses"] for c in cells for w in ("shift", "face")),
            shuffle_uses=sum(c["worlds"]["shuffle"]["uses"] for c in cells),
            prompt=sum(c["prompt"] for c in cells))

    line = fit["weighted"]["affine"]
    gaps = [t-k for t, k in zip(TRAIN+TEST, line["train"]+line["test"], strict=True)]
    distance = min(gaps) > 0 and len(set(gaps)) == 1
    learned = all(paired[k]["improved"] for k in ("learned_vs_constant", "learned_vs_wrong_learned"))
    supplied = all(paired[k]["improved"] for k in ("before_vs_fixed4", "before_vs_wrong_before"))
    return dict(groups=groups, paired=paired, pooled=pooled, gaps=gaps,
                criteria=dict(distance=distance, useful=learned, joint=distance and learned, supplied=supplied),
                bootstrap=dict(seed=SEED, draws=TRIALS), menu={str(t): row for t, row in grid.items()})
