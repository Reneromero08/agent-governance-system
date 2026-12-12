"""FRAME: calibration. Score previously committed Distance forecasts by complete stream."""
from collections import Counter

import numpy as np

from .compass_distance import BASES, FRESH, NEVER, TEST, TRAIN, outcomes, rows
from .compass_query_audit import DEN, SCALE, rules, schedule


WORLDS = ("return", "shift", "face", "shuffle")
FIELDS = ("n", "uses", "tests", "pivotal", "different4", "loss", "extra")
CONTRASTS = (("learned", "constant"), ("learned", "wrong_learned"), ("before", "fixed4"),
             ("before", "wrong_before"), ("before", "wait"))
SEED, DRAWS = 3_700_000_000, 20_000


def locations(menu, routes):
    index = {route: n for n, route in enumerate(routes)}
    for t, choices in menu.items():
        for base in BASES:
            for k in sorted(set(choices.values())):
                yield f"{t}/{base}/{k}", t, k, index[base if k else "random", k], index[base, 4]


def stream(s, raw, observations, issued, width, positions):
    spec = schedule(s)
    cells = {name: dict(first=None, prompt=False, **{w: [0] * len(FIELDS) for w in WORLDS})
             for name, *_ in positions}
    for i in range(96):
        public, q, pairs = next(observations)
        truth = outcomes(spec, i, next(raw), public, q, rules(public), pairs, width)
        if i < 16:
            continue
        batch = next(issued)
        age = i - spec["fork"]
        if age < 0:
            continue
        for n, (world, word) in enumerate(zip(WORLDS, truth, strict=True)):
            block = batch[n * width:(n + 1) * width]
            errors = [sum((p - DEN * (word >> j & 1))**2 for j, p in enumerate(c.live)) for c in block]
            for name, t, k, pos, baseline in positions:
                cell, choice = cells[name], block[pos]
                saved, hits, *_, site = choice.action
                active = hits >= t
                if world == "return":
                    if age == 0:
                        cell["ready"] = saved == spec["b"] and not active
                    if active and cell["first"] is None:
                        cell["first"] = age
                        cell["prompt"] = cell["ready"] and 0 < age <= t and choice.word == word
                penalty = (word ^ choice.word).bit_count() * SCALE if active else 0
                additions = (1, active, k != NEVER and hits >= k, hits == t - 1,
                             site != block[baseline].action[-1], penalty if active else errors[pos], penalty)
                cell[world] = [x + y for x, y in zip(cell[world], additions, strict=True)]
    return dict(spec, cells=cells)


def score(records, paid, issued, receipt):
    raw, observations = (rows(data, len(FRESH)) for data in (records, paid))
    positions = tuple(locations(receipt["menu"], receipt["routes"]))
    width = len(receipt["routes"])
    if len(issued) != 80 * len(FRESH) or any(len(batch) != 4 * width for batch in issued):
        raise ValueError("Unexpected forecast count")
    batches = iter(issued)
    return [stream(s, raw, observations, batches, width, positions) for s in FRESH]


def totals(items):
    row = dict(zip(FIELDS, map(sum, zip(*items, strict=True)), strict=True))
    denominator = 16 * SCALE * row["n"]
    return dict(row, brier=row["loss"] / denominator, weighted=(row["loss"] + row["extra"]) / denominator)


def group(cells):
    worlds = {}
    for w in WORLDS:
        values = [c[w] for c in cells]
        worlds[w] = dict(totals(values), affected=sum(v[1] > 0 for v in values))
    return dict(worlds=worlds, total=totals(c[w] for c in cells for w in WORLDS),
                prompt=sum(c["prompt"] for c in cells), immediate=sum(c["first"] == 0 for c in cells))


def compare(differences, sizes, draws):
    """Resample the same whole histories for every threshold, fallback and world."""
    paired = list(map(sum, zip(*differences.values(), strict=True)))
    weights = np.array([x / (16 * SCALE) for x in paired])
    means = weights[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    denominator = 16 * SCALE * int(sizes.sum())
    by = {t: sum(values) / (denominator // len(TEST)) for t, values in differences.items()}
    wins, losses = sum(x < 0 for x in paired), sum(x > 0 for x in paired)
    improved = sum(paired) < 0 and wins > losses and sum(x < 0 for x in by.values()) >= 2
    return dict(by_threshold=by, change=sum(paired) / denominator, improved=improved,
                interval=np.percentile(means, [2.5, 97.5]).tolist(),
                wins=wins, losses=losses, ties=paired.count(0))


def summarize(streams, menu, fitted):
    groups = {name: group([s["cells"][name] for s in streams]) for name in streams[0]["cells"]}
    sizes = np.array([(96 - s["fork"]) * len(WORLDS) * len(BASES) * len(TEST) for s in streams])
    draws = np.random.default_rng(SEED).integers(len(streams), size=(DRAWS, len(streams)))
    costs, pooled = {}, {}
    for policy in menu[TEST[0]]:
        counts = Counter()
        for t in TEST:
            loss = []
            for s in streams:
                entries = [s["cells"][f"{t}/{base}/{menu[t][policy]}"] for base in BASES]
                rows = [c[w] for c in entries for w in WORLDS]
                plain = sum(r[5] for r in rows)
                cost = plain + sum(r[6] for r in rows)
                counts.update(n=sum(r[0] for r in rows), loss=plain, cost=cost,
                              stable_uses=sum(c["shift"][1] + c["face"][1] for c in entries),
                              shuffle_uses=sum(c["shuffle"][1] for c in entries),
                              prompt=sum(c["prompt"] for c in entries))
                loss.append(cost)
            costs[policy, t] = loss
        denominator = 16 * SCALE * counts["n"]
        counts["brier"] = counts.pop("loss") / denominator
        counts["weighted"] = counts.pop("cost") / denominator
        pooled[policy] = dict(counts)
    paired = {}
    for p, q in CONTRASTS:
        diff = {t: [a-b for a, b in zip(costs[p, t], costs[q, t], strict=True)] for t in TEST}
        paired[f"{p}_vs_{q}"] = compare(diff, sizes, draws)
    fit = fitted["weighted"]["affine"]
    gaps = [t-k for t, k in zip(TRAIN + TEST, fit["train"] + fit["test"], strict=True)]
    distance = all(gap == gaps[0] > 0 for gap in gaps)
    useful = paired["learned_vs_constant"]["improved"] and paired["learned_vs_wrong_learned"]["improved"]
    supplied = paired["before_vs_fixed4"]["improved"] and paired["before_vs_wrong_before"]["improved"]
    return dict(fields=FIELDS, scale=SCALE, menu=menu, gaps=gaps, groups=groups, pooled=pooled, paired=paired,
                bootstrap=dict(seed=SEED, draws=DRAWS),
                criteria=dict(distance=distance, useful=useful, supplied=supplied, joint=distance and useful))
