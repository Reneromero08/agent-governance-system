"""Audit the fitted minimizers, regime comparisons and whole-stream resampling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_distance.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
import json

import numpy as np

from paths import HOME, encode, require, seal, source_hashes
from rebuild import BASES, D, TRAIN, WORLDS, rebuild_fit, rebuild_test, rows
from acquire import digest
from CAT_CAS._lib import compass_recall

AUDIT = HOME / "audit.json"
HELD = (3, 7, 9)
COMPARE = (("learned", "constant"), ("learned", "wrong_learned"),
           ("before", "fixed4"), ("before", "wrong_before"), ("before", "wait"))


def read(name):
    return json.loads((HOME / name).read_bytes())


def check_selection(fit, menu):
    def predict(pair, t):
        if pair == (0, 44):
            return 11
        a, b = pair
        return max(0, min(10, int(np.floor((a*(t-5)+b)/4+.5))))

    candidates = [(a, b) for b in range(41) for a in range(-8, 9)]+[(0, 44)]
    for price, factor in (("plain", 0), ("weighted", 1)):
        cells = fit[price]["loss"]
        for t in TRAIN:
            row = fit["costs"][str(t)]
            check = [v+u+factor*(x+y) for (v, x), (u, y) in zip(row[:12], row[12:], strict=True)]
            require(cells[str(t)] == check, "Training loss")
        for family in ("constant", "affine"):
            scored = {p: sum(cells[str(t)][predict(p, t)] for t in TRAIN)
                      for p in candidates if not p[0] or family == "affine"}
            low = min(scored.values())
            winners = sorted(p for p, v in scored.items() if v == low)
            selected = sorted(winners, key=lambda z: (abs(z[0]), -z[1], z[0]))[0]
            config = fit[price][family]
            require(config["cost"] == low and config["ties"] == list(map(list, winners))
                    and list(selected) == config["line"], "Wrong minimizers")
            require(config["train"] == [predict(selected, t) for t in TRAIN] and
                    config["test"] == [predict(selected, t) for t in HELD] and
                    config["tied_test"] == [list(v) for v in sorted(set(
                        tuple(predict(p, t) for t in HELD) for p in winners))], "Cutoffs mismatch")
    p, q = (tuple(fit["weighted"][family]["line"]) for family in ("affine", "constant"))
    for t, fake in zip(HELD, (9, 3, 7), strict=True):
        require(menu[str(t)] == dict(learned=predict(p, t), constant=predict(q, t),
                fixed4=4, before=t-1, wait=t, always=0, never=11, wrong_learned=predict(p, fake),
                wrong_before=fake-1), "Test menu drift")
    return [t-predict(p, t) for t in (*TRAIN, *HELD)]


def check_totals(data, streams, gaps):
    require(data["gaps"] == gaps and data["scale"] == D**2, "Wrong coordinate or scale")
    for name, group in data["groups"].items():
        samples = [s["cells"][name] for s in streams]
        require(group["prompt"] == sum(row["prompt"] for row in samples)
                and group["immediate"] == sum(row["first"] == 0 for row in samples), "Returns")
        for world in (*WORLDS, "total"):
            if world == "total":
                values = [v[w] for v in samples for w in WORLDS]
                counts = group["total"]
            else:
                values = [v[world] for v in samples]
                counts = group["worlds"][world]
                require(counts["affected"] == sum(x[1] != 0 for x in values), "Affected")
            nums = [sum(v) for v in zip(*values, strict=True)]
            require(nums == [counts[k] for k in data["fields"]], "Group totals")
            require(counts["brier"] == nums[5]/(16*D**2*nums[0])
                    and counts["weighted"] == (nums[5]+nums[6])/(16*D**2*nums[0]), "Group loss")
    menu = data["menu"]
    def find(stream, t, f, p):
        return stream["cells"][f"{t}/{f}/"+str(menu[str(t)][p])]
    combined = {}
    sizes = np.array([24*(96-r["fork"]) for r in streams])
    total_n = int(sizes.sum())
    for p, pooled in data["pooled"].items():
        sums = Counter()
        for t in HELD:
            sample = []
            for s in streams:
                c = [find(s, t, f, p) for f in BASES]
                loss = sum(v[w][5] for v in c for w in WORLDS)
                cost = loss+sum(v[w][6] for v in c for w in WORLDS)
                sample.append(cost)
                sums.update(dict(loss=loss, cost=cost, prompt=sum(v["prompt"] for v in c),
                    stable=sum(v["shift"][1]+v["face"][1] for v in c),
                    noise=sum(v["shuffle"][1] for v in c)))
            combined[p, t] = sample
        require(pooled == dict(n=total_n, weighted=sums["cost"]/(16*D**2*total_n),
            brier=sums["loss"]/(16*D**2*total_n), prompt=sums["prompt"], stable_uses=sums["stable"],
            shuffle_uses=sums["noise"]), "Pooled result")
    sample = np.random.default_rng(3700000000).integers(64, size=(20000, 64))
    conclusions = {}
    for p, q in COMPARE:
        tag = p+"_vs_"+q
        row = data["paired"][tag]
        diff = [[x-y for x, y in zip(combined[p, t], combined[q, t], strict=True)] for t in HELD]
        values = [sum(z) for z in zip(*diff, strict=True)]
        wins = sum(x < 0 for x in values)
        losses = sum(x > 0 for x in values)
        by = {str(t): sum(v)/(16*D**2*(total_n//3)) for t, v in zip(HELD, diff, strict=True)}
        ok = sum(values) < 0 and wins > losses and sum(v < 0 for v in by.values()) >= 2
        weights = np.array([v/(D**2*16) for v in values])
        bounds = np.percentile(weights[sample].sum(axis=1)/sizes[sample].sum(axis=1), [2.5, 97.5])
        require(np.allclose(row["interval"], bounds, atol=1e-15, rtol=0), "Resampling")
        require(row == dict(interval=row["interval"], wins=wins, losses=losses, ties=64-wins-losses,
                by_threshold=by, improved=ok, change=sum(values)/(16*D**2*total_n)), "Paired result")
        conclusions[tag] = ok
    relation = all(g == gaps[0] > 0 for g in gaps)
    transfer = conclusions["learned_vs_constant"] and conclusions["learned_vs_wrong_learned"]
    supplied = conclusions["before_vs_fixed4"] and conclusions["before_vs_wrong_before"]
    require(data["criteria"] == dict(distance=relation, useful=transfer, joint=relation and transfer,
                                    supplied=supplied), "Registered decisions")


def audit(write=False):
    fit, report, blind = map(read, ("fit.json", "results.json", "blind.json"))
    gaps = check_selection(fit, report["menu"])
    check_totals(report, list(rows(HOME / "streams.jsonl")), gaps)
    train = rebuild_fit(fit)
    test = rebuild_test(report, blind)
    files = source_hashes(HOME, ("results.json", "rebuild.py", "audit_distance.py",
        "../rule_recall/reconstruct.py", "../adaptive_memory/independent.py",
        "../online_map/inspect_online.py", "../partial_trust/inspect_trust.py"))
    report = dict(hashes=files, training=train, test=test, criteria=report["criteria"],
                  archive_library=digest(compass_recall.__file__), histories=64,
                  training_queries=64*80*4*24, test_queries=64*80*4*len(blind["routes"]),
                  groups=len(report["groups"]))
    seal(AUDIT, encode(report), write)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    audit(parser.parse_args().write)
