"""Audit the exploratory scan against the unchanged matches and direct references.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B probe_score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from decimal import Decimal as D

from base47 import ARMS, P, check, finish, options, pins, require
from audit41 import reciprocal


def run(write):
    names = ("probe_matches", "probe_fourth", "forecasts", "prefixes",
             "candidates", "waves", "references", "results")
    frozen = pins("probe_score.py", "../hidden_41/audit41.py", *(n+".json" for n in names))
    matches, after, before, prefixes, candidates, waves, references, results = [
        check(n+".json") for n in names]
    keys = {tuple(format(t["first"][p-1], ".6f") for p in P): t["index"]
            for t in candidates["forms"]}
    labels = [keys.pop(tuple(p)) for p in prefixes["packets"]]
    direct = {t["index"]: D(t["searches"][1]["zeros"][3]) for t in references["forms"]}
    require(not keys and len(direct) == len(labels) == results["n"] and
            not results["checks"]["faults"], "Coverage")
    summary = {}
    for a in ARMS:
        rows = [r[a] for r in after["rows"]]
        roots = [r["roots"] for r in rows]
        require(all(t["original"] == orig[a] for t, orig in zip(rows, before["rows"], strict=True)),
                "Original scanner differs")
        mapping = reciprocal(waves["forms"], roots)
        require(mapping == matches["matches"][a], "Matcher mismatch")
        correct = {j for i, j in mapping["pairs"] if labels[j] == waves["forms"][i]["index"]}
        gaps = [abs(D(str(q[3]))-direct[i]) for i, q in zip(labels, roots, strict=True)]
        changed = [labels[j] for j, t in enumerate(rows) if t["original"] != t["roots"]]
        summary[a] = dict(queries=sum(r["extra"] for r in rows), changed=changed,
                          recovered=len(correct), maximum=str(max(gaps)),
                          fourth_03=sum(v <= D(".03") for v in gaps),
                          fourth_001=sum(v <= D(".001") for v in gaps),
                          both_001=sum(gaps[j] <= D(".001") for j in correct))
        print(a, summary[a])
    finish("probe_results.json", frozen, write, summary=summary)


if __name__ == "__main__":
    run(options(__doc__).write)
