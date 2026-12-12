"""Verify a sealed match file before using labels or independent Mellin roots.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate_band.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 evaluate reinterpretation and the marginal return of further observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same-family calibration and numerical sign scans
"""
import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np

from panel160 import (FULL, HERE, INPUTS, PRIMES, REF, RULES, SEEDS, STATES, WAVES,
                      digest, load, order, previous, record, require, sources)
import read160
from match160 import BLIND, FIXED, LIMIT, MATCHES, STEPS, seal, wave_order
from adjudicate import ids, require_receipt
from strict_match import signature_ok

RESULTS = HERE/"results.json"
PATH = read160.a.PATH


def gap(left, right):
    return max(abs(Decimal(str(i))-Decimal(str(j))) for i, j in zip(left, right, strict=True))


def reference():
    seeds, wave, packet, ref, streams = map(load, (SEEDS, WAVES, FULL, REF, INPUTS))
    labels = ids(seeds["forms"])
    require(len(labels) == STATES and labels == sorted(set(labels)) == ids(wave["forms"])
            == ids(packet["forms"]) == ids(ref["forms"]) and
            ref["inputs_sha256"] == digest(FULL) and wave["inputs_sha256"] == digest(SEEDS)
            and len(ref["benchmark"]) == len(packet["benchmark"]) == 4 and
            streams["primes"] == list(PRIMES) and previous.MARGIN == Decimal(".03")
            and previous.AGREEMENT == Decimal(".000001"), "Panel or calibration drift")
    require(all(r["sources"] == sources() for r in (seeds, wave, packet, ref, streams)),
            "Input provenance drift")
    for i, s in zip(order(), streams["streams"], strict=True):
        x = packet["forms"][i]
        require(x["r"] == seeds["forms"][i]["r"] and
                [x["coefficients"][p-1] for p in PRIMES] == s, "Stream mismatch")

    mesh, published, errors, roots, failed = [], [], [], [], []
    for x, r in zip(packet["forms"]+packet["benchmark"], ref["forms"]+ref["benchmark"], strict=True):
        u, v = r["searches"]
        require(x["index"] == r["index"] and (tuple(u["rule"]), tuple(v["rule"])) == RULES
                and all(signature_ok(list(map(float, s["zeros"])), 4) for s in (u, v)),
                "Reference mesh or root order drift")
        delta = gap(u["zeros"], v["zeros"])
        require(delta == Decimal(r["mesh_gap"]), "False convergence report")
        mesh.append(delta)
        if delta > previous.AGREEMENT:
            failed.append(["mesh", x["index"]])
        if "published" in x:
            dev = gap(v["zeros"], x["published"])
            require(dev == Decimal(r["published_gap"]), "Control mismatch")
            published.append(dev)
            if dev > previous.AGREEMENT:
                failed.append(["published", x["index"]])
        else:
            roots.append(v["zeros"])
    require(len(roots) == STATES and len(published) == 4, "Incomplete references")
    for x, z in zip(wave["forms"], roots, strict=True):
        require_receipt(x)
        triple = x["first_three"]
        e = gap(triple, z[:3]) if signature_ok(triple, 3) else None
        errors.append(e)
        if e is None or e >= Decimal(".001"):
            failed.append(["wave", x["index"], str(e)])
    return labels, roots, dict(mesh_max=str(max(mesh)), published_max=str(max(published)),
                               wave_max=str(max((x for x in errors if x is not None), default=None)),
                               wave_pass=sum(x is not None and x < Decimal(".001") for x in errors),
                               failures=failed, valid=not failed)


def arithmetic(selected):
    p, q = load(BLIND), load(FIXED)
    require(p["sources"] == q["sources"] == sources() and
            p["streams_sha256"] == q["streams_sha256"] == digest(INPUTS) and
            p["policy_sha256"] == q["policy_sha256"] == digest(Path(read160.__file__)),
            "Arithmetic instrument drift")
    decisions, fixed = p["rows"], q["rows"]
    for r, bank in zip(decisions, fixed, strict=True):
        steps = r["trace"]
        require([x["budget"] for x in steps] == list(PATH[:len(steps)]) and
                steps[-1]["budget"] == r["budget"] and steps[-1]["chosen"] == r["width"] and
                all(x["chosen"] is None for x in steps[:-1]), "Invalid adaptive stop")
        for n in PATH:
            require_receipt(bank[str(n)])
        for t in steps:
            require_receipt(t)
            fixed_row = bank[str(t["budget"])]
            require(t["fitted_r"] == fixed_row["fitted_r"] and t["valid"] == fixed_row["valid"]
                    and t["receipt"]["readout"] == fixed_row["receipt"]["readout"],
                    "Adaptive and control fit disagree")
            if "8" in t["triples"]:
                require(t["triples"]["8"] == fixed_row["prediction"][:3], "Width 8 drift")
        if r["width"] == 8:
            require(r["prediction"] == bank[str(r["budget"])]["prediction"], "Final control drift")
    budgets = [d["budget"] for d in decisions]
    views = {"adaptive": (budgets, [x["prediction"] for x in decisions])}
    for name, ns in [("same_budget_8", budgets), ("selective", selected)]+[(str(n), [n]*STATES) for n in PATH]:
        views[name] = (ns, [row[str(n)]["prediction"] for row, n in zip(fixed, ns, strict=True)])
    costs = dict(adaptive_fits=sum(len(t["fits"]) for d in decisions for t in d["trace"]),
                 adaptive_stops=dict(Counter(str(d["width"]) for d in decisions)),
                 adaptive_triple_scans=sum(len(t["triples"]) for d in decisions for t in d["trace"]),
                 fixed_fits={str(n): sum(r[str(n)]["fit_calls"] for r in fixed) for n in PATH},
                 selective_fits=sum(r[str(n)]["fit_calls"] for r, m in zip(fixed, selected, strict=True)
                                    for n in STEPS if n <= m))
    return views, costs


def grades(pairs, truth, fourth):
    named = {j: i for i, j in pairs}
    require(len(named) == len(set(named.values())) == len(pairs), "Not a bijection on accepted pairs")
    correct = {j for j, i in enumerate(truth) if named.get(j) == i}
    passed = {j for j in correct if fourth[j]}
    return dict(correct=len(correct), wrong=len(pairs)-len(correct), unpaired=len(truth)-len(pairs),
                end_to_end=len(passed)), passed


def assess(panel, budgets, readings, labels, roots, row_ids, col_ids):
    truth = [row_ids.index(i) for i in col_ids]
    errors = [abs(Decimal(str(pred[3]))-Decimal(roots[i][3])) if signature_ok(pred, 4) else None
              for pred, i in zip(readings, col_ids, strict=True)]
    fourth = [e is not None and e <= previous.MARGIN for e in errors]
    strict, before = grades(panel["strict"], truth, fourth)
    reciprocal, after = grades(panel["reciprocal"], truth, fourth)
    chosen = {j: i for i, j in panel["reciprocal"]}
    def names(positions):
        return sorted(labels[col_ids[j]] for j in positions)
    extra = [[labels[row_ids[i]], labels[col_ids[j]], d] for i, j, d in panel["eligible"] if i != truth[j]]
    failures = []
    for j in sorted(set(range(STATES))-after):
        failures.append(dict(index=labels[col_ids[j]], prefix=budgets[j],
                             assigned=labels[row_ids[chosen[j]]] if j in chosen else None,
                             fourth_error=str(errors[j]) if errors[j] is not None else None))
    summary = dict(strict=strict, reciprocal=reciprocal, extra_edges=extra,
                   true_label_fourth=sum(fourth), max_fourth_error=str(max((x for x in errors
                       if x is not None), default=None)), rescued_by_rule=names(after-before),
                   lost_by_rule=names(before-after), strict_failed=names(set(range(STATES))-before),
                   failures=failures, coefficients=sum(budgets), mean=sum(budgets)/STATES,
                   histogram=dict(Counter(map(str, budgets))))
    return summary, fourth, after


def distances(panel, n):
    # All out-of-tolerance or missing distances act as infinity for both decisions.
    result = np.full((n, n), LIMIT+1, dtype=np.int64)
    for i, j, v in panel["eligible"]:
        result[i, j] = v
    return result


def fast_pairs(matrix):
    rows = matrix.min(axis=1, keepdims=True)
    cols = matrix.min(axis=0, keepdims=True)
    row_wins = (matrix == rows) & (matrix <= LIMIT)
    col_wins = (matrix == cols) & (matrix <= LIMIT)
    return (row_wins & col_wins & (row_wins.sum(axis=1, keepdims=True) == 1)
            & (col_wins.sum(axis=0, keepdims=True) == 1))


def shuffle(frozen, flags, truth, target):
    panels = frozen["panels"]
    for p in panels.values():
        require(np.argwhere(fast_pairs(distances(p, STATES))).tolist() == p["reciprocal"],
                "Independent reciprocal replay failed")
    stack = np.stack([distances(panels[str(n)], STATES).T for n in STEPS])
    fourth = np.array([flags[str(n)] for n in STEPS])
    selected = [STEPS.index(x) for x in frozen["selection"]["budgets"]]
    columns = np.arange(STATES)
    require(np.array_equal(stack[selected, columns].T, distances(panels["selective"], STATES))
            and np.array_equal(fourth[selected, columns], flags["selective"]), "Budget reconstruction")
    rng = np.random.default_rng(538071)
    outcomes = Counter()
    for _ in range(2000):
        perm = rng.permutation(selected)
        pairs = fast_pairs(stack[perm, columns].T)
        success = pairs[truth, columns] & fourth[perm, columns]
        outcomes[int(success.sum())] += 1
    return dict(seed=538071, trials=2000, histogram={str(k): v for k, v in sorted(outcomes.items())},
                mean=sum(k*v for k, v in outcomes.items())/2000,
                at_least_selected=sum(v for k, v in outcomes.items() if k >= target),
                perfect=outcomes[STATES])


def score(frozen):
    require(frozen == load(MATCHES), "Seal the blind choices before scoring")
    labels, roots, calibration = reference()
    choice = frozen["selection"]
    views, cost = arithmetic(choice["budgets"])
    row_ids, col_ids = wave_order(STATES), order().tolist()
    truth = [row_ids.index(i) for i in col_ids]
    summaries, flags, passed = {}, {}, {}
    for k, panel in frozen["panels"].items():
        summaries[k], flags[k], passed[k] = assess(panel, *views[k], labels, roots, row_ids, col_ids)
    main = summaries["adaptive"]
    trial = summaries["selective"]
    random = shuffle(frozen, flags, truth, trial["reciprocal"]["end_to_end"])
    def names(indexes):
        return sorted(labels[col_ids[j]] for j in indexes)
    rounds = []
    allocation = [STEPS[0]]*STATES
    for step in choice["trace"]:
        fourth = [flags[str(b)][j] for j, b in enumerate(allocation)]
        stats, ok = grades(step["reciprocal"], truth, fourth)
        rounds.append(dict(cost=step["budget"], unpaired_ids=names(step["unresolved"]),
                           advances=sorted([labels[col_ids[j]], n] for j, n in step["extend"]),
                           failed=names(set(range(STATES))-ok), **stats))
        for j, n in step["extend"]:
            allocation[j] = n
    require(allocation == choice["budgets"] and rounds[-1]["end_to_end"] ==
            len(passed["selective"]), "Trace score drift")
    targets = dict(primary=len(passed["adaptive"]) == STATES,
                   improvement=len(passed["adaptive"]) > main["strict"]["end_to_end"],
                   selective=len(passed["selective"]) == STATES and trial["coefficients"] < 11*STATES)
    return dict(states=STATES, calibration=calibration, registered=targets if calibration["valid"] else None,
                summaries=summaries, cost=cost, selective_rounds=rounds,
                rescued_by_more=names(passed["selective"]-passed["10"]),
                lost_after_more=names(passed["10"]-passed["selective"]), shuffled=random,
                matches_sha256=digest(MATCHES), reference_sha256=digest(REF), scorer=digest(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("match", "score"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frozen = seal()
    if args.stage == "match":
        record(MATCHES, frozen, args.write)
    else:
        result = score(frozen)
        record(RESULTS, result, args.write)
        print("Calibration", result["calibration"])
        print("Targets", result["registered"])
        for k, v in result["summaries"].items():
            print(k, v["coefficients"], v["strict"]["end_to_end"], v["reciprocal"],
                  "true fourth", v["true_label_fourth"], "extra", len(v["extra_edges"]))
        print("Control", result["shuffled"])
