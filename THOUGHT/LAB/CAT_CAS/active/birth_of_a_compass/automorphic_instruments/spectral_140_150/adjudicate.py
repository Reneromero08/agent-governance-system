"""Seal matches without reference zeros, then score the complete frozen comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B adjudicate.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 estimate the value and failure modes of adapting prime readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite benchmark, post-diagnostic fit check kept separate
"""
import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np

import adaptive as a
import calibrated as c
from acquire import (FULL, HERE, OBSERVATIONS, PRIMES, REFERENCES, SEEDS, STATES, WAVES,
                     base, digest, load, previous, record, require, sources)

MATCHES = HERE / "matches.json"
RESULTS = HERE / "results.json"
TOL = Decimal(".03")
SHUFFLES = 2000


def ids(rows):
    return [r["index"] for r in rows]


def key(n, width, repair=False):
    return f"{'refit' if repair else 'fixed'}_{n}_{width}"


def sorted_rows(rows):
    order = np.random.default_rng(538039).permutation(STATES)
    return [rows[i] for i in np.argsort(order)]


def view(roots, receipt):
    return dict(first_three=roots[:3], fourth=roots[3] if len(roots) == 4 else None, receipt=receipt)


def require_receipt(row):
    receipt = row["receipt"]
    require(receipt["before"] == receipt["after"] and receipt["changed"] > 0, "Tape failure")


def packets():
    seeds, waves = load(SEEDS), load(WAVES)
    labels = ids(seeds["forms"])
    require(len(labels) == STATES and labels == sorted(set(labels)) == ids(waves["forms"])
            and waves["inputs_sha256"] == digest(SEEDS) and previous.MARGIN == TOL
            and seeds["sources"] == waves["sources"] == sources(), "Wave input drift")
    for row in waves["forms"]:
        require_receipt(row)
    streams = load(OBSERVATIONS)
    require(streams["primes"] == list(PRIMES) and streams["sources"] == sources(), "Input drift")
    plans, views = {}, {}
    for repair, name, blind, fixed, budgets in (
            (False, "primary", a.BLIND, a.FIXED, a.BUDGETS),
            (True, "checked", c.ADAPT, c.CONTROLS, c.BUDGETS)):
        p, f = load(blind), load(fixed)
        for x in (p, f):
            require(x["sources"] == sources() and x["streams_sha256"] == digest(OBSERVATIONS)
                    and x["policy_sha256"] == digest(Path(a.__file__)) and len(x["rows"]) == STATES,
                    "Provenance drift")
            if repair:
                require(all(x[k] == v for k, v in c.provenance().items()), "Changed fit check")
        rows, controls = sorted_rows(p["rows"]), sorted_rows(f["rows"])
        plans[name] = rows
        views[name] = [view(r["prediction"], r["trace"][-1]["receipt"]) for r in rows]
        for n in budgets:
            for width in a.WIDTHS:
                views[key(n, width, repair)] = [
                    view(x[str(n)]["predictions"][str(width)], x[str(n)]["receipt"]) for x in controls]
        for row, control in zip(rows, controls, strict=True):
            require([t["budget"] for t in row["trace"]] == list(a.PATH[:len(row["trace"])])
                    and row["trace"][-1]["budget"] == row["budget"], "Budget order changed")
            for step in row["trace"]:
                require_receipt(step)
                n = step["budget"]
                if n in budgets:
                    fresh = control[str(n)]
                    require(fresh["fitted_r"] == step["fitted_r"] and
                            fresh["receipt"]["readout"] == step["receipt"]["readout"] and
                            all(fresh["predictions"][w][:3] == ts
                                for w, ts in step["triples"].items()), "Fixed view drift")
            if row["width"] is not None and row["budget"] in budgets:
                pred = control[str(row["budget"])]["predictions"][str(row["width"])]
                require(pred == row["prediction"], "Selected roots changed")
    return labels, waves["forms"], plans, views


def freeze(labels, wave, views):
    files = (WAVES, a.BLIND, a.FIXED, c.ADAPT, c.CONTROLS)
    # first_three_match receives the triples alone. The reference files stay closed.
    sealed = {name: previous.match_seal(previous.first_three_match(
              labels, wave, [dict(first_three=row["first_three"]) for row in prime]))
              for name, prime in views.items()}
    return dict(labels=labels, decisions=sealed, inputs={f.name: digest(f) for f in files})


def targets(labels, wave):
    packet, ref = load(FULL), load(REFERENCES)
    require(packet["sources"] == ref["sources"] == sources() and
            ref["inputs_sha256"] == digest(FULL) and
            labels == ids(packet["forms"]) == ids(ref["forms"]), "Reference inputs drifted")
    streams = sorted_rows(load(OBSERVATIONS)["streams"])
    for x, y, s in zip(packet["forms"], load(SEEDS)["forms"], streams, strict=True):
        require(x["r"] == y["r"] and s == [x["coefficients"][p-1] for p in PRIMES],
                "Different underlying release rows")
    require(len(ref["benchmark"]) == 4 and all(Decimal(q["published_max_error"]) <=
            previous.AGREEMENT for q in ref["benchmark"]), "Benchmark failure")
    for row in ref["forms"]+ref["benchmark"]:
        x, y = row["searches"]
        require(row["valid"] and (tuple(x["rule"]), tuple(y["rule"])) == base.RULES
                and len(x["zeros"]) == len(y["zeros"]) == 4 and
                max(abs(Decimal(i)-Decimal(j)) for i, j in
                    zip(x["zeros"], y["zeros"], strict=True)) <= previous.AGREEMENT,
                "Mellin estimates disagree")
    roots = [r["searches"][-1]["zeros"] for r in ref["forms"]]
    errors = [max(abs(Decimal(str(t))-Decimal(z)) for t, z in
                  zip(w["first_three"], r[:3], strict=True)) if len(w["first_three"]) == 3 else None
              for w, r in zip(wave, roots, strict=True)]
    return roots, dict(max_mesh_shift=max(float(x["max_mesh_shift"]) for x in ref["forms"]),
                       max_published_gap=max(float(x["published_max_error"]) for x in ref["benchmark"]),
                       wave_max=float(max(e for e in errors if e is not None)),
                       wave_accurate=sum(e is not None and e <= Decimal(".001") for e in errors))


def evaluate(labels, wave, prime, roots, seal):
    run = previous.measure(dict(labels=labels, wave=wave), prime, [x[3] for x in roots])
    require(previous.match_seal(run) == seal, "Changed first-three decisions")
    require(run["summary"]["tape_restored"] == STATES, "Tape restoration failure")
    summary = run["summary"]
    for k in ("match_pass", "fourth_pass", "both_pass", "tape_bytes"):
        del summary[k]  # a historical quota and a last-prefix-only byte count
    summary["failed"] = [r["index"] for r in run["rows"] if not r["end_to_end"]]
    mask = np.array([[v is not None and v <= 30_000_000 for v in row]
                     for row in run["census"]["distances"]], bool)
    fourth = np.array([r["fourth"] is not None and
                       abs(Decimal(str(r["fourth"]))-Decimal(z[3])) <= TOL
                       for r, z in zip(prime, roots, strict=True)])
    check = accepted(mask, fourth)
    require(check == (summary["correct_identity"], summary["fourth_end_to_end"],
                      summary["wrong_threshold_pairs"]), "Vectorized control scorer differs")
    return summary, run["rows"], mask, fourth


def accepted(mask, fourth):
    diagonal = mask.diagonal()
    correct = diagonal & (mask.sum(0) == 1) & (mask.sum(1) == 1)
    return (int(correct.sum()), int((correct & fourth).sum()), int(mask.sum()-diagonal.sum()))


def describe(outcomes, actual):
    e2e = [v[1] for v in outcomes]
    return dict(trials=len(e2e), mean=float(np.mean(e2e)), minimum=min(e2e), maximum=max(e2e),
                at_least_policy=sum(v >= actual for v in e2e),
                full_passes=sum(v == STATES and w == 0 for _, v, w in outcomes),
                histogram={str(v): e2e.count(v) for v in sorted(set(e2e))})


def allocation_controls(plans, scores):
    # A permutation chooses one entire prime-side column per label. Recompute
    # both row and column uniqueness, since other labels can create collisions.
    actions = [(n, w) for n in a.BUDGETS for w in a.WIDTHS]
    masks = np.stack([scores[key(*p)][2].T for p in actions]+[np.zeros((STATES, STATES), bool)])
    fourth = np.stack([scores[key(*p)][3] for p in actions]+[np.zeros(STATES, bool)])
    slots = np.arange(STATES)

    def evaluate_plan(indices):
        return accepted(masks[indices, slots].T, fourth[indices, slots])

    chosen = np.array([actions.index((r["budget"], r["width"])) if r["width"] else -1
                       for r in plans])
    result = scores["primary"][0]
    actual = result["fourth_end_to_end"]
    require(evaluate_plan(chosen) == (result["correct_identity"], actual,
            result["wrong_threshold_pairs"]), "Allocation replay differs")
    rng = np.random.default_rng(538041)
    shuffles = [evaluate_plan(rng.permutation(chosen)) for _ in range(SHUFFLES)]
    same = [actions.index((r["budget"], 8)) for r in plans]
    out = dict(shuffled_actions=describe(shuffles, actual), same_budgets_width8=evaluate_plan(same))
    total = sum(r["budget"] for r in plans)
    lo, extra = divmod(total, STATES)
    if lo in a.BUDGETS and (not extra or lo+1 in a.BUDGETS):
        mix = [actions.index((lo, 8))]*(STATES-extra)
        if extra:
            mix.extend([actions.index((lo+1, 8))]*extra)
        out["adjacent_width8"] = dict(low=lo, high_count=extra, **describe(
            [evaluate_plan(rng.permutation(mix)) for _ in range(SHUFFLES)], actual))
    return out


def policy(rows, scored, labels, seeds, repair):
    summary, details = scored["checked" if repair else "primary"][:2]
    baseline = scored[key(9, 6, repair)][1]
    first = [x["trace"][0] for x in rows]
    missed = {s["index"] for s in baseline if not s["end_to_end"]}
    flags = {i for i, s in zip(labels, first, strict=True) if s["chosen"] != 6}
    same, larger, harms = [], [], []
    for row, detail, seed in zip(rows, details, seeds, strict=True):
        label = detail["index"]
        if label in missed and detail["end_to_end"]:
            (same if row["budget"] == 9 else larger).append(label)
        if label not in missed and row["budget"] == 9 and row["width"] == 8 and not detail["end_to_end"]:
            harms.append(label)
        last = row["trace"][-1]
        detail.update(budget=row["budget"], width=row["width"],
                      r_gap=abs(last["fitted_r"]-float(seed["r"])), defect=last["defect"],
                      first_warning=label in flags)
    counts = Counter(str(r["budget"]) for r in rows)
    total = sum(r["budget"] for r in rows)
    fits = sum(len(t.get("fits", [None])) for r in rows for t in r["trace"])
    scans = sum(len(t["triples"]) for r in rows for t in r["trace"])
    answers = sum(r["width"] is not None for r in rows)
    cost = dict(coefficients=total, mean=total/STATES, budget_counts=dict(counts),
                fits=fits, triple_scans=scans, fourth_scans=answers, refusals=STATES-answers,
                first_fit_veto=sum(not x.get("valid", True) for x in first),
                fallback_fits=sum(len(t.get("fits", [])) == 2 for r in rows for t in r["trace"]))
    diagnostic = dict(flagged=len(flags), baseline_misses=len(missed), hits=sorted(flags & missed),
                      missed=sorted(missed-flags), false_warnings=len(flags-missed),
                      repaired_same_budget=same, repaired_more_coefficients=larger,
                      harmed_by_width8_at_nine=harms,
                      max_r_gap=max(d["r_gap"] for d in details),
                      failed_r_gap_over_001=[d["index"] for d in details if
                                             d["r_gap"] > .001 and not d["end_to_end"]])
    return dict(summary=summary, cost=cost, warnings=diagnostic, rows=details)


def score(labels, wave, plans, views, seal):
    require(load(MATCHES) == seal, "Missing or changed match seal")
    roots, calibration = targets(labels, wave)
    scored = {name: evaluate(labels, wave, prime, roots, seal["decisions"][name])
              for name, prime in views.items()}
    seeds = load(SEEDS)["forms"]
    primary = policy(plans["primary"], scored, labels, seeds, False)
    secondary = policy(plans["checked"], scored, labels, seeds, True)
    controls = allocation_controls(plans["primary"], scored)
    trial = primary["summary"]
    fixed = {name: result[0] for name, result in scored.items() if name not in plans}
    target = (calibration["wave_accurate"] == STATES and trial["fourth_end_to_end"] == STATES
              and trial["wrong_threshold_pairs"] == 0 and primary["cost"]["coefficients"] < STATES*11)
    for name, x in scored.items():
        s = x[0]
        print(name, s["correct_identity"], s["fourth_all_labels"]["within"],
              s["fourth_end_to_end"], s["wrong_threshold_pairs"])
    return dict(states=STATES, calibration=calibration, original_target_met=target,
                primary=primary, checked=secondary, fixed=fixed, allocations=controls,
                references_sha256=digest(REFERENCES), decisions_sha256=digest(MATCHES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("match", "score"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    labels, wave, plans, views = packets()
    seal = freeze(labels, wave, views)
    if args.stage == "match":
        record(MATCHES, seal, args.write)
    else:
        record(RESULTS, score(labels, wave, plans, views, seal), args.write)
