"""Seal first-three decisions, then test every pairing against the fourth zero.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B probe.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate calibration error from loss of identifying information
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on an odd Maass holdout
"""
import argparse
from decimal import Decimal
from pathlib import Path
from statistics import median

import numpy as np

from panel import (ARITHMETIC, BUDGETS, FULL, HERE, PRIMES, REFERENCES, SEEDS, STATES,
                   WAVES, RULES, digest, load, previous, record, require, sources)
import smoothing

MATCHES = HERE / "matches.json"
RESULTS = HERE / "results.json"
CUTOFF = Decimal(".03")


def as_prime(rows, weight):
    return [dict(first_three=r[weight][:3], fourth=r[weight][3] if len(r[weight]) == 4 else None,
                 receipt=r["receipt"]) for r in rows]


def labels(rows):
    return [r["index"] for r in rows]


def match():
    """No reference input. Only the first three ordinates enter the distance matrix."""
    p, w = load(smoothing.PREDICTIONS), load(WAVES)
    ids = labels(load(SEEDS)["forms"])
    require(p["sources"] == w["sources"] == sources() and
            p["predictor_sha256"] == digest(Path(smoothing.__file__)) and
            p["inputs_sha256"] == digest(ARITHMETIC) and w["inputs_sha256"] == digest(SEEDS)
            and previous.MARGIN == CUTOFF, "Frozen inputs changed")
    require(len(ids) == STATES and ids == sorted(set(ids)) == labels(w["forms"]) ==
            labels(load(ARITHMETIC)["forms"]), "Labels changed")
    require(p["alerts"] == smoothing.alerts(p["budgets"]["16"]), "Changed risk flags")
    runs = {}
    for n in BUDGETS:
        rows = p["budgets"][str(n)]
        require(ids == labels(rows), "Arithmetic labels changed")
        runs[str(n)] = {key: previous.match_seal(previous.first_three_match(
            ids, w["forms"], as_prime(rows, key))) for key in ("G2", "G4")}
    return dict(labels=ids, matches=runs, wave_sha256=digest(WAVES),
                predictions_sha256=digest(smoothing.PREDICTIONS), alerts=p["alerts"])


def references(ids):
    r, f = load(REFERENCES), load(FULL)
    require(f["sources"] == r["sources"] == sources() and r["inputs_sha256"] == digest(FULL)
            and ids == labels(f["forms"]) == labels(r["forms"]), "Reference panel changed")
    for a, b, c in zip(load(ARITHMETIC)["forms"], load(SEEDS)["forms"], f["forms"], strict=True):
        require(a["weights"] == [c["coefficients"][q-1] for q in PRIMES]
                and b["r"] == c["r"], "Source row differs")
    require(len(r["benchmark"]) == 4 and all(Decimal(row["published_max_error"]) <=
            previous.AGREEMENT for row in r["benchmark"]), "Invalid published benchmark")
    for row in r["forms"] + r["benchmark"]:
        a, b = row["searches"]
        require(row["valid"] and (tuple(a["rule"]), tuple(b["rule"])) == RULES and
                len(a["zeros"]) == len(b["zeros"]) == 4 and
                max(abs(Decimal(x)-Decimal(y)) for x, y in
                    zip(a["zeros"], b["zeros"], strict=True)) <= previous.AGREEMENT,
                f"Unresolved reference for {row['index']}")
    errors = dict(max_mesh_shift=max(float(q["max_mesh_shift"]) for q in r["forms"]),
                  max_published_gap=max(float(q["published_max_error"]) for q in r["benchmark"]))
    return [row["searches"][-1]["zeros"] for row in r["forms"]], errors


def first_errors(view, roots):
    return [max(abs(Decimal(str(x))-Decimal(y)) for x, y in zip(row["first_three"],
            z[:3], strict=True)) if len(row["first_three"]) == 3 else None
            for row, z in zip(view, roots, strict=True)]


def evaluate(ids, wave, rows, roots, key, sealed):
    prime = as_prime(rows, key)
    run = previous.measure(dict(labels=ids, wave=wave), prime, [z[3] for z in roots])
    require(previous.match_seal(run) == sealed, "Decisions changed after sealing")
    summary = run["summary"]
    for field in ("match_pass", "fourth_pass", "both_pass"):
        del summary[field]  # unrelated historical quota
    require(summary["tape_restored"] == STATES, "Restoration failure")
    errors = first_errors(prime, roots)
    valid = [x for x in errors if x is not None]
    summary.update(first_three_max=float(max(valid)), first_three_median=float(median(valid)),
                   first_three_invalid=STATES-len(valid),
                   first_three_failed=[i for i, e in zip(ids, errors, strict=True)
                                       if e is None or e > CUTOFF],
                   pass_all=(summary["fourth_end_to_end"] == STATES and
                             summary["wrong_threshold_pairs"] == 0))
    for row, e in zip(run["rows"], errors, strict=True):
        row["first_three_reference_gap"] = float(e) if e is not None else None
    return dict(summary=summary, rows=run["rows"])


def risk(flags, failed):
    bad = set(failed)
    return {key: dict(hits=sorted(bad & set(mark)), false_alarms=sorted(set(mark)-bad),
                      missed=sorted(bad-set(mark))) for key, mark in flags.items()}


def sensitivity(rows, roots):
    """Evaluate the first-order displacement estimate at the original zeros."""
    slopes = {"over": [], "within": []}
    estimated, actual = [], []
    for row, ref in zip(rows, roots, strict=True):
        for x, y, d, v in zip(row["G2"][:3], ref[:3], row["slope"], row["residual_G4_at_G2"]):
            delta = Decimal(str(x))-Decimal(y)
            slopes["over" if abs(delta) > CUTOFF else "within"].append(abs(d))
            if d:
                estimated.append(v/d)
                actual.append(float(delta))
    groups = {k: dict(count=len(s), median_abs_slope=median(s) if s else None)
              for k, s in slopes.items()}
    return dict(**groups, linear_estimates=len(actual),
                signed_correlation=float(np.corrcoef(estimated, actual)[0, 1]),
                median_abs_residual=float(np.median(np.abs(np.subtract(estimated, actual)))))


def score():
    sealed = load(MATCHES)
    require(match() == sealed, "Frozen matches differ")
    ids = sealed["labels"]
    roots, calibration = references(ids)
    wave = load(WAVES)["forms"]
    we = first_errors(wave, roots)
    calibration.update(wave_max=float(max(x for x in we if x is not None)),
                       wave_within_001=sum(x is not None and x <= Decimal(".001") for x in we))
    runs = {}
    for n, decision in sealed["matches"].items():
        rows = load(smoothing.PREDICTIONS)["budgets"][n]
        result = {k: evaluate(ids, wave, rows, roots, k, v) for k, v in decision.items()}
        result["sensitivity"] = sensitivity(rows, roots)
        result["extended_incomplete"] = [r["index"] for r in rows
                                         if len(r["extended"]) != 4 or len(r["G4"]) != 4]
        result["extended_max_shift"] = max(abs(round(x*1e9)-round(y*1e9)) for r in rows
                                          for x, y in zip(r["extended"], r["G4"]))/1e9
        result["max_fit_error"] = max(abs(r["r_fit"]-float(f["r"])) for r, f in
                                      zip(rows, load(SEEDS)["forms"], strict=True))
        runs[n] = result
        for k in ("G2", "G4"):
            s = result[k]["summary"]
            print(n, k, s["correct_identity"], s["fourth_all_labels"]["within"],
                  s["fourth_end_to_end"], s["first_three_max"], s["wrong_threshold_pairs"])
    old, new = (runs["16"][k]["summary"] for k in ("G2", "G4"))
    lower = (not old["first_three_invalid"] and not new["first_three_invalid"]
             and 5*new["first_three_max"] <= old["first_three_max"])
    return dict(states=STATES, cutoff=str(CUTOFF), calibration=calibration, budgets=runs,
                alerts=risk(sealed["alerts"], old["first_three_failed"]),
                prediction_confirmed=lower and new["pass_all"] and
                calibration["wave_within_001"] == STATES,
                references_sha256=digest(REFERENCES), matches_sha256=digest(MATCHES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("match", "score"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.stage == "match":
        record(MATCHES, match(), args.write)
    else:
        record(RESULTS, score(), args.write)
