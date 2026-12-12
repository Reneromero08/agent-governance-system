"""Seal the held-out transfer and compare its final budget allocation to controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer_check.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test stopping decisions on an untouched band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical comparison
"""
import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np

from cohort_check import (FULL, HERE, INPUTS, PRIMES, REF, RULES, SEEDS, STATES, WAVES,
                          digest, load, order, previous, record, require, sources)
import transfer_policy as policy
from adjudicate import accepted, describe, ids, require_receipt, view

MATCHES = HERE/"matches.json"
RESULTS = HERE/"results.json"


def aligned(rows):
    return [rows[i] for i in np.argsort(order())]


def observations():
    seeds = load(SEEDS)
    labels = ids(seeds["forms"])
    wave = load(WAVES)
    p, q = load(policy.BLIND), load(policy.FIXED)
    require(labels == ids(wave["forms"]) == sorted(set(labels)) and len(labels) == STATES and
            wave["inputs_sha256"] == digest(SEEDS) and p["sources"] == q["sources"] ==
            seeds["sources"] == wave["sources"] == sources() and
            p["streams_sha256"] == q["streams_sha256"] == digest(INPUTS) and
            p["policy_sha256"] == q["policy_sha256"] == digest(Path(policy.__file__)),
            "Source or label drift")
    decisions, fixed = aligned(p["rows"]), aligned(q["rows"])
    choices = []
    for r, f, w in zip(decisions, fixed, wave["forms"], strict=True):
        require_receipt(w)
        require([t["budget"] for t in r["trace"]] == list(policy.a.PATH[:len(r["trace"])])
                and r["budget"] == r["trace"][-1]["budget"], "Changed stop schedule")
        for t in r["trace"]:
            require_receipt(t)
            control = f[str(t["budget"])]
            require(t["fitted_r"] == control["fitted_r"] and
                    t["receipt"]["readout"] == control["receipt"]["readout"], "Control fit mismatch")
            if "8" in t["triples"]:
                require(t["triples"]["8"] == control["prediction"][:3], "Control triple mismatch")
        if r["width"] == 8:
            require(r["prediction"] == f[str(r["budget"])]["prediction"], "Control drift")
        choices.append(view(r["prediction"], r["trace"][-1]["receipt"]))
    views = dict(adaptive=choices)
    for n in policy.a.PATH:
        views[str(n)] = [view(r[str(n)]["prediction"], r[str(n)]["receipt"]) for r in fixed]
    views["same_budget_8"] = [views[str(r["budget"])][i] for i, r in enumerate(decisions)]
    seals = {name: previous.match_seal(previous.first_three_match(
        labels, wave["forms"], [dict(first_three=r["first_three"]) for r in col]))
        for name, col in views.items()}
    files = (policy.BLIND, policy.FIXED, WAVES)
    frozen = dict(labels=labels, matches=seals, inputs={x.name: digest(x) for x in files})
    return frozen, decisions, wave["forms"], views


def reference(labels, wave):
    packet, ref, seeds = load(FULL), load(REF), load(SEEDS)["forms"]
    require(labels == ids(ref["forms"]) == ids(packet["forms"]) and
            ref["inputs_sha256"] == digest(FULL) and packet["sources"] == ref["sources"] == sources()
            and len(ref["benchmark"]) == 4, "Reference drift")
    for x, y, s in zip(packet["forms"], seeds, aligned(load(INPUTS)["streams"]), strict=True):
        require(x["r"] == y["r"] and [x["coefficients"][p-1] for p in PRIMES] == s,
                "Mismatched release inputs")
    for row in ref["forms"]+ref["benchmark"]:
        u, v = row["searches"]
        require((tuple(u["rule"]), tuple(v["rule"])) == RULES and
                len(u["zeros"]) == len(v["zeros"]) == 4 and
                max(abs(Decimal(i)-Decimal(j)) for i, j in zip(u["zeros"], v["zeros"], strict=True))
                <= previous.AGREEMENT, "Reference convergence failure")
    roots = [x["searches"][-1]["zeros"] for x in ref["forms"]]
    gap = [max(abs(Decimal(str(i))-Decimal(j)) for i, j in
               zip(w["first_three"], z[:3], strict=True)) if len(w["first_three"]) == 3 else None
           for w, z in zip(wave, roots, strict=True)]
    bench = max(Decimal(r["published_gap"]) for r in ref["benchmark"])
    require(bench <= previous.AGREEMENT, "Published controls differ")
    return roots, dict(wave_accurate=sum(g is not None and g < Decimal(".001") for g in gap),
                       wave_max=float(max(g for g in gap if g is not None)), published_max=float(bench),
                       max_mesh_shift=max(float(r["mesh_gap"]) for r in ref["forms"]))


def score(frozen, decisions, wave, views):
    require(frozen == load(MATCHES), "Matches changed after sealing")
    labels = frozen["labels"]
    roots, calibration = reference(labels, wave)
    summaries, masks, fourth = {}, {}, {}
    for name, rows in views.items():
        run = previous.measure(dict(labels=labels, wave=wave), rows, [z[3] for z in roots])
        require(previous.match_seal(run) == frozen["matches"][name], "Changed identities")
        s = run["summary"]
        require(s["tape_restored"] == STATES, "Unrestored packet")
        for field in ("match_pass", "fourth_pass", "both_pass", "tape_bytes"):
            del s[field]
        s["failed"] = [r["index"] for r in run["rows"] if not r["end_to_end"]]
        if name == "adaptive":
            details = run["rows"]
        masks[name] = np.array([[v is not None and v <= 30000000 for v in line]
                                for line in run["census"]["distances"]])
        fourth[name] = np.array([r["fourth"] is not None and abs(Decimal(str(r["fourth"]))-
                                Decimal(z[3])) <= previous.MARGIN for r, z in zip(rows, roots, strict=True)])
        require(accepted(masks[name], fourth[name]) == (s["correct_identity"],
                s["fourth_end_to_end"], s["wrong_threshold_pairs"]), "Vector score mismatch")
        summaries[name] = s
        print(name, s["correct_identity"], s["fourth_all_labels"]["within"],
              s["fourth_end_to_end"], s["wrong_threshold_pairs"])
    for d, r, x in zip(details, decisions, load(SEEDS)["forms"], strict=True):
        d.update(width=r["width"], budget=r["budget"],
                 r_gap=abs(r["trace"][-1]["fitted_r"]-float(x["r"])))
    ns = policy.a.PATH
    stack = np.stack([masks[str(n)].T for n in ns])
    heldout = np.stack([fourth[str(n)] for n in ns])
    chosen = np.array([ns.index(r["budget"]) for r in decisions])
    ix = np.arange(STATES)
    require(np.array_equal(stack[chosen, ix].T, masks["same_budget_8"]) and
            np.array_equal(heldout[chosen, ix], fourth["same_budget_8"]), "Control mismatch")
    rng = np.random.default_rng(538051)
    outcomes = []
    for _ in range(2000):
        perm = rng.permutation(chosen)
        outcomes.append(accepted(stack[perm, ix].T, heldout[perm, ix]))
    trial = summaries["adaptive"]
    total = sum(d["budget"] for d in decisions)
    complete = trial["fourth_end_to_end"] == STATES and trial["wrong_threshold_pairs"] == 0
    counts = Counter(str(d["budget"]) for d in decisions)
    cost = dict(coefficients=total, mean=total/STATES, budgets=dict(counts),
                fits=sum(len(t["fits"]) for d in decisions for t in d["trace"]),
                triple_scans=sum(len(t["triples"]) for d in decisions for t in d["trace"]),
                fourth_scans=sum(d["width"] is not None for d in decisions),
                refusals=sum(d["width"] is None for d in decisions),
                fixed_fits={str(n): sum(r[str(n)]["fit_calls"] for r in load(policy.FIXED)["rows"])
                            for n in ns})
    return dict(states=STATES, summaries=summaries, details=details, cost=cost, calibration=calibration,
                shuffled_width8=describe(outcomes, trial["fourth_end_to_end"]),
                target_met=complete and total < 11*STATES and calibration["wave_accurate"] == STATES,
                reference_sha256=digest(REF), matches_sha256=digest(MATCHES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("match", "score"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    packet = observations()
    if args.stage == "match":
        record(MATCHES, packet[0], args.write)
    else:
        record(RESULTS, score(*packet), args.write)
