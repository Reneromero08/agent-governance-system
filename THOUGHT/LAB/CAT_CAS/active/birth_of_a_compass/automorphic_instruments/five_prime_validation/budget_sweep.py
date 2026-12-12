"""Sweep the six-, seven- and eight-prime budgets on the sealed Maass panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B budget_sweep.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 prime observation budget for cross-view identification and fourth-root accuracy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
from decimal import Decimal
import json

import numpy as np

from cohort import HERE, record
from evaluate import MARGIN, SCALE, SEALED, can_score, check_matrix, error_stats, gap, rounded
from inputs import PRIMES, encode, hash_bytes, require
from predict import prime_readout, unique_pairs
from strict_match import score

REPORT = HERE / "budget_sweep.json"
BUDGETS = (5,6,7,8)
MIN_SUCCESSES = 19
MAX_WRONG_PAIRS = 1
CUSTODY = {
    "predictions.json": SEALED,
    "fixture.json": "f7a3273d2030eac41ca1e8b3de0586e434540d295e610784c2f6a46fe54982a9",
    "reference_inputs.json": "16a99e30e2f0051b7c0e6cf97ad2aa79395044ff24c74da97efda1ff600c3498",
    "mellin_references.json": "dd5b595b61c88a4c50533cc7809c8bd6c211a516d2e126bba8e91246707ebeab",
    "results.json": "1a1bc3b7079de4ecdcbf37e3f1b41b28905a1bf0f880c8245de49b9bac0016fd",
}


def frozen(name):
    raw = (HERE/name).read_bytes()
    require(hash_bytes(raw) == CUSTODY[name], f"Frozen input changed: {name}")
    return json.loads(raw)


def observe(primes, packets, sealed_order):
    rng = np.random.default_rng(np.random.SeedSequence(538032).spawn(2)[1])
    order = rng.permutation(len(packets)).tolist()
    require(order == sealed_order, "Prime acquisition order changed")
    observations = [prime_readout(primes,packets[i],rng) for i in order]
    return [observations[order.index(i)] for i in range(len(packets))]


def acquire_all(baseline):
    fixture = frozen("fixture.json")
    coefficients = frozen("reference_inputs.json")
    labels = baseline["labels"]
    require(len(labels) == 22 and labels == [r["index"] for r in fixture["forms"]]
            == [r["index"] for r in coefficients["forms"]], "Holdout labels changed")
    for a,b in zip(fixture["forms"],coefficients["forms"],strict=True):
        require(a["row_sha256"] == b["row_sha256"] and a["r"] == b["r"]
                and a["weights"] == [b["coefficients"][p-1] for p in fixture["primes"]],
                "Coefficient packet differs from frozen release row")
    out = {}
    for count in BUDGETS:
        primes = PRIMES[:count]
        packets = [[float(r["coefficients"][p-1]) for p in primes] for r in coefficients["forms"]]
        out[count] = observe(primes,packets,baseline["orders"][1])
    require(out[5] == baseline["prime"], "Five-prime predictions did not replay exactly")
    return out


def measure(baseline, prime, targets):
    labels,wave = baseline["labels"],baseline["wave"]
    census = score([r["first_three"] for r in wave],[r["first_three"] for r in prime],3)
    matches = [[labels[i],labels[j]] for i,j in unique_pairs(census["distances"],int(MARGIN*SCALE))]
    run = dict(labels=labels,wave=wave,prime=prime,census=census,decisions=matches)
    # Bind the integer scorer to a second calculation using exact recorded decimals.
    decimal_run = json.loads(encode(run),parse_float=Decimal)
    matrix,pairing = check_matrix(decimal_run)
    pairs = zip(labels,decimal_run["prime"],targets,strict=True)
    rows = []
    all_errors, identified_errors = [], []
    for i,(label,root,target) in enumerate(pairs):
        selected = pairing.get(label)
        error = gap(root["fourth"],target)
        correct = selected == label
        if correct:
            identified_errors.append(error)
        all_errors.append(error)
        rows.append(dict(index=label,identified_as=selected,identity_correct=correct,
                         true_pair_gap=rounded(matrix[i][i]),fourth_error_on_true_label=rounded(error),
                         end_to_end=correct and can_score(error)))
    identified = sum(row["identity_correct"] for row in rows)
    end_to_end = sum(row["end_to_end"] for row in rows)
    match_pass = identified >= MIN_SUCCESSES and census["false"] <= MAX_WRONG_PAIRS
    summary = dict(correct_identity=identified,wrong_threshold_pairs=census["false"],
                   wrong_unique=len(matches)-identified,nearest_correct=census["nearest"],
                   fourth_on_identified=error_stats(identified_errors),fourth_all_labels=error_stats(all_errors),
                   fourth_end_to_end=end_to_end,match_pass=match_pass,
                   fourth_pass=end_to_end >= MIN_SUCCESSES,
                   both_pass=match_pass and end_to_end >= MIN_SUCCESSES,
                   tape_bytes=sum(p["receipt"]["bytes"] for p in prime),
                   tape_restored=sum(p["receipt"]["before"]==p["receipt"]["after"] for p in prime))
    return dict(summary=summary,rows=rows,prime=prime,census=census,decisions=matches)


def sweep():
    baseline = frozen("predictions.json")
    predictions = acquire_all(baseline)
    # The reference ordinates enter only after all prediction packets are complete.
    references = frozen("mellin_references.json")
    require(baseline["labels"] == [r["index"] for r in references["forms"]]
            and all(r["valid"] for r in references["forms"]), "Reference panel differs")
    targets = [row["searches"][-1]["zeros"][3] for row in references["forms"]]
    records = {n:measure(baseline,predictions[n],targets) for n in BUDGETS}
    first = records[5]
    last = frozen("results.json")["summary"]
    require(first["census"] == baseline["census"] and first["decisions"] == baseline["decisions"]
            and first["summary"]["correct_identity"] == last["unique_correct"]
            and first["summary"]["fourth_end_to_end"] == last["fourth_end_to_end"]
            and first["summary"]["fourth_on_identified"] == last["fourth_prime_identified"],
            "Five-prime score changed")
    passing = [n for n in BUDGETS if records[n]["summary"]["both_pass"]]
    source_hashes = {name:hash_bytes((HERE/name).read_bytes())
                     for name in ("budget_sweep.py","evaluate.py")}
    return dict(states=len(targets),labels=baseline["labels"],primes=PRIMES[:max(BUDGETS)],
                margin=str(MARGIN),min_successes=MIN_SUCCESSES,max_wrong_pairs=MAX_WRONG_PAIRS,
                smallest_tested_passing=min(passing,default=None),budgets=records,
                sources=CUSTODY | source_hashes | baseline["sources"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = sweep()
    record(REPORT,data,args.write)
    for n,budget in data["budgets"].items():
        print(f"{n} primes",json.dumps(budget["summary"],sort_keys=True))
    print("Smallest tested budget passing both",data["smallest_tested_passing"])
