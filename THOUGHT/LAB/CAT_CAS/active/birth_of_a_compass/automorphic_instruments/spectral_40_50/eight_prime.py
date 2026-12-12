"""Replay the same 30-state experiment with the additional weight at prime 19.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B eight_prime.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 eight-prime follow-up on the 40 to 50 Maass spectral band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
import json

import numpy as np

from run import HERE, digests, prime_readout
from budget_sweep import measure
from cohort import record
from evaluate import MARGIN
from inputs import PRIMES, hash_bytes, require

REPORT = HERE/"eight_prime.json"
PRIME_COUNT = 8
CUSTODY = {
    "fixture.json": "ff1fb6a1091585203d8aeb9f7e0d4ef170622821817a936a79aa7a75407ebdef",
    "reference_inputs.json": "1be226faf9dbf5765f655c84a9b72c26928d19ae7737363029f71540ed9c079c",
    "predictions.json": "ce2d6832175c84805ec1981d80bbd26b7e8c8294c2528331afd8abfb8301063d",
    "references.json": "3601114498a87f1a727811cfe1b009a4e0406c879d2e3eabd16e7b8e3f0e8d24",
}


def frozen(name):
    raw = (HERE/name).read_bytes()
    require(hash_bytes(raw) == CUSTODY[name], f"Frozen data differs: {name}")
    return json.loads(raw)


def predict(primes, packets, expected_order):
    rng = np.random.default_rng(np.random.SeedSequence(538032).spawn(2)[1])
    order = rng.permutation(len(packets)).tolist()
    require(order == expected_order, "Prime observation order changed")
    observed = [prime_readout(primes,packets[i],rng) for i in order]
    return [observed[order.index(i)] for i in range(len(packets))]


def experiment():
    sealed = frozen("predictions.json")
    fixture = frozen("fixture.json")
    packet = frozen("reference_inputs.json")
    labels = sealed["labels"]
    require(len(labels) == 30 and labels == [r["index"] for r in fixture["forms"]]
            == [r["index"] for r in packet["forms"]], "The 30-state panel differs")
    require(sealed["sources"] == digests(), "Registered instrument source changed")
    primes = PRIMES[:PRIME_COUNT]
    require(primes[-1] == 19 and list(primes[:-1]) == fixture["primes"],
            "Unexpected eighth prime or prefix")
    weights = []
    for a,b in zip(fixture["forms"],packet["forms"],strict=True):
        coeff = [b["coefficients"][p-1] for p in primes]
        require(a["row_sha256"] == b["row_sha256"] and a["r"] == b["r"]
                and coeff[:-1] == a["weights"], "Prime inputs differ from frozen release row")
        weights.append([float(v) for v in coeff])
    prime = predict(primes,weights,sealed["budgets"]["7"]["order"])

    # Load the independent zero estimates only after completing the new predictions.
    ref = frozen("references.json")
    require(ref["fixture_sha256"] == CUSTODY["reference_inputs.json"]
            and ref["sources"] == sealed["sources"], "Independent reference custody changed")
    require(labels == [r["index"] for r in ref["forms"]], "Wrong reference labels")
    targets = [c["searches"][-1]["zeros"][3] if c["valid"] else None for c in ref["forms"]]
    result = measure(sealed,prime,targets)
    summary = result["summary"]
    for key in ("match_pass","fourth_pass","both_pass"):
        del summary[key]
    summary["full_identity"] = summary["correct_identity"] == len(labels) and summary["wrong_threshold_pairs"] == 0
    summary["full_coverage"] = summary["full_identity"] and summary["fourth_end_to_end"] == len(labels)
    summary["reference_usable"] = sum(t is not None for t in targets)
    return dict(states=len(labels),labels=labels,primes=primes,margin=str(MARGIN),**result,
                sources=CUSTODY | sealed["sources"] | {
                    "eight_prime.py":hash_bytes((HERE/"eight_prime.py").read_bytes())
                })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = experiment()
    record(REPORT,data,args.write)
    print(json.dumps(data["summary"],sort_keys=True))
