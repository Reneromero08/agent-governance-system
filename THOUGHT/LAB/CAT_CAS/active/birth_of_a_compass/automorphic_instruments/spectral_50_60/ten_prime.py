"""Replay the 38-state panel with the additional prime weight at 29.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B ten_prime.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 ten-prime follow-up on the 50 to 60 Maass spectral band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
import json

import numpy as np

from nine_prime import CUSTODY, NINE, frozen
from transfer import EIGHT, HERE, STATES, source_hashes
from apparatus import borrow
from budget_sweep import measure
from cohort import record
from evaluate import MARGIN
from inputs import PRIMES, hash_bytes, require
from instruments import prime_view
from strict_match import root_scan

REPORT = HERE/"ten_prime.json"
TEN = PRIMES[:10]


def observe(weights,rng):
    packet,receipt = borrow(np.column_stack((TEN,weights)),rng)
    task,fit = prime_view(packet[:,0].astype(int),packet[:,1],maximum=62)
    roots = root_scan(task)
    return dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                fit=fit,receipt=receipt)


def experiment():
    sealed = frozen("predictions.json")
    fixture = frozen("fixture.json")
    packet = frozen("reference_inputs.json")
    labels = sealed["labels"]
    require(len(labels) == STATES and labels == [r["index"] for r in fixture["forms"]]
            == [r["index"] for r in packet["forms"]],"The 38-state panel differs")
    require(sealed["sources"] == source_hashes(),"Registered instrument source changed")
    require(TEN[-1] == 29 and TEN[:-1] == NINE and list(EIGHT) == fixture["primes"],
            "Unexpected tenth prime or prefix")
    packets = []
    for a,b in zip(fixture["forms"],packet["forms"],strict=True):
        weights = [b["coefficients"][p-1] for p in TEN]
        require(a["row_sha256"] == b["row_sha256"] and a["r"] == b["r"]
                and weights[:len(EIGHT)] == a["weights"],"Prime inputs differ from frozen release row")
        packets.append([float(x) for x in weights])
    rng = np.random.default_rng(np.random.SeedSequence(538032).spawn(2)[1])
    order = rng.permutation(STATES).tolist()
    require(order == sealed["orders"][1],"Prime observation order changed")
    local = [observe(packets[i],rng) for i in order]
    prime = [local[order.index(i)] for i in range(STATES)]

    # The independent zero estimates enter only after the ten-prime predictions.
    ref = frozen("references.json")
    require(ref["fixture_sha256"] == CUSTODY["reference_inputs.json"]
            and ref["sources"] == sealed["sources"],"Independent reference custody changed")
    require(labels == [r["index"] for r in ref["forms"]],"Wrong reference labels")
    targets = [r["searches"][-1]["zeros"][3] if r["valid"] else None for r in ref["forms"]]
    result = measure(sealed,prime,targets)
    summary = result["summary"]
    for key in ("match_pass","fourth_pass","both_pass"):
        del summary[key]
    summary["full_identity"] = (summary["correct_identity"] == STATES and
                                summary["wrong_threshold_pairs"] == 0)
    summary["full_coverage"] = summary["full_identity"] and summary["fourth_end_to_end"] == STATES
    summary["reference_usable"] = sum(v is not None for v in targets)
    sources = {name:hash_bytes((HERE/name).read_bytes()) for name in ("nine_prime.py","ten_prime.py")}
    return dict(states=STATES,labels=labels,primes=TEN,margin=str(MARGIN),**result,
                sources=CUSTODY | sealed["sources"] | sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = experiment()
    record(REPORT,result,args.write)
    print(json.dumps(result["summary"],sort_keys=True))
