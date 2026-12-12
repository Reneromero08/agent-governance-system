"""Check the existing 30-term wave resolution against the frozen ten-prime view.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B resolution_check.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 sensitivity to wave reconstruction resolution in the 60 to 70 band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic on a finite set of published odd Maass forms
"""
import argparse
from decimal import Decimal
import json

import numpy as np

from transfer import FIXTURE, HERE, PREDICTIONS, REFERENCES, STATES, source_hashes
from apparatus import U, borrow
from budget_sweep import measure
from cohort import record
from collocation import reconstruct
from evaluate import MARGIN, rounded, root_error
from inputs import hash_bytes, require
from strict_match import root_scan, series_task

WAVE = HERE/"resolution_wave.json"
REPORT = HERE/"resolution_check.json"
PREDICTION_SHA = "4624f8fc9798b56e2b837f95462753f3f0330ad865a777dc88c69ee659576a0a"
TERMS, QUADRATURE = 30,384


def frozen():
    raw = PREDICTIONS.read_bytes()
    require(hash_bytes(raw) == PREDICTION_SHA,"Primary prediction seal changed")
    baseline = json.loads(raw)
    require(baseline["sources"] == source_hashes() and
            baseline["fixture_sha256"] == hash_bytes(FIXTURE.read_bytes()),
            "Frozen model or observation metadata changed")
    return baseline


def sample_wave(r,rng):
    signal,info = reconstruct(r,U,terms=TERMS,quadrature=QUADRATURE)
    scale = (-1 if rng.integers(2) else 1)*rng.uniform(.5,2.)
    sample,receipt = borrow(scale*signal,rng)
    roots = root_scan(series_task(U,sample))
    return dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                residual=info["heldout_error"],rank=info["rank"],receipt=receipt)


def wave():
    baseline = frozen()
    forms = json.loads(FIXTURE.read_bytes())["forms"]
    rng = np.random.default_rng(np.random.SeedSequence(538032).spawn(2)[0])
    order = rng.permutation(STATES).tolist()
    require(order == baseline["orders"][0],"Wave acquisition order changed")
    readings = [sample_wave(float(forms[i]["r"]),rng) for i in order]
    ordered = [readings[order.index(i)] for i in range(STATES)]
    for old,new in zip(baseline["wave"],ordered,strict=True):
        require(old["receipt"]["before"] == new["receipt"]["before"],
                "Acquisition bytes differ before borrowing")
    return dict(labels=baseline["labels"],wave=ordered,terms=TERMS,quadrature=QUADRATURE,
                baseline_sha256=PREDICTION_SHA,code_sha256=hash_bytes((HERE/"resolution_check.py").read_bytes()))


def errors(values,target):
    return rounded(root_error([Decimal(str(x)) for x in values],target))


def evaluate():
    baseline = frozen()
    wave_raw,ref_raw = WAVE.read_bytes(),REFERENCES.read_bytes()
    refined,refs = json.loads(wave_raw),json.loads(ref_raw)
    require(refined["baseline_sha256"] == PREDICTION_SHA and
            refined["code_sha256"] == hash_bytes((HERE/"resolution_check.py").read_bytes()),
            "Resolution diagnostic custody changed")
    require(baseline["labels"] == refined["labels"] == [x["index"] for x in refs["forms"]]
            and refs["sources"] == baseline["sources"],"Diagnostic inputs differ")
    zeros = [x["searches"][-1]["zeros"] if x["valid"] else [] for x in refs["forms"]]
    targets = [z[3] if z else None for z in zeros]
    scored = measure(refined,baseline["prime"],targets)
    del scored["prime"]
    summary = scored["summary"]
    for key in ("match_pass","fourth_pass","both_pass"):
        del summary[key]
    summary["full_coverage"] = (summary["correct_identity"] == STATES and
                                summary["wrong_threshold_pairs"] == 0 and
                                summary["fourth_end_to_end"] == STATES)
    summary["largest_heldout_residual"] = max(x["residual"] for x in refined["wave"])
    for row,a,b,c,z in zip(scored["rows"],baseline["wave"],refined["wave"],baseline["prime"],zeros,strict=True):
        row.update(baseline_wave_error=errors(a["first_three"],z[:3]),
                   refined_wave_error=errors(b["first_three"],z[:3]),
                   arithmetic_error=errors(c["first_three"],z[:3]))
    print(json.dumps(summary,sort_keys=True),flush=True)
    return dict(states=STATES,margin=str(MARGIN),prediction_sha256=PREDICTION_SHA,
                wave_sha256=hash_bytes(wave_raw),references_sha256=hash_bytes(ref_raw),**scored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("wave","evaluate"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.stage == "wave":
        record(WAVE,wave(),args.write)
    else:
        record(REPORT,evaluate(),args.write)
