"""Check the prime fit with more of its inverse Mellin contour.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B arithmetic_window.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 ten-prime sensitivity to inverse Mellin truncation in the 70 to 80 band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical diagnostic on a finite set of published odd Maass forms
"""
import argparse
import json
from pathlib import Path

import numpy as np

from run_band import FIXTURE, HERE, PREDICTIONS, REFERENCES, STATES, TEN, first_three_match, sources
from apparatus import borrow
from budget_sweep import measure
from cohort import record
from evaluate import MARGIN
from inputs import hash_bytes, require
from instruments import ReflectionModel
from prime_observer import Dirichlet
from reflection import critical_function
from strict_match import root_scan

SOLVES = HERE/"arithmetic_window_predictions.json"
REPORT = HERE/"arithmetic_window_results.json"
PREDICTION_SHA = "2360a98e294a0501ccca4374560d58351fced94b90d93397a3258388a16de7c0"
LIMIT = 144


def frozen():
    raw = PREDICTIONS.read_bytes()
    require(hash_bytes(raw)==PREDICTION_SHA,"Primary predictions changed")
    sealed = json.loads(raw)
    require(sealed["sources"]==sources() and
            sealed["fixture_sha256"]==hash_bytes(FIXTURE.read_bytes()),"Frozen model changed")
    return sealed


def readout(weights,rng):
    packet,receipt = borrow(np.column_stack((TEN,weights)),rng)
    series = Dirichlet(packet[:,0].astype(int),packet[:,1])
    line = 2.5+1j*np.arange(-8*LIMIT,8*LIMIT+1)/8
    u = np.arange(5)*.08
    coords = np.r_[-u[::-1],u[1:]]
    spectrum = series.evaluate(line)
    spectrum[[0,-1]] *= .5
    model = ReflectionModel(np.exp(-(line[:,None]-.5)*coords),line,spectrum)
    r,defect = model.fit(82)
    roots = root_scan(critical_function(series,r))
    return dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                fit=dict(r=round(float(r),10),defect=defect),receipt=receipt)


def predict():
    sealed = frozen()
    fixture = json.loads(FIXTURE.read_bytes())
    labels = sealed["labels"]
    require(labels==[r["index"] for r in fixture["forms"]] and fixture["primes"]==list(TEN),
            "Wrong prime panel")
    rng = np.random.default_rng(np.random.SeedSequence(538032).spawn(3)[1])
    order = rng.permutation(STATES).tolist()
    require(order==sealed["orders"][1],"Prime observation order changed")
    observed = [readout([float(a) for a in fixture["forms"][i]["weights"]],rng) for i in order]
    prime = [observed[order.index(i)] for i in range(STATES)]
    require([r["receipt"] for r in prime]==[r["receipt"] for r in sealed["prime"]],
            "Prime observations differ from original")
    matches = {}
    for key,view in sealed["views"].items():
        m = first_three_match(labels,view["wave"],prime)
        matches[key] = dict(decisions=m["decisions"],wrong_pairs=m["census"]["false"])
    return dict(labels=labels,prime=prime,limit=LIMIT,matches=matches,
                original_prediction_sha256=PREDICTION_SHA,
                code_sha256=hash_bytes(Path(__file__).read_bytes()))


def evaluate():
    sealed = frozen()
    raw,raw_refs = SOLVES.read_bytes(),REFERENCES.read_bytes()
    diagnostic,refs = json.loads(raw),json.loads(raw_refs)
    require(diagnostic["code_sha256"]==hash_bytes(Path(__file__).read_bytes())
            and diagnostic["original_prediction_sha256"]==PREDICTION_SHA,"Diagnostic seal changed")
    ids = sealed["labels"]
    require(ids==diagnostic["labels"]==[r["index"] for r in refs["forms"]]
            and refs["sources"]==sealed["sources"],"Wrong reference labels")
    targets = [r["searches"][-1]["zeros"][3] if r["valid"] else None for r in refs["forms"]]
    scores = {}
    for key,view in sealed["views"].items():
        result = measure(dict(labels=ids,wave=view["wave"]),diagnostic["prime"],targets)
        summary = result["summary"]
        require(result["decisions"]==diagnostic["matches"][key]["decisions"]
                and summary["wrong_threshold_pairs"]==diagnostic["matches"][key]["wrong_pairs"],
                "Diagnostic matches changed after prediction")
        for k in ("match_pass","fourth_pass","both_pass"):
            del summary[k]
        summary["full_coverage"] = (summary["correct_identity"]==STATES and
                                    summary["wrong_threshold_pairs"]==0 and summary["fourth_end_to_end"]==STATES)
        scores[key] = dict(summary=summary,rows=result["rows"])
        print(key,json.dumps(summary,sort_keys=True),flush=True)
    return dict(primes=TEN,margin=str(MARGIN),states=STATES,limit=LIMIT,scores=scores,
                diagnostic_prediction_sha256=hash_bytes(raw),references_sha256=hash_bytes(raw_refs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","evaluate"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.stage=="predict":
        record(SOLVES,predict(),args.write)
    else:
        record(REPORT,evaluate(),args.write)
