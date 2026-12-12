"""Score eleven prime weights on the fixed 70 to 80 Maass panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B eleven_prime.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 eleven-prime transfer with the wider arithmetic window
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
import json
from pathlib import Path

import numpy as np

from arithmetic_window import LIMIT, PREDICTION_SHA, frozen
from run_band import FIXTURE, HERE, REFERENCE_INPUTS, REFERENCES, STATES, TEN
from apparatus import borrow
from budget_sweep import measure
from cohort import record
from evaluate import MARGIN
from inputs import PRIMES, hash_bytes, require
from instruments import ReflectionModel
from prime_observer import Dirichlet
from reflection import critical_function
from strict_match import root_scan

REPORT = HERE/"eleven_prime.json"
ELEVEN = PRIMES[:11]
INPUT_SHA = "b410d6448e0d1e6d969ff25389f79e8b53a28b5c235c4e3c0e6f3876b857247c"
REFERENCE_SHA = "1835addcd52bf7e620021d3f3d1426b7356bda4c6ef8ad2df591190e43bdc1a2"


def observe(weights,rng,line,kernel):
    packet,receipt = borrow(np.column_stack((ELEVEN,weights)),rng)
    series = Dirichlet(packet[:,0].astype(int),packet[:,1])
    spectrum = series.evaluate(line)
    spectrum[[0,-1]] *= .5
    model = ReflectionModel(kernel,line,spectrum)
    r,defect = model.fit(82)
    roots = root_scan(critical_function(series,r))
    return dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                fit=dict(r=round(float(r),10),defect=defect),receipt=receipt)


def predict(sealed,fixture,packet):
    require(ELEVEN[:-1]==TEN and ELEVEN[-1]==31 and fixture["primes"]==list(TEN)
            and LIMIT==144,"Unexpected prime prefix or integration window")
    labels = sealed["labels"]
    require(len(labels)==STATES and labels==[r["index"] for r in fixture["forms"]]
            ==[r["index"] for r in packet["forms"]],"Wrong 52-state panel")
    weights = []
    for obs,row in zip(fixture["forms"],packet["forms"],strict=True):
        values = [row["coefficients"][p-1] for p in ELEVEN]
        require(obs["row_sha256"]==row["row_sha256"] and values[:-1]==obs["weights"],
                "Prime prefix differs from frozen observations")
        weights.append([float(x) for x in values])
    rng = np.random.default_rng(np.random.SeedSequence(538032).spawn(3)[1])
    order = rng.permutation(STATES).tolist()
    require(order==sealed["orders"][1],"Prime acquisition order changed")
    line = 2.5+1j*np.arange(-8*LIMIT,8*LIMIT+1)/8
    u = np.arange(5)*.08
    kernel = np.exp(-(line[:,None]-.5)*np.r_[-u[::-1],u[1:]])
    observed = [observe(weights[i],rng,line,kernel) for i in order]
    return [observed[order.index(i)] for i in range(STATES)]


def experiment():
    sealed = frozen()
    packet = REFERENCE_INPUTS.read_bytes()
    require(hash_bytes(packet)==INPUT_SHA,"Frozen coefficient packet changed")
    prime = predict(sealed,json.loads(FIXTURE.read_bytes()),json.loads(packet))

    # Open the independent reference ordinates after completing the predictions.
    raw_refs = REFERENCES.read_bytes()
    require(hash_bytes(raw_refs)==REFERENCE_SHA,"Frozen independent references changed")
    refs = json.loads(raw_refs)
    labels = sealed["labels"]
    require(labels==[r["index"] for r in refs["forms"]] and
            refs["sources"]==sealed["sources"] and refs["fixture_sha256"]==INPUT_SHA,
            "Wrong reference labels or fixture")
    targets = [r["searches"][-1]["zeros"][3] if r["valid"] else None for r in refs["forms"]]
    scores = {}
    for key,view in sealed["views"].items():
        result = measure(dict(labels=labels,wave=view["wave"]),prime,targets)
        summary = result["summary"]
        for k in ("match_pass","fourth_pass","both_pass"):
            del summary[k]
        summary["full_coverage"] = (summary["correct_identity"]==STATES and
                                    summary["wrong_threshold_pairs"]==0 and
                                    summary["fourth_end_to_end"]==STATES)
        scores[key] = dict(summary=summary,rows=result["rows"])
        print(key,json.dumps(summary,sort_keys=True),flush=True)
    return dict(labels=labels,primes=ELEVEN,states=STATES,margin=str(MARGIN),
                limit=LIMIT,prime=prime,scores=scores,
                original_prediction_sha256=PREDICTION_SHA,reference_inputs_sha256=INPUT_SHA,
                references_sha256=REFERENCE_SHA,
                source_sha256={p.name:hash_bytes(p.read_bytes()) for p in
                               (Path(__file__),HERE/"arithmetic_window.py")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    record(REPORT,experiment(),args.write)
