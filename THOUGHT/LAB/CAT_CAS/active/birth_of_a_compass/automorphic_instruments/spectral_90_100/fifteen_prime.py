"""Score fifteen prime weights against the frozen wave views on the 90 to 100 panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fifteen_prime.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fifteen-prime transfer with stabilized waves and wider arithmetic integration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
import json
from pathlib import Path

import numpy as np

from run_band import FIXTURE, HERE, MELLIN_LIMIT, PREDICTIONS, REFERENCE_INPUTS, REFERENCES, STATES, FOURTEEN, sources
from apparatus import borrow
from budget_sweep import measure
from cohort import record
from evaluate import MARGIN
from inputs import PRIMES, hash_bytes, require
from instruments import ReflectionModel
from prime_observer import Dirichlet
from reflection import critical_function
from strict_match import root_scan

REPORT = HERE/"fifteen_prime.json"
FIFTEEN = PRIMES[:15]
PREDICTION_SHA = "ceaa0ca118d4b826d0e6dadced17ad0be5af2b0a22514567e36665719955b5f5"
INPUT_SHA = "6669a478429965ec53503c571863198b3b9550d73bf7645ffc5f8dc1bd03f646"
REFERENCE_SHA = "d79cc139dd2835e9b23ef8840632d0b3e1f2a158651950cd427776fe64d9fbe8"


def frozen(path,digest):
    raw = path.read_bytes()
    require(hash_bytes(raw)==digest,f"Frozen file changed: {path.name}")
    return json.loads(raw)


def observe(weights,rng,line,kernel):
    packet,receipt = borrow(np.column_stack((FIFTEEN,weights)),rng)
    series = Dirichlet(packet[:,0].astype(int),packet[:,1])
    spectrum = series.evaluate(line)
    spectrum[[0,-1]] *= .5
    model = ReflectionModel(kernel,line,spectrum)
    r,defect = model.fit(102)
    roots = root_scan(critical_function(series,r))
    return dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                fit=dict(r=round(float(r),10),defect=defect),receipt=receipt)


def predict(sealed,fixture,packet):
    require(FIFTEEN[:-1]==FOURTEEN and FIFTEEN[-1]==47 and
            fixture["primes"]==list(FOURTEEN) and MELLIN_LIMIT==144,"Unexpected prime prefix or window")
    labels = sealed["labels"]
    require(len(labels)==STATES and labels==[r["index"] for r in fixture["forms"]]
            ==[r["index"] for r in packet["forms"]],"Wrong 69-state panel")
    weights = []
    for obs,row in zip(fixture["forms"],packet["forms"],strict=True):
        values = [row["coefficients"][p-1] for p in FIFTEEN]
        require(obs["row_sha256"]==row["row_sha256"] and values[:-1]==obs["weights"],
                "Prime prefix differs from frozen observations")
        weights.append([float(x) for x in values])
    rng = np.random.default_rng(np.random.SeedSequence(538032).spawn(3)[1])
    order = rng.permutation(STATES).tolist()
    require(order==sealed["orders"][1],"Prime acquisition order changed")
    line = 2.5+1j*np.arange(-8*MELLIN_LIMIT,8*MELLIN_LIMIT+1)/8
    u = np.arange(5)*.08
    kernel = np.exp(-(line[:,None]-.5)*np.r_[-u[::-1],u[1:]])
    observed = [observe(weights[i],rng,line,kernel) for i in order]
    return [observed[order.index(i)] for i in range(STATES)]


def experiment():
    sealed = frozen(PREDICTIONS,PREDICTION_SHA)
    require(sealed["sources"]==sources(),"Registered instrument source changed")
    prime = predict(sealed,frozen(FIXTURE,sealed["fixture_sha256"]),frozen(REFERENCE_INPUTS,INPUT_SHA))

    # Load independent reference ordinates after the fifteen-prime predictions.
    refs = frozen(REFERENCES,REFERENCE_SHA)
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
    return dict(labels=labels,primes=FIFTEEN,states=STATES,margin=str(MARGIN),
                limit=MELLIN_LIMIT,prime=prime,scores=scores,
                original_prediction_sha256=PREDICTION_SHA,reference_inputs_sha256=INPUT_SHA,
                references_sha256=REFERENCE_SHA,code_sha256=hash_bytes(Path(__file__).read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    record(REPORT,experiment(),args.write)
