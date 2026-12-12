"""Replay the fixed ten-prime prediction and separate Mellin reference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 ten-prime transfer and fourth-root accuracy at r 60 to 70
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR_BAND = HERE.parent/"spectral_50_60"
SHARED_RUN = HERE.parent/"spectral_40_50"
sys.path.insert(1,str(SHARED_RUN))
from run import SOURCE_FILES, load
from apparatus import borrow
from budget_sweep import measure
from cohort import record
from evaluate import MARGIN, SCALE, gap, rounded, root_error
from inputs import DATA, PRIMES, RANGES, hash_bytes, require
from instruments import prime_view
from mellin_reference import AGREEMENT, reference_row
from predict import unique_pairs, wave_readout
from strict_match import root_scan, score

STATES = 47
TEN = PRIMES[:10]
FIXTURE = HERE/"fixture.json"
REFERENCE_INPUTS = HERE/"reference_inputs.json"
PREDICTIONS = HERE/"predictions.json"
REFERENCES = HERE/"references.json"
RESULTS = HERE/"results.json"
PRIOR_PACKET = "55677d8cf523d16e14abca6e184bcaac871ada16ec6aac88cd5661d765e0e914"


def source_hashes():
    files = SOURCE_FILES + (HERE/"PROTOCOL.md", Path(__file__))
    return {os.path.relpath(p,HERE):hash_bytes(p.read_bytes()) for p in files}


def capture(source, independent):
    parent = load(DATA)
    raw = [(source/name).read_bytes() for name in RANGES]
    require(list(map(hash_bytes,raw)) == parent["range_sha256"],"Catalogue slice hashes drifted")
    indices,rows = [],[]
    for line in b"".join(raw).splitlines()[:-1]:
        label,level,r,odd,fricke,values = line.split(b":",5)
        if level != b"1":
            continue
        index = int(label.split(b".")[3])
        indices.append(index)
        radius = r.decode("ascii")
        if odd != b"1" or not 60 <= Decimal(radius) < 70:
            continue
        coefficients = json.loads(values,parse_float=str,parse_int=str)
        require(len(coefficients) == 1000 and Decimal(coefficients[0]) == 1 and fricke == b"1",
                f"Bad coefficient source row {index}")
        row = dict(index=index,r=radius,row_sha256=hash_bytes(line))
        if independent:
            row["coefficients"] = coefficients[:256]
        else:
            row["weights"] = [coefficients[p-1] for p in TEN]
        rows.append(row)
    require(sorted(indices) == list(range(1,2203)),"Incomplete level-one catalogue")
    prior_sources = [parent,load(HERE.parent/"hardening"/"panel.json"),
                     load(HERE.parent/"five_prime_validation"/"fixture.json"),
                     load(SHARED_RUN/"fixture.json"),load(PRIOR_BAND/"fixture.json")]
    seen = {form["index"] for doc in prior_sources for form in doc["forms"]}
    require(len(rows) == STATES and seen.isdisjoint(r["index"] for r in rows),"Wrong holdout")
    data = dict(forms=sorted(rows,key=lambda row:row["index"]),
                source=parent["arithmetic_release"],prefix_sha256=parent["range_sha256"])
    if independent:
        raw = (PRIOR_BAND/"reference_inputs.json").read_bytes()
        require(hash_bytes(raw) == PRIOR_PACKET,"Benchmark packet changed")
        data["benchmark"] = json.loads(raw)["benchmark"]
    else:
        data["primes"] = TEN
    return data


def prime_readout(weights,rng):
    packet,receipt = borrow(np.column_stack((TEN,weights)),rng)
    task,fit = prime_view(packet[:,0].astype(int),packet[:,1],maximum=72)
    roots = root_scan(task)
    return dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                fit=fit,receipt=receipt)


def predict():
    raw = FIXTURE.read_bytes()
    fixture = json.loads(raw)
    hashes = source_hashes()
    forms = fixture["forms"]
    labels = [row["index"] for row in forms]
    require(len(forms) == STATES and fixture["primes"] == list(TEN)
            and all(len(f["weights"]) == len(TEN) for f in forms),"Wrong observation fixture")
    rng_a,rng_b = [np.random.default_rng(s) for s in np.random.SeedSequence(538032).spawn(2)]
    order_a,order_b = [rng.permutation(STATES).tolist() for rng in (rng_a,rng_b)]
    a = [wave_readout(float(forms[i]["r"]),rng_a) for i in order_a]
    b = [prime_readout([float(x) for x in forms[i]["weights"]],rng_b) for i in order_b]
    wave = [a[order_a.index(i)] for i in range(STATES)]
    prime = [b[order_b.index(i)] for i in range(STATES)]
    census = score([r["first_three"] for r in wave],[r["first_three"] for r in prime],3)
    decisions = [[labels[i],labels[j]] for i,j in unique_pairs(census["distances"],int(MARGIN*SCALE))]
    print(f"{sum(i==j for i,j in decisions)}/{STATES} correct identities, "
          f"{census['false']} wrong threshold pairs",flush=True)
    require(raw == FIXTURE.read_bytes() and hashes == source_hashes(),"Prediction sources changed")
    return dict(labels=labels,wave=wave,prime=prime,census=census,decisions=decisions,
                orders=[order_a,order_b],fixture_sha256=hash_bytes(raw),sources=hashes)


def reference(gp):
    raw = REFERENCE_INPUTS.read_bytes()
    inputs = json.loads(raw)
    hashes = source_hashes()
    version = subprocess.run([gp,"--version"],capture_output=True,text=True,check=True)
    label = (version.stdout+version.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in label,"Use PARI/GP 2.17.3")
    worker = partial(reference_row,gp)
    benchmark = [worker(x) for x in inputs["benchmark"]]
    require(len(benchmark) == 4 and all(row["valid"] and
            Decimal(row["published_max_error"]) <= AGREEMENT for row in benchmark),
            f"Published benchmark failed: {benchmark}")
    rows = []
    with ThreadPoolExecutor(max_workers=2) as workers:
        for i,row in enumerate(workers.map(worker,inputs["forms"]),start=1):
            rows.append(row)
            print(f"Mellin state {i}/{STATES}: {row['index']} usable={row['valid']}",flush=True)
    require(raw == REFERENCE_INPUTS.read_bytes() and hashes == source_hashes(),
            "Reference sources changed")
    return dict(version=label,benchmark=benchmark,forms=rows,
                fixture_sha256=hash_bytes(raw),sources=hashes)


def evaluate():
    raw_p,raw_r = PREDICTIONS.read_bytes(),REFERENCES.read_bytes()
    sealed,refs = json.loads(raw_p),json.loads(raw_r)
    hashes = source_hashes()
    require(sealed["sources"] == refs["sources"] == hashes,"Sealed source changed")
    require(sealed["fixture_sha256"] == hash_bytes(FIXTURE.read_bytes()) and
            refs["fixture_sha256"] == hash_bytes(REFERENCE_INPUTS.read_bytes()),"Frozen inputs changed")
    observations,packet = load(FIXTURE),load(REFERENCE_INPUTS)
    require(len(sealed["labels"]) == STATES and sealed["labels"]
            == [r["index"] for r in observations["forms"]]
            == [r["index"] for r in packet["forms"]]
            == [r["index"] for r in refs["forms"]],"Wrong reference labels")
    for a,b,c in zip(observations["forms"],packet["forms"],refs["forms"],strict=True):
        require(a["row_sha256"] == b["row_sha256"] == c["row_sha256"] and a["r"] == b["r"]
                and a["weights"] == [b["coefficients"][p-1] for p in TEN],"Wrong reference input row")
    zeros = [r["searches"][-1]["zeros"] if r["valid"] else [] for r in refs["forms"]]
    targets = [z[3] if z else None for z in zeros]
    measured = measure(sealed,sealed["prime"],targets)
    require(measured["census"] == sealed["census"] and measured["decisions"] == sealed["decisions"],
            "Identity decisions changed after sealing")
    wave_errors = []
    for label,w,z,t in zip(sealed["labels"],sealed["wave"],zeros,targets,strict=True):
        first = root_error([Decimal(str(v)) for v in w["first_three"]],z[:3])
        fourth = gap(None if w["fourth"] is None else str(w["fourth"]),t)
        wave_errors.append(dict(index=label,first_three=rounded(first),fourth=rounded(fourth)))
    summary = measured["summary"]
    for key in ("match_pass","fourth_pass","both_pass"):
        del summary[key]
    summary["full_identity"] = summary["correct_identity"] == STATES and summary["wrong_threshold_pairs"] == 0
    summary["full_coverage"] = summary["full_identity"] and summary["fourth_end_to_end"] == STATES
    summary["reference_usable"] = sum(t is not None for t in targets)
    print(json.dumps(summary,sort_keys=True),flush=True)
    return dict(states=STATES,primes=TEN,margin=str(MARGIN),summary=summary,
                rows=measured["rows"],wave_reference_errors=wave_errors,
                predictions_sha256=hash_bytes(raw_p),references_sha256=hash_bytes(raw_r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("capture","capture-reference","predict","reference","evaluate"))
    parser.add_argument("--source",type=Path)
    parser.add_argument("--gp",default=os.environ.get("PARI_GP","gp"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.stage in ("capture","capture-reference"):
        require(args.source is not None,"Capture requires --source with the catalogue slices")
        independent = args.stage == "capture-reference"
        record(REFERENCE_INPUTS if independent else FIXTURE,capture(args.source,independent),args.write)
    elif args.stage == "predict":
        record(PREDICTIONS,predict(),args.write)
    elif args.stage == "reference":
        record(REFERENCES,reference(args.gp),args.write)
    else:
        record(RESULTS,evaluate(),args.write)
