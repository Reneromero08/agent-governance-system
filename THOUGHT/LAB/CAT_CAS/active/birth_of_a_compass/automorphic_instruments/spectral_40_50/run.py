"""Replay prediction and independent reference stages for the 40 to 50 band.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 six- and seven-prime transfer on the next Maass spectral band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"five_prime_validation"
sys.path.insert(1,str(PREVIOUS))
from budget_sweep import measure
from cohort import record
from evaluate import MARGIN, SCALE, gap, rounded, root_error
from predict import unique_pairs, wave_readout
from apparatus import borrow
from inputs import DATA, PRIMES, RANGES, hash_bytes, require
from instruments import prime_view
from mellin_reference import AGREEMENT, reference_row
from strict_match import root_scan, score

FIXTURE = HERE/"fixture.json"
REFERENCE_INPUTS = HERE/"reference_inputs.json"
PREDICTIONS = HERE/"predictions.json"
REFERENCES = HERE/"references.json"
RESULTS = HERE/"results.json"
BUDGETS = (6,7)
STATES = 30
PRIOR_PACKET = "16a99e30e2f0051b7c0e6cf97ad2aa79395044ff24c74da97efda1ff600c3498"
SOURCE_FILES = (
    HERE/"PROTOCOL.md", HERE/"run.py", PREVIOUS/"budget_sweep.py",
    PREVIOUS/"cohort.py", PREVIOUS/"evaluate.py", PREVIOUS/"predict.py",
    PREVIOUS/"mellin_reference.py", PREVIOUS/"reference.py", HERE.parent/"apparatus.py",
    HERE.parent/"inputs.py", HERE.parent/"hardening"/"collocation.py",
    HERE.parent/"hardening"/"instruments.py", HERE.parent/"hardening"/"strict_match.py",
    HERE.parent/"prime_observer.py", HERE.parent/"reflection.py",
)


def digests():
    return {os.path.relpath(p,HERE):hash_bytes(p.read_bytes()) for p in SOURCE_FILES}


def load(path):
    return json.loads(path.read_bytes())


def capture(source, reference):
    prior = load(DATA)
    raw = [(source/n).read_bytes() for n in RANGES]
    require(list(map(hash_bytes,raw)) == prior["range_sha256"], "Catalogue slices differ")
    indices, rows = [], []
    primes = PRIMES[:max(BUDGETS)]
    for line in b"".join(raw).splitlines()[:-1]:
        label,level,r,odd,fricke,coefficients = line.split(b":",5)
        if level != b"1":
            continue
        index = int(label.split(b".")[3])
        indices.append(index)
        radius = r.decode("ascii")
        if odd != b"1" or not 40 <= Decimal(radius) < 50:
            continue
        values = json.loads(coefficients,parse_float=str,parse_int=str)
        require(len(values) == 1000 and Decimal(values[0]) == 1 and fricke == b"1",
                f"Invalid odd level-one row: {index}")
        row = dict(index=index,r=radius,row_sha256=hash_bytes(line))
        if reference:
            row["coefficients"] = values[:256]
        else:
            row["weights"] = [values[p-1] for p in primes]
        rows.append(row)
    require(sorted(indices) == list(range(1,2203)), "Incomplete level-one catalogue")
    seen = {f["index"] for t in (prior,load(HERE.parent/"hardening"/"panel.json"),
                                 load(PREVIOUS/"fixture.json")) for f in t["forms"]}
    require(len(rows) == STATES and seen.isdisjoint(r["index"] for r in rows), "Wrong holdout")
    report = dict(forms=sorted(rows,key=lambda row:row["index"]),
                  source=prior["arithmetic_release"],prefix_sha256=prior["range_sha256"])
    if reference:
        raw = (PREVIOUS/"reference_inputs.json").read_bytes()
        require(hash_bytes(raw) == PRIOR_PACKET, "Published benchmark packet changed")
        report["benchmark"] = json.loads(raw)["benchmark"]
    else:
        report["primes"] = primes
    return report


def prime_readout(primes,weights,rng):
    packet, receipt = borrow(np.column_stack((primes,weights)),rng)
    task,fit = prime_view(packet[:,0].astype(int),packet[:,1],maximum=52)
    roots = root_scan(task)
    return dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                fit=fit,receipt=receipt)


def predict():
    raw = FIXTURE.read_bytes()
    fixture = json.loads(raw)
    sources = digests()
    forms = fixture["forms"]
    require(len(forms) == STATES and fixture["primes"] == list(PRIMES[:max(BUDGETS)]),
            "Invalid prediction fixture")
    labels = [row["index"] for row in forms]
    streams = np.random.SeedSequence(538032).spawn(2)
    wave_rng = np.random.default_rng(streams[0])
    wave_order = wave_rng.permutation(STATES).tolist()
    samples = [wave_readout(float(forms[i]["r"]),wave_rng) for i in wave_order]
    wave = [samples[wave_order.index(i)] for i in range(STATES)]
    reports = {}
    for budget in BUDGETS:
        primes = fixture["primes"][:budget]
        packets = [[float(a) for a in f["weights"][:budget]] for f in forms]
        require(all(len(p)==budget for p in packets),"Invalid prime packet")
        rng = np.random.default_rng(streams[1])
        order = rng.permutation(STATES).tolist()
        acquired = [prime_readout(primes,packets[i],rng) for i in order]
        prime = [acquired[order.index(i)] for i in range(STATES)]
        census = score([r["first_three"] for r in wave],[r["first_three"] for r in prime],3)
        decisions = [[labels[i],labels[j]] for i,j in unique_pairs(census["distances"],int(MARGIN*SCALE))]
        reports[budget] = dict(prime=prime,census=census,decisions=decisions,order=order)
        print(f"{budget} primes: {sum(a==b for a,b in decisions)}/{STATES} correct identities, "
              f"{census['false']} wrong threshold pairs",flush=True)
    require(raw == FIXTURE.read_bytes() and sources == digests(), "Prediction inputs changed")
    return dict(labels=labels,wave=wave,wave_order=wave_order,budgets=reports,
                fixture_sha256=hash_bytes(raw),sources=sources)


def reference(gp):
    raw = REFERENCE_INPUTS.read_bytes()
    data = json.loads(raw)
    version = subprocess.run([gp,"--version"],capture_output=True,text=True,check=True)
    version = (version.stdout+version.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version,"Use PARI/GP 2.17.3")
    sources = digests()
    benchmark = [reference_row(gp,row) for row in data["benchmark"]]
    require(len(benchmark) == 4 and all(row["valid"]
            and Decimal(row["published_max_error"]) <= AGREEMENT for row in benchmark),
            f"Published benchmark failed: {benchmark}")
    out = []
    for i,row in enumerate(data["forms"],start=1):
        case = reference_row(gp,row)
        out.append(case)
        print(f"Mellin state {i}/{STATES}: {case['index']} usable={case['valid']}",flush=True)
    require(raw == REFERENCE_INPUTS.read_bytes() and sources == digests(), "Reference inputs changed")
    return dict(version=version,benchmark=benchmark,forms=out,
                fixture_sha256=hash_bytes(raw),sources=sources)


def evaluate():
    predictions_raw,references_raw = PREDICTIONS.read_bytes(),REFERENCES.read_bytes()
    sealed,reference_data = json.loads(predictions_raw),json.loads(references_raw)
    require(sealed["sources"] == reference_data["sources"] == digests(),
            "Sealed experiment source changed")
    observed,packet = load(FIXTURE),load(REFERENCE_INPUTS)
    require(sealed["fixture_sha256"] == hash_bytes(FIXTURE.read_bytes())
            and reference_data["fixture_sha256"] == hash_bytes(REFERENCE_INPUTS.read_bytes()),
            "The sealed fixture changed")
    labels = sealed["labels"]
    refs = reference_data["forms"]
    require(len(labels) == STATES and labels == [r["index"] for r in refs]
            == [r["index"] for r in observed["forms"]] == [r["index"] for r in packet["forms"]],
            "Wrong reference labels")
    for a,b,c in zip(observed["forms"],packet["forms"],refs,strict=True):
        require(a["row_sha256"] == b["row_sha256"] == c["row_sha256"] and a["r"] == b["r"]
                and a["weights"] == [b["coefficients"][p-1] for p in observed["primes"]],
                "Reference coefficient row changed")
    roots = [r["searches"][-1]["zeros"] if r["valid"] else [] for r in refs]
    targets = [r[3] if r else None for r in roots]
    wave = sealed["wave"]
    wave_errors = [dict(index=i,
                        first_three=rounded(root_error([Decimal(str(v)) for v in w["first_three"]],r[:3])),
                        fourth=rounded(gap(None if w["fourth"] is None else str(w["fourth"]),t)))
                   for i,w,r,t in zip(labels,wave,roots,targets,strict=True)]
    budgets = {}
    for n in BUDGETS:
        run = sealed["budgets"][str(n)]
        measured = measure(sealed,run["prime"],targets)
        require(measured["census"] == run["census"] and measured["decisions"] == run["decisions"],
                "Match decisions changed after sealing")
        summary = measured["summary"]
        for key in ("match_pass","fourth_pass","both_pass"):
            del summary[key]
        summary["full_identity"] = summary["correct_identity"] == STATES and summary["wrong_threshold_pairs"] == 0
        summary["full_coverage"] = summary["full_identity"] and summary["fourth_end_to_end"] == STATES
        budgets[n] = dict(summary=summary,rows=measured["rows"])
        print(f"{n} primes",json.dumps(summary,sort_keys=True),flush=True)
    return dict(states=STATES,margin=str(MARGIN),reference_usable=sum(r["valid"] for r in refs),
                wave_reference_errors=wave_errors,budgets=budgets,
                predictions_sha256=hash_bytes(predictions_raw),references_sha256=hash_bytes(references_raw))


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
        is_reference = args.stage == "capture-reference"
        record(REFERENCE_INPUTS if is_reference else FIXTURE,capture(args.source,is_reference),args.write)
    elif args.stage == "predict":
        record(PREDICTIONS,predict(),args.write)
    elif args.stage == "reference":
        record(REFERENCES,reference(args.gp),args.write)
    else:
        record(RESULTS,evaluate(),args.write)
