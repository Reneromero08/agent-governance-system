"""Run the fourteen-prime transfer with two stabilized wave reconstructions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_band.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fourteen-prime transfer with stabilized waves and wider arithmetic integration at r 90 to 100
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
PRIOR = HERE.parent/"spectral_80_90"
WAVE_HOME = HERE.parent/"spectral_60_70"
sys.path.insert(1,str(WAVE_HOME))
from accurate_wave import CHECK_GRID, PRIMARY_GRID, WaveFit, four, numeric_error, readout
from transfer import SOURCE_FILES, load
from apparatus import borrow
from budget_sweep import measure
from cohort import record
from evaluate import MARGIN, SCALE
from inputs import DATA, PRIMES, RANGES, hash_bytes, require
from instruments import ReflectionModel
from prime_observer import Dirichlet
from reflection import critical_function
from mellin_reference import AGREEMENT, reference_row
from predict import unique_pairs
from strict_match import root_scan, score

STATES = 69
FOURTEEN = PRIMES[:14]
MELLIN_LIMIT = 144
FIXTURE = HERE/"fixture.json"
REFERENCE_INPUTS = HERE/"reference_inputs.json"
PREDICTIONS = HERE/"predictions.json"
REFERENCES = HERE/"references.json"
RESULTS = HERE/"results.json"
PRIOR_PACKET = "af46bc808849d399fb8c88bd51ffaf1bdc08bb1f9aedeb9ab67015a8ac7f7c97"


def sources():
    files = SOURCE_FILES + (WAVE_HOME/"WAVE_ACCURACY.md",WAVE_HOME/"accurate_wave.py",
                            WAVE_HOME/"resolution_check.py",HERE/"PROTOCOL.md",Path(__file__))
    return {os.path.relpath(p,HERE):hash_bytes(p.read_bytes()) for p in files}


def capture(source,independent):
    prior = load(DATA)
    chunks = [(source/f).read_bytes() for f in RANGES]
    require(list(map(hash_bytes,chunks)) == prior["range_sha256"],"Catalogue slice hashes drifted")
    indices,rows = [],[]
    for line in b"".join(chunks).splitlines()[:-1]:
        label,level,r,odd,fricke,values = line.split(b":",5)
        if level != b"1":
            continue
        index = int(label.split(b".")[3])
        indices.append(index)
        radius = r.decode("ascii")
        if odd != b"1" or not 90 <= Decimal(radius) < 100:
            continue
        coefficients = json.loads(values,parse_float=str,parse_int=str)
        require(len(coefficients)==1000 and Decimal(coefficients[0])==1 and fricke==b"1",
                f"Bad coefficient source row {index}")
        row = dict(index=index,r=radius,row_sha256=hash_bytes(line))
        if independent:
            row["coefficients"] = coefficients[:256]
        else:
            row["weights"] = [coefficients[p-1] for p in FOURTEEN]
        rows.append(row)
    require(sorted(indices)==list(range(1,2203)),"Incomplete level-one catalogue")
    earlier = (prior,load(HERE.parent/"hardening"/"panel.json"),
               *(load(HERE.parent/name/"fixture.json") for name in
                 ("five_prime_validation","spectral_40_50","spectral_50_60","spectral_60_70","spectral_70_80","spectral_80_90")))
    used = {row["index"] for report in earlier for row in report["forms"]}
    require(len(rows)==STATES and used.isdisjoint(row["index"] for row in rows),"Wrong holdout")
    result = dict(forms=sorted(rows,key=lambda r:r["index"]),source=prior["arithmetic_release"],
                  prefix_sha256=prior["range_sha256"])
    if independent:
        raw = (PRIOR/"reference_inputs.json").read_bytes()
        require(hash_bytes(raw)==PRIOR_PACKET,"Published benchmark packet changed")
        result["benchmark"] = json.loads(raw)["benchmark"]
    else:
        result["primes"] = FOURTEEN
    return result


def prime_readout(weights,rng,line,kernel):
    packet,receipt = borrow(np.column_stack((FOURTEEN,weights)),rng)
    series = Dirichlet(packet[:,0].astype(int),packet[:,1])
    spectrum = series.evaluate(line)
    spectrum[[0,-1]] *= .5
    model = ReflectionModel(kernel,line,spectrum)
    r,defect = model.fit(102)
    roots = root_scan(critical_function(series,r))
    return dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                fit=dict(r=round(float(r),10),defect=defect),receipt=receipt)


def waves(forms,order,rng,confirmation_rng):
    primary = WaveFit.build((.62,.70),32,96,1.50,640,PRIMARY_GRID)
    confirmation = WaveFit.build((.60,.68),36,128,1.47,768,CHECK_GRID)

    def profiles(seed):
        return primary.profile(seed),confirmation.profile(seed)

    readings = {}
    with ThreadPoolExecutor(max_workers=2) as workers:
        seeds = (float(forms[i]["r"]) for i in order)
        for j,(i,((a,afit),(b,bfit))) in enumerate(zip(order,workers.map(profiles,seeds),strict=True),1):
            scale = (-1 if rng.integers(2) else 1)*rng.uniform(.5,2.)
            _,a_roots = readout(a,scale,PRIMARY_GRID,rng)
            _,b_roots = readout(b,scale,CHECK_GRID,confirmation_rng)
            readings[i] = dict(primary=dict(**a_roots,fit=afit),confirmation=dict(**b_roots,fit=bfit))
            print(f"Wave {j}/{STATES}: state {forms[i]['index']}",flush=True)
    return [[readings[i][key] for i in range(STATES)] for key in ("primary","confirmation")]


def first_three_match(labels,wave,prime):
    census = score([r["first_three"] for r in wave],[r["first_three"] for r in prime],3)
    decisions = [[labels[i],labels[j]] for i,j in unique_pairs(census["distances"],int(MARGIN*SCALE))]
    return dict(census=census,decisions=decisions)


def predict():
    raw = FIXTURE.read_bytes()
    data = json.loads(raw)
    hashes = sources()
    forms = data["forms"]
    labels = [f["index"] for f in forms]
    require(len(forms)==STATES and data["primes"]==list(FOURTEEN)
            and all(len(f["weights"])==len(FOURTEEN) for f in forms),"Bad prediction fixture")
    a,b,c = [np.random.default_rng(s) for s in np.random.SeedSequence(538032).spawn(3)]
    order_a,order_b = [rng.permutation(STATES).tolist() for rng in (a,b)]
    primary,confirmation = waves(forms,order_a,a,c)
    line = 2.5+1j*np.arange(-8*MELLIN_LIMIT,8*MELLIN_LIMIT+1)/8
    u = np.arange(5)*.08
    kernel = np.exp(-(line[:,None]-.5)*np.r_[-u[::-1],u[1:]])
    local_prime = [prime_readout([float(x) for x in forms[i]["weights"]],b,line,kernel)
                   for i in order_b]
    prime = [local_prime[order_b.index(i)] for i in range(STATES)]
    views = {}
    for key,wave in (("primary",primary),("confirmation",confirmation)):
        match = first_three_match(labels,wave,prime)
        views[key] = dict(wave=wave,**match)
        print(key,f"{sum(i==j for i,j in match['decisions'])}/{STATES} correct identities,",
              f"{match['census']['false']} wrong threshold pairs",flush=True)
    require(raw==FIXTURE.read_bytes() and hashes==sources(),"Prediction sources changed")
    return dict(labels=labels,prime=prime,views=views,orders=[order_a,order_b],
                fixture_sha256=hash_bytes(raw),sources=hashes)


def reference(gp):
    raw = REFERENCE_INPUTS.read_bytes()
    inputs = json.loads(raw)
    hashes = sources()
    version = subprocess.run([gp,"--version"],capture_output=True,text=True,check=True)
    label = (version.stdout+version.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in label,"Use PARI/GP 2.17.3")
    worker = partial(reference_row,gp)
    benchmark = [worker(x) for x in inputs["benchmark"]]
    require(len(benchmark)==4 and all(row["valid"] and
            Decimal(row["published_max_error"])<=AGREEMENT for row in benchmark),
            f"Published benchmark failed: {benchmark}")
    rows = []
    with ThreadPoolExecutor(max_workers=2) as workers:
        for i,row in enumerate(workers.map(worker,inputs["forms"]),1):
            rows.append(row)
            print(f"Mellin state {i}/{STATES}: {row['index']} usable={row['valid']}",flush=True)
    require(raw==REFERENCE_INPUTS.read_bytes() and hashes==sources(),"Reference sources changed")
    return dict(version=label,benchmark=benchmark,forms=rows,
                fixture_sha256=hash_bytes(raw),sources=hashes)


def evaluate():
    raw_p,raw_r = PREDICTIONS.read_bytes(),REFERENCES.read_bytes()
    sealed,refs = json.loads(raw_p),json.loads(raw_r)
    require(sealed["sources"]==refs["sources"]==sources(),"Sealed source changed")
    require(sealed["fixture_sha256"]==hash_bytes(FIXTURE.read_bytes()) and
            refs["fixture_sha256"]==hash_bytes(REFERENCE_INPUTS.read_bytes()),"Frozen inputs changed")
    obs,packet = load(FIXTURE),load(REFERENCE_INPUTS)
    labels = sealed["labels"]
    require(len(labels)==STATES and labels==[r["index"] for r in obs["forms"]]
            ==[r["index"] for r in packet["forms"]]==[r["index"] for r in refs["forms"]],
            "Wrong reference labels")
    for a,b,c in zip(obs["forms"],packet["forms"],refs["forms"],strict=True):
        require(a["row_sha256"]==b["row_sha256"]==c["row_sha256"] and a["r"]==b["r"]
                and a["weights"]==[b["coefficients"][p-1] for p in FOURTEEN],"Wrong reference input row")
    roots = [r["searches"][-1]["zeros"] if r["valid"] else [] for r in refs["forms"]]
    targets = [r[3] if r else None for r in roots]
    reports = {}
    for name,view in sealed["views"].items():
        result = measure(dict(labels=labels,wave=view["wave"]),sealed["prime"],targets)
        require(result["census"]==view["census"] and result["decisions"]==view["decisions"],
                "Identity decisions changed after sealing")
        summary = result["summary"]
        for key in ("match_pass","fourth_pass","both_pass"):
            del summary[key]
        summary["full_coverage"] = (summary["correct_identity"]==STATES and
                                    summary["wrong_threshold_pairs"]==0 and summary["fourth_end_to_end"]==STATES)
        for row,w,p,z in zip(result["rows"],view["wave"],sealed["prime"],roots,strict=True):
            row["wave_first_three_error"] = numeric_error(w["first_three"],z[:3])
            row["wave_fourth_error"] = numeric_error(four(w)[3:],z[3:4])
            row["prime_first_three_error"] = numeric_error(p["first_three"],z[:3])
        reports[name] = dict(summary=summary,rows=result["rows"])
        print(name,json.dumps(summary,sort_keys=True),flush=True)
    shifts = [dict(index=label,max_first_four_shift=numeric_error(four(a),four(b)))
              for label,a,b in zip(labels,sealed["views"]["primary"]["wave"],
                                   sealed["views"]["confirmation"]["wave"],strict=True)]
    return dict(states=STATES,primes=FOURTEEN,margin=str(MARGIN),mellin_limit=MELLIN_LIMIT,
                reference_usable=sum(bool(z) for z in roots),
                views=reports,root_convergence=shifts,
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
        require(args.source is not None,"Capture requires --source with catalogue slices")
        independent = args.stage=="capture-reference"
        record(REFERENCE_INPUTS if independent else FIXTURE,capture(args.source,independent),args.write)
    elif args.stage=="predict":
        record(PREDICTIONS,predict(),args.write)
    elif args.stage=="reference":
        record(REFERENCES,reference(args.gp),args.write)
    else:
        record(RESULTS,evaluate(),args.write)
