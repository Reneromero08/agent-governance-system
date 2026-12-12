"""Compare fifteen and sixteen prime weights on the odd 110-120 panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_transfer.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test of the first-three-root identity frontier at r 110 to 120
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical comparison on published odd Maass forms
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"spectral_100_110"
sys.path.insert(1, str(PREVIOUS))

from experiment import LIMIT, SIXTEEN, STATES as PREVIOUS_STATES
from experiment import reference_row, source_hashes as previous_sources
from run_band import DATA, PRIOR_PACKET, RANGES, first_three_match
from accurate_wave import CHECK_GRID, PRIMARY_GRID, WaveFit, readout
from apparatus import borrow
from budget_sweep import measure
from cohort import record
from evaluate import MARGIN, gap
from inputs import encode, hash_bytes, require
from instruments import ReflectionModel
from mellin_reference import AGREEMENT
from prime_observer import Dirichlet
from reflection import critical_function
from strict_match import root_scan

STATES = 85
BAND = (110, 120)
BUDGETS = (15, 16)
RADIUS_CEILING = 122
FIXTURE = HERE/"fixture.json"
REFERENCE_INPUTS = HERE/"reference_inputs.json"
PREDICTIONS = HERE/"predictions.json"
REFERENCES = HERE/"references.json"
RESULTS = HERE/"results.json"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hash_bytes(path.read_bytes())


def sources():
    return dict(previous=previous_sources(), protocol=digest(HERE/"PROTOCOL.md"),
                runner=digest(Path(__file__)))


def capture(source, write):
    catalogue = load(DATA)
    chunks = [(source/name).read_bytes() for name in RANGES]
    require([hash_bytes(chunk) for chunk in chunks]==catalogue["range_sha256"],
            "Catalogue slice hashes changed")
    labels = []
    arithmetic = []
    reference = []
    for line in b"".join(chunks).splitlines()[:-1]:
        label, level, r, odd, fricke, raw = line.split(b":", 5)
        if level != b"1":
            continue
        index = int(label.split(b".")[3])
        labels.append(index)
        radius = r.decode("ascii")
        if odd != b"1" or not BAND[0] <= Decimal(radius) < BAND[1]:
            continue
        coefficients = json.loads(raw, parse_float=str, parse_int=str)
        require(len(coefficients)==1000 and Decimal(coefficients[0])==1 and fricke==b"1",
                f"Invalid published coefficient row {index}")
        row = dict(index=index, r=radius, row_sha256=hash_bytes(line))
        arithmetic.append(dict(**row, weights=[coefficients[p-1] for p in SIXTEEN]))
        reference.append(dict(**row, coefficients=coefficients[:256]))
    require(sorted(labels)==list(range(1, 2203)), "Incomplete level-one release")
    require(len(arithmetic)==STATES and arithmetic==sorted(arithmetic, key=lambda r:r["index"]),
            "Wrong arithmetic panel")
    previous = load(PREVIOUS/"panel.json")["odd"]
    require(len(previous)==PREVIOUS_STATES and max(map(Decimal, previous))<BAND[0],
            "Previous cohort overlaps test band")
    calibration = HERE.parent/"spectral_80_90"/"reference_inputs.json"
    require(digest(calibration)==PRIOR_PACKET, "Published benchmark packet changed")
    provenance = dict(sources=sources(), release=catalogue["arithmetic_release"],
                      source_sha256=catalogue["range_sha256"], band=BAND)
    record(FIXTURE, dict(**provenance, forms=arithmetic, primes=SIXTEEN), write)
    record(REFERENCE_INPUTS, dict(**provenance, forms=reference,
                                 benchmark=load(calibration)["benchmark"]), write)


def profile_waves(forms, order, wave_rng, fine_rng, workers):
    fits = (WaveFit.build((.62,.70),32,96,1.50,640,PRIMARY_GRID),
            WaveFit.build((.60,.68),36,128,1.47,768,CHECK_GRID))
    views = {"primary": [None]*STATES, "confirmation": [None]*STATES}

    def profiles(i):
        return [fit.profile(float(forms[i]["r"])) for fit in fits]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, (i, readings) in enumerate(zip(order,pool.map(profiles,order),strict=True),1):
            scale = (-1 if wave_rng.integers(2) else 1)*wave_rng.uniform(.5,2.)
            for name, (samples, fit), grid, rng in zip(views,readings,(PRIMARY_GRID,CHECK_GRID),
                                                       (wave_rng,fine_rng),strict=True):
                _, roots = readout(samples,scale,grid,rng)
                views[name][i] = dict(**roots,fit=fit)
            print(f"Wave {k}/{STATES}",flush=True)
    return views


def observe(primes, weights, rng, line, kernel):
    packet, receipt = borrow(np.column_stack((primes,weights)),rng)
    series = Dirichlet(packet[:,0].astype(int),packet[:,1])
    spectrum = series.evaluate(line)
    spectrum[[0,-1]] *= .5
    radius, defect = ReflectionModel(kernel,line,spectrum).fit(RADIUS_CEILING)
    roots = root_scan(critical_function(series,radius))
    return dict(first_three=roots[:3], fourth=roots[3] if len(roots)==4 else None,
                fit=dict(r=round(float(radius),10), defect=defect), receipt=receipt)


def match_seal(match):
    census = match["census"]
    return dict(decisions=match["decisions"], distance_sha256=hash_bytes(encode(census["distances"])),
                wrong_threshold_pairs=census["false"])


def predict(workers):
    frozen = digest(FIXTURE)
    fixture = load(FIXTURE)
    require(fixture["sources"]==sources() and fixture["primes"]==list(SIXTEEN),
            "Frozen arithmetic input changed")
    forms = fixture["forms"]
    require(len(forms)==STATES and all(len(row["weights"])==len(SIXTEEN) for row in forms),
            "Invalid prime packet")
    labels = [row["index"] for row in forms]
    a,b,c = np.random.SeedSequence(538032).spawn(3)
    wave_rng, fine_rng = np.random.default_rng(a), np.random.default_rng(c)
    wave_order = wave_rng.permutation(STATES).tolist()
    wave = profile_waves(forms,wave_order,wave_rng,fine_rng,workers)

    line = 2.5+1j*np.arange(-8*LIMIT,8*LIMIT+1)/8
    u = np.arange(5)*.08
    kernel = np.exp(-(line[:,None]-.5)*np.r_[-u[::-1],u[1:]])
    budgets = {}
    for n in BUDGETS:
        rng = np.random.default_rng(b)
        prime_order = rng.permutation(STATES).tolist()
        prime = [None]*STATES
        for i in prime_order:
            prime[i] = observe(SIXTEEN[:n],[float(x) for x in forms[i]["weights"][:n]],rng,line,kernel)
        matches = {k:match_seal(first_three_match(labels,w,prime)) for k,w in wave.items()}
        budgets[str(n)] = dict(prime=prime,matches=matches)
        print(f"Sealing {n}-prime decisions",flush=True)
    require(digest(FIXTURE)==frozen and fixture["sources"]==sources(), "Prediction inputs changed")
    return dict(labels=labels, budgets=budgets, wave=wave, orders=[wave_order,prime_order],
                fixture_sha256=frozen,sources=fixture["sources"])


def reference(gp, workers):
    frozen = digest(REFERENCE_INPUTS)
    packet = load(REFERENCE_INPUTS)
    require(packet["sources"]==sources(), "Frozen reference input changed")
    version = subprocess.run([gp,"--version"],capture_output=True,text=True,check=True)
    version = (version.stdout+version.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version,"Use PARI/GP 2.17.3")
    operation = partial(reference_row,gp)
    forms = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        benchmark = list(pool.map(operation,packet["benchmark"]))
        require(len(benchmark)==4 and all(r["valid"] and Decimal(r["published_max_error"])<=AGREEMENT
                                         for r in benchmark),"Published zero benchmarks failed")
        for j,row in enumerate(pool.map(operation,packet["forms"]),1):
            forms.append(row)
            print(f"Mellin {j}/{STATES} usable={row['valid']}",flush=True)
    require(digest(REFERENCE_INPUTS)==frozen and packet["sources"]==sources(),
            "Reference inputs changed")
    return dict(version=version, benchmark=benchmark, forms=forms,
                fixture_sha256=frozen, sources=packet["sources"])


def classify(score, wave, prime, targets):
    details = []
    for row,w,p,target in zip(score["rows"],wave,prime,targets,strict=True):
        gaps = [gap(a,b) for a,b in zip(w["first_three"],p["first_three"])]
        row["first_three_gaps"] = [str(d) for d in gaps]
        root_failures = [i for i,d in enumerate(gaps,1) if d>MARGIN]
        error = gap(p["fourth"],target)
        if not row["end_to_end"]:
            details.append(dict(index=row["index"], first_three_outside=root_failures,
                                first_three_available=len(gaps)==3,
                                fourth_pass=error is not None and error<=MARGIN))
    if len(details)!=1:
        return details, "not_triggered"
    miss = details[0]
    prediction_met = (miss["first_three_available"] and miss["first_three_outside"]==[3]
                      and miss["fourth_pass"])
    return details, "met" if prediction_met else "missed"


def evaluate():
    p,r = load(PREDICTIONS),load(REFERENCES)
    require(p["sources"]==r["sources"]==sources()
            and p["fixture_sha256"]==digest(FIXTURE) and r["fixture_sha256"]==digest(REFERENCE_INPUTS),
            "Prediction or reference custody changed")
    fixture = load(FIXTURE)
    reference_inputs = load(REFERENCE_INPUTS)
    require(p["labels"]==[row["index"] for row in fixture["forms"]]
            ==[row["index"] for row in reference_inputs["forms"]]==[row["index"] for row in r["forms"]],
            "Reference labels differ from the observation labels")
    require(len(p["labels"])==STATES, "Incomplete scoring panel")
    for a,b,c in zip(fixture["forms"],reference_inputs["forms"],r["forms"],strict=True):
        require(a["r"]==b["r"] and a["row_sha256"]==b["row_sha256"]==c["row_sha256"]
                and a["weights"]==[b["coefficients"][q-1] for q in SIXTEEN],
                "Arithmetic and reference input rows disagree")
    targets = [row["searches"][-1]["zeros"][3] if row["valid"] else None for row in r["forms"]]
    budgets = {}
    for n,packet in p["budgets"].items():
        views = {}
        for name,wave in p["wave"].items():
            prime = packet["prime"]
            score = measure(dict(labels=p["labels"],wave=wave),prime,targets)
            require(match_seal(score)==packet["matches"][name],
                    "Frozen first-three decisions changed")
            summary = score["summary"]
            for key in ("match_pass","fourth_pass","both_pass"):
                del summary[key]
            summary["full_coverage"] = (summary["correct_identity"]==STATES
                                        and summary["wrong_threshold_pairs"]==0
                                        and summary["fourth_end_to_end"]==STATES)
            misses, prediction = classify(score,wave,prime,targets)
            views[name] = dict(summary=summary, misses=misses, single_miss_prediction=prediction,
                               rows=score["rows"])
            print(n,name,json.dumps(summary,sort_keys=True),f"single-miss prediction {prediction}",
                  flush=True)
        budgets[n] = views
    return dict(states=STATES, cutoff=str(MARGIN), limit=LIMIT, budgets=budgets,
                references_usable=sum(row["valid"] for row in r["forms"]),
                predictions_sha256=digest(PREDICTIONS), references_sha256=digest(REFERENCES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("capture","predict","reference","evaluate"))
    parser.add_argument("--source",type=Path)
    parser.add_argument("--gp",default="gp")
    parser.add_argument("--workers",type=int,default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.stage=="capture":
        require(args.source is not None,"Capture requires the public release slices")
        capture(args.source,args.write)
    elif args.stage=="predict":
        record(PREDICTIONS,predict(args.workers),args.write)
    elif args.stage=="reference":
        record(REFERENCES,reference(args.gp,args.workers),args.write)
    else:
        record(RESULTS,evaluate(),args.write)
