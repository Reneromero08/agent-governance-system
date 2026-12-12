"""Hold the sixteen-prime budget on the odd 120-130 Maass panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B continue_band.py evaluate --budget 16 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fixed-budget transfer with independent wave and zero checks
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
PREVIOUS = HERE.parent/"spectral_110_120"
sys.path.insert(1,str(PREVIOUS))
from run_transfer import (AGREEMENT, CHECK_GRID, DATA, LIMIT, MARGIN, PRIOR_PACKET, RANGES,
                          SIXTEEN, WaveFit, borrow, classify, digest, first_three_match,
                          gap, hash_bytes, load, match_seal, measure, readout, record, require)
from run_transfer import sources as previous_sources
from instruments import ReflectionModel
from mellin_reference import search
from prime_observer import Dirichlet
from reflection import critical_function
from strict_match import root_scan

BAND = (120,130)
STATES = 96
PRIMES = SIXTEEN+(59,61,67,71)
CEILING = 132
WAVES = HERE/"waves.json"
FIXTURE = HERE/"fixture.json"
REFERENCE_INPUTS = HERE/"reference_inputs.json"
REFERENCES = HERE/"references.json"
REFERENCE_RULES = ((144,64,28,208,32),(160,80,32,224,40))
FINE_GRID = np.linspace(0.,CHECK_GRID[-1],1537)


def sources():
    return dict(previous=previous_sources(), protocol=digest(HERE/"PROTOCOL.md"),
                runner=digest(Path(__file__)))


def capture(source, write):
    catalogue = load(DATA)
    chunks = [(source/name).read_bytes() for name in RANGES]
    require([hash_bytes(chunk) for chunk in chunks]==catalogue["range_sha256"],
            "Catalogue slice hashes changed")
    labels, arithmetic, reference = [], [], []
    for line in b"".join(chunks).splitlines()[:-1]:
        label, level, r, odd, fricke, raw = line.split(b":",5)
        if level!=b"1":
            continue
        index = int(label.split(b".")[3])
        labels.append(index)
        radius = r.decode("ascii")
        if odd!=b"1" or not BAND[0]<=Decimal(radius)<BAND[1]:
            continue
        co = json.loads(raw,parse_float=str,parse_int=str)
        require(len(co)==1000 and Decimal(co[0])==1 and fricke==b"1",
                f"Invalid published row {index}")
        row = dict(index=index,r=radius,row_sha256=hash_bytes(line))
        arithmetic.append(dict(**row,weights=[co[p-1] for p in PRIMES]))
        reference.append(dict(**row,coefficients=co[:256]))
    require(sorted(labels)==list(range(1,2203)),"Incomplete level-one release")
    arithmetic.sort(key=lambda r:r["index"])
    reference.sort(key=lambda r:r["index"])
    ids = [r["index"] for r in arithmetic]
    previous = load(PREVIOUS/"fixture.json")["forms"]
    require(len(ids)==STATES and ids==sorted(set(ids)) and max(r["index"] for r in previous)<ids[0],
            "Wrong new-band panel")
    calibration = HERE.parent/"spectral_80_90"/"reference_inputs.json"
    require(digest(calibration)==PRIOR_PACKET,"Published benchmark packet changed")
    provenance = dict(sources=sources(),release=catalogue["arithmetic_release"],
                      source_sha256=catalogue["range_sha256"],band=BAND)
    record(FIXTURE,dict(**provenance,forms=arithmetic,primes=PRIMES),write)
    record(REFERENCE_INPUTS,dict(**provenance,forms=reference,
                                 benchmark=load(calibration)["benchmark"]),write)


def waves(workers):
    frozen = digest(FIXTURE)
    fixture = load(FIXTURE)
    require(fixture["sources"]==sources(),"Wave sources changed")
    a,_,c = np.random.SeedSequence(538032).spawn(3)
    rng, fine_rng = np.random.default_rng(a), np.random.default_rng(c)
    order = rng.permutation(STATES).tolist()
    fits = (WaveFit.build((.60,.68),36,128,1.47,768,CHECK_GRID),
            WaveFit.build((.58,.66),48,160,1.50,896,FINE_GRID))
    views = {"769": [None]*STATES, "1537": [None]*STATES}

    def profiles(i):
        return [fit.profile(float(fixture["forms"][i]["r"])) for fit in fits]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k,(i,readings) in enumerate(zip(order,pool.map(profiles,order),strict=True),1):
            scale = (-1 if rng.integers(2) else 1)*rng.uniform(.5,2.)
            for name,(samples,fit),grid,ur in zip(views,readings,(CHECK_GRID,FINE_GRID),
                                                 (rng,fine_rng),strict=True):
                _,roots = readout(samples,scale,grid,ur)
                views[name][i] = dict(**roots,fit=fit)
            print(f"Wave {k}/{STATES}",flush=True)
    require(digest(FIXTURE)==frozen and fixture["sources"]==sources(),"Wave inputs changed")
    return dict(labels=[r["index"] for r in fixture["forms"]], order=order, views=views,
                fixture_sha256=frozen,sources=fixture["sources"])


def predict(budget):
    wave,fixture = load(WAVES),load(FIXTURE)
    frozen = digest(FIXTURE)
    require(wave["fixture_sha256"]==frozen and wave["sources"]==fixture["sources"]==sources()
            and fixture["primes"]==list(PRIMES),"Prediction sources changed")
    primes = PRIMES[:budget]
    seed = np.random.SeedSequence(538032).spawn(3)[1]
    rng = np.random.default_rng(seed)
    order = rng.permutation(STATES).tolist()
    line = 2.5+1j*np.arange(-8*LIMIT,8*LIMIT+1)/8
    u = np.arange(5)*.08
    kernel = np.exp(-(line[:,None]-.5)*np.r_[-u[::-1],u[1:]])
    prime = [None]*STATES
    for i in order:
        weights = [float(x) for x in fixture["forms"][i]["weights"][:budget]]
        packet,receipt = borrow(np.column_stack((primes,weights)),rng)
        series = Dirichlet(packet[:,0].astype(int),packet[:,1])
        spectrum = series.evaluate(line)
        spectrum[[0,-1]] *= .5
        radius,defect = ReflectionModel(kernel,line,spectrum).fit(CEILING)
        roots = root_scan(critical_function(series,radius))
        prime[i] = dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                        fit=dict(r=round(float(radius),10),defect=defect),receipt=receipt)
    matches = {name:match_seal(first_three_match(wave["labels"],w,prime))
               for name,w in wave["views"].items()}
    require(digest(FIXTURE)==frozen and fixture["sources"]==sources(),"Prediction inputs changed")
    return dict(primes=primes,labels=wave["labels"],order=order,prime=prime,matches=matches,
                wave_sha256=digest(WAVES),fixture_sha256=frozen,sources=fixture["sources"])


def reference_row(gp, row):
    estimates = [search(gp,row,rule) for rule in REFERENCE_RULES]
    a,b = (x["zeros"] for x in estimates)
    shift = (max(abs(Decimal(t)-Decimal(u)) for t,u in zip(a,b,strict=True))
             if len(a)==len(b)==4 else None)
    result = dict(index=row["index"],row_sha256=row["row_sha256"],searches=estimates,
                  max_mesh_shift=str(shift),valid=shift is not None and shift<=AGREEMENT)
    if "published" in row:
        result["published_max_error"] = str(max(abs(Decimal(t)-Decimal(u))
                         for t,u in zip(b,row["published"],strict=True)))
    return result


def reference(gp, workers):
    frozen = digest(REFERENCE_INPUTS)
    packet = load(REFERENCE_INPUTS)
    require(packet["sources"]==sources(),"Reference inputs changed")
    proc = subprocess.run([gp,"--version"],capture_output=True,text=True,check=True)
    version = (proc.stdout+proc.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version,"Use PARI/GP 2.17.3")
    operation = partial(reference_row,gp)
    forms = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        benchmark = list(pool.map(operation,packet["benchmark"]))
        require(len(benchmark)==4 and all(r["valid"] and Decimal(r["published_max_error"])<=AGREEMENT
                                         for r in benchmark),"Published zero benchmarks failed")
        for j,row in enumerate(pool.map(operation,packet["forms"]),1):
            print(f"Mellin {j}/{STATES} usable={row['valid']}",flush=True)
            forms.append(row)
    require(digest(REFERENCE_INPUTS)==frozen and packet["sources"]==sources(),
            "Reference inputs changed")
    return dict(version=version,benchmark=benchmark,forms=forms,fixture_sha256=frozen,
                sources=packet["sources"])


def errors(records, roots):
    return [max(gap(x,y) for x,y in zip(row["first_three"],z[:3],strict=True))
            if len(row["first_three"])==3 and len(z)>=3 else None
            for row,z in zip(records,roots,strict=True)]


def evaluate(budget):
    prediction = HERE/f"predictions_{budget}.json"
    p,w,r = (load(path) for path in (prediction,WAVES,REFERENCES))
    require(p["sources"]==w["sources"]==r["sources"]==sources()
            and p["wave_sha256"]==digest(WAVES)
            and p["fixture_sha256"]==w["fixture_sha256"]==digest(FIXTURE)
            and r["fixture_sha256"]==digest(REFERENCE_INPUTS),"Scoring custody changed")
    form_rows = load(FIXTURE)["forms"]
    ref_rows = load(REFERENCE_INPUTS)["forms"]
    labels = p["labels"]
    require(labels==[f["index"] for f in form_rows]==[f["index"] for f in ref_rows]
            ==[f["index"] for f in r["forms"]] and len(labels)==STATES,"Scoring labels changed")
    for a,b,c in zip(form_rows,ref_rows,r["forms"],strict=True):
        require(a["r"]==b["r"] and a["row_sha256"]==b["row_sha256"]==c["row_sha256"]
                and a["weights"]==[b["coefficients"][q-1] for q in PRIMES],"Source rows disagree")
    roots = [row["searches"][-1]["zeros"] if row["valid"] else [] for row in r["forms"]]
    targets = [z[3] if z else None for z in roots]
    arithmetic = errors(p["prime"],roots)
    views = {}
    for name,wave in w["views"].items():
        scored = measure(dict(labels=labels,wave=wave),p["prime"],targets)
        require(match_seal(scored)==p["matches"][name],"First-three decisions changed after sealing")
        summary = scored["summary"]
        for key in ("match_pass","fourth_pass","both_pass"):
            del summary[key]
        summary["full_coverage"] = (summary["correct_identity"]==STATES
                                    and summary["wrong_threshold_pairs"]==0
                                    and summary["fourth_end_to_end"]==STATES)
        wave_errors = errors(wave,roots)
        misses,_ = classify(scored,wave,p["prime"],targets)
        for row,a,b,f in zip(scored["rows"],arithmetic,wave_errors,form_rows,strict=True):
            row.update(r=f["r"],prime_reference_gap=str(a),wave_reference_gap=str(b))
        summary["wave_reference_max"] = str(max(x for x in wave_errors if x is not None))
        summary["wave_reference_within_001"] = sum(x is not None and x<=Decimal(".001")
                                                    for x in wave_errors)
        views[name] = dict(summary=summary,misses=misses,rows=scored["rows"])
        print(budget,name,json.dumps(summary,sort_keys=True),flush=True)
    return dict(states=STATES,primes=p["primes"],cutoff=str(MARGIN),limit=LIMIT,views=views,
                references_usable=sum(bool(x) for x in roots),
                prime_reference_within_margin=sum(x is not None and x<=MARGIN for x in arithmetic),
                predictions_sha256=digest(prediction),references_sha256=digest(REFERENCES))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("capture","wave","predict","reference","evaluate"))
    parser.add_argument("--source",type=Path)
    parser.add_argument("--gp",default="gp")
    parser.add_argument("--budget",type=int,choices=range(16,len(PRIMES)+1),default=16)
    parser.add_argument("--workers",type=int,default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.stage=="capture":
        require(args.source is not None,"Capture requires the release slices")
        capture(args.source,args.write)
    elif args.stage=="wave":
        record(WAVES,waves(args.workers),args.write)
    elif args.stage=="predict":
        record(HERE/f"predictions_{args.budget}.json",predict(args.budget),args.write)
    elif args.stage=="reference":
        record(REFERENCES,reference(args.gp,args.workers),args.write)
    else:
        record(HERE/f"results_{args.budget}.json",evaluate(args.budget),args.write)
