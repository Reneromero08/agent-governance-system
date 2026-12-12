"""Run the sixteen-prime transfer across the recovered odd spectrum at r=100-110.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 sixteen-prime transfer across the odd spectrum at r 100 to 110
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite panel with independently reconstructed inputs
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
PRIOR = HERE.parent/"spectral_90_100"
sys.path.insert(1, str(PRIOR))
from run_band import first_three_match, sources as prior_sources
from sixteen_prime import SIXTEEN
from accurate_wave import WaveFit, PRIMARY_GRID, CHECK_GRID, numeric_error, four, readout
from apparatus import borrow
from budget_sweep import measure
from cohort import record
from evaluate import MARGIN
from inputs import hash_bytes, require
from instruments import ReflectionModel
from mellin_reference import AGREEMENT, search
from prime_observer import Dirichlet
from reflection import critical_function
from strict_match import root_scan

from recover import HeckeRecovery, MellinRecovery

PANEL = HERE/"panel.json"
ARTIFACTS = {stage: HERE/f"{name}.json" for stage, name in (
    ("recover", "recovered_inputs"), ("predict", "predictions"),
    ("reference", "references"), ("evaluate", "results"))}
STATES = 81
LIMIT = 144
REFERENCE_RULES = ((112,48,24,192,24), (144,64,28,208,32))
CALIBRATION_ROWS = (0, 9, 19, 29, 39, 49, 59, 68)


def digest(path):
    return hash_bytes(path.read_bytes())


def load(path):
    return json.loads(path.read_bytes())


def source_hashes():
    return dict(prior=prior_sources(), local={p.name:digest(p) for p in
                (PANEL, Path(__file__), HERE/"recover.py")})


def panel():
    raw = load(PANEL)
    in_band = [r for r in raw["published_parameters"] if 100 <= Decimal(r) < 110]
    nearest = [[r for r in in_band if abs(Decimal(r)-Decimal(e["r"])) <= Decimal("0.0000005")]
               for e in raw["catalogued_even"]]
    require(len(in_band)==148 and len(nearest)==67 and all(len(e)==1 for e in nearest),
            "Wrong catalogue reconciliation")
    even = {e[0] for e in nearest}
    odd = [r for r in in_band if r not in even]
    require(len(even)==67 and len(odd)==STATES and sorted(set(odd))==raw["odd"],
            "Wrong odd-state panel")
    return [dict(index=i, r=r, row_sha256=hash_bytes(r.encode("ascii")))
            for i, r in enumerate(odd, 1)]


def recover(workers):
    hecke, mellin = HeckeRecovery(SIXTEEN), MellinRecovery()
    prior = load(PRIOR/"reference_inputs.json")
    calibration = []
    for i in CALIBRATION_ROWS:
        row = prior["forms"][i]
        radius = float(row["r"])
        expected = np.asarray(row["coefficients"], dtype=float)
        a, _ = hecke(radius)
        b, _ = mellin(radius)
        prime_error = float(np.max(abs(a-expected[np.asarray(SIXTEEN)-1])))
        mellin_error = float(np.max(abs(b[:24]-expected[:24])))
        require(prime_error < 2e-5 and mellin_error < 2e-5,
                f"Previous-band input calibration failed for {row['index']}")
        calibration.append(dict(index=row["index"], prime_error=prime_error,
                                mellin_error_1_to_24=mellin_error,
                                r=row["r"], mellin=[repr(float(v)) for v in b]))

    def calculate(row):
        radius = float(row["r"])
        a, prime_checks = hecke(radius)
        b, reference_holdout = mellin(radius)
        common = np.asarray([p for p in SIXTEEN if p<=23])
        overlap = float(np.max(abs(a[:len(common)]-b[common-1])))
        require(max(prime_checks["train"], prime_checks["hecke"], reference_holdout) < 2e-5
                and overlap < 2e-5, f"Recovery residual at r={row['r']}")
        return dict(**row, weights=a.tolist(), mellin=[repr(float(x)) for x in b],
                    checks=dict(**prime_checks, reference_holdout=reference_holdout,
                                max_prime_mellin_overlap=overlap))

    out = []
    with ThreadPoolExecutor(max_workers=min(workers,4)) as pool:
        for row in pool.map(calculate, panel()):
            out.append(row)
            print(f"Recovered {row['index']}/{STATES}", flush=True)
    return dict(forms=out, calibration=calibration, primes=list(SIXTEEN),
                calibration_sha256=digest(PRIOR/"reference_inputs.json"), sources=source_hashes())


def observe(weights, rng, line, kernel):
    packet, receipt = borrow(np.column_stack((SIXTEEN,weights)),rng)
    series = Dirichlet(packet[:,0].astype(int),packet[:,1])
    spectrum = series.evaluate(line)
    spectrum[[0,-1]] *= .5
    radius, defect = ReflectionModel(kernel,line,spectrum).fit(112)
    roots = root_scan(critical_function(series,radius))
    return dict(first_three=roots[:3], fourth=roots[3] if len(roots)==4 else None,
                fit=dict(r=round(float(radius),10), defect=defect), receipt=receipt)


def predict(workers):
    frozen = ARTIFACTS["recover"]
    recovered = load(frozen)
    require(recovered["sources"]==source_hashes() and recovered["primes"]==list(SIXTEEN),
            "Recovered inputs changed")
    forms = recovered["forms"]
    labels = [row["index"] for row in forms]
    wave_rng, prime_rng, fine_rng = [np.random.default_rng(s) for s in
                                    np.random.SeedSequence(538032).spawn(3)]
    wave_order, prime_order = [rng.permutation(STATES).tolist() for rng in (wave_rng, prime_rng)]
    fits = (WaveFit.build((.62,.70),32,96,1.50,640,PRIMARY_GRID),
            WaveFit.build((.60,.68),36,128,1.47,768,CHECK_GRID))
    views = {"primary": [None]*STATES, "confirmation": [None]*STATES}

    def profiles(i):
        radius = float(forms[i]["r"])
        return [fit.profile(radius) for fit in fits]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, (i, readings) in enumerate(zip(wave_order,pool.map(profiles,wave_order),strict=True),1):
            scale = (-1 if wave_rng.integers(2) else 1)*wave_rng.uniform(.5,2.)
            for name, (samples, fit), grid, rng in zip(views,readings,(PRIMARY_GRID,CHECK_GRID),
                                                       (wave_rng,fine_rng),strict=True):
                _, roots = readout(samples,scale,grid,rng)
                views[name][i] = dict(**roots,fit=fit)
            print(f"Wave {k}/{STATES}",flush=True)

    line = 2.5+1j*np.arange(-8*LIMIT,8*LIMIT+1)/8
    u = np.arange(5)*.08
    kernel = np.exp(-(line[:,None]-.5)*np.r_[-u[::-1],u[1:]])
    prime = [None]*STATES
    for i in prime_order:
        prime[i] = observe(forms[i]["weights"],prime_rng,line,kernel)
    return dict(labels=labels, prime=prime, orders=[wave_order,prime_order],
                views={k:dict(wave=w,**first_three_match(labels,w,prime)) for k,w in views.items()},
                inputs_sha256=digest(frozen), sources=source_hashes())


def reference_row(gp, row):
    estimates = [search(gp,row,rule) for rule in REFERENCE_RULES]
    a,b = (report["zeros"] for report in estimates)
    delta = (max(abs(Decimal(t)-Decimal(u)) for t,u in zip(a,b,strict=True))
             if len(a)==len(b)==4 else None)
    report = dict(index=row["index"], row_sha256=row["row_sha256"], searches=estimates,
                  max_mesh_shift=str(delta), valid=delta is not None and delta <= AGREEMENT)
    if "published" in row:
        report["published_max_error"] = str(max(abs(Decimal(t)-Decimal(u))
                             for t,u in zip(b,row["published"],strict=True)))
    return report


def reference(gp, workers):
    frozen = ARTIFACTS["recover"]
    recovered = load(frozen)
    require(recovered["sources"]==source_hashes(), "Recovered inputs changed")
    version = subprocess.run([gp,"--version"],capture_output=True,text=True,check=True)
    label = (version.stdout+version.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in label,"Use PARI/GP 2.17.3")
    benchmark_inputs = load(PRIOR/"reference_inputs.json")["benchmark"]
    operation = partial(reference_row,gp)
    # The larger argument cutoff still uses only coefficients n<=33 for y>=1.
    rows = [dict(index=row["index"], r=row["r"], row_sha256=row["row_sha256"],
                 coefficients=row["mellin"]+["0"]*(256-len(row["mellin"])))
            for row in recovered["forms"]]
    require(all(2*np.pi*(len(row["mellin"])+1) > max(rule[3] for rule in REFERENCE_RULES)
                for row in recovered["forms"]), "Reference term cutoff includes unavailable inputs")
    calibration_roots = {row["index"]:row["searches"][-1]["zeros"]
                         for row in load(PRIOR/"references.json")["forms"]}
    calibration_inputs = [dict(index=row["index"], r=row["r"],
                               coefficients=row["mellin"]+["0"]*(256-len(row["mellin"])))
                          for row in recovered["calibration"]]
    forms = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        benchmark = list(pool.map(operation,benchmark_inputs))
        require(len(benchmark)==4 and all(row["valid"] and
                Decimal(row["published_max_error"])<=AGREEMENT for row in benchmark),
                "Published zero benchmark failed")
        calibration = []
        for row in pool.map(partial(search,gp,rule=REFERENCE_RULES[-1]),calibration_inputs):
            calibration.append(row["zeros"])
        calibration = [dict(index=row["index"], max_error=str(max(abs(Decimal(a)-Decimal(b))
                            for a,b in zip(z,calibration_roots[row["index"]],strict=True))))
                       for row,z in zip(calibration_inputs,calibration,strict=True)]
        require(all(Decimal(row["max_error"]) < Decimal("0.00002") for row in calibration),
                "Previous-band reference reconstruction failed")
        for row in pool.map(operation,rows):
            forms.append(row)
            print(f"Mellin {row['index']}/{STATES} usable={row['valid']}",flush=True)
    return dict(version=label, benchmark=benchmark, calibration=calibration, forms=forms,
                calibration_sha256=digest(PRIOR/"references.json"), inputs_sha256=digest(frozen),
                sources=source_hashes())


def evaluate():
    predictions = load(ARTIFACTS["predict"])
    references = load(ARTIFACTS["reference"])
    frozen = ARTIFACTS["recover"]
    require(predictions["sources"]==references["sources"]==source_hashes()
            and predictions["inputs_sha256"]==references["inputs_sha256"]==digest(frozen),
            "Prediction or reference custody changed")
    labels = predictions["labels"]
    rows = references["forms"]
    seeds = panel()
    require(labels==[p["index"] for p in seeds]==[r["index"] for r in rows]
            and [r["row_sha256"] for r in rows]==[p["row_sha256"] for p in seeds],
            "Reference labels changed")
    roots = [row["searches"][-1]["zeros"] if row["valid"] else [] for row in rows]
    fourth = [z[3] if z else None for z in roots]
    prime = predictions["prime"]
    scores = {}
    for name, view in predictions["views"].items():
        score = measure(dict(labels=labels,wave=view["wave"]),prime,fourth)
        require(score["census"]==view["census"] and score["decisions"]==view["decisions"],
                "First-three decisions changed after the predictions were sealed")
        summary = score["summary"]
        for key in ("match_pass","fourth_pass","both_pass"):
            del summary[key]
        summary["full_coverage"] = (summary["correct_identity"]==STATES
                                    and summary["wrong_threshold_pairs"]==0
                                    and summary["fourth_end_to_end"]==STATES)
        for row, w, p, z, seed in zip(score["rows"],view["wave"],prime,roots,seeds,strict=True):
            row.update(r=seed["r"],
                       wave_first_three_error=numeric_error(w["first_three"],z[:3]),
                       wave_fourth_error=numeric_error(four(w)[3:],z[3:4]),
                       prime_first_three_error=numeric_error(p["first_three"],z[:3]))
        scores[name] = dict(summary=summary,rows=score["rows"])
        print(name,json.dumps(summary,sort_keys=True),flush=True)
    return dict(states=STATES, primes=SIXTEEN, cutoff=str(MARGIN), limit=LIMIT,
                references_usable=sum(row["valid"] for row in rows), scores=scores,
                prediction_sha256=digest(ARTIFACTS["predict"]),
                references_sha256=digest(ARTIFACTS["reference"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=ARTIFACTS)
    parser.add_argument("--gp",default="gp")
    parser.add_argument("--workers",type=int,default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    stages = dict(recover=partial(recover,args.workers),predict=partial(predict,args.workers),
                  reference=partial(reference,args.gp,args.workers),evaluate=evaluate)
    record(ARTIFACTS[args.stage],stages[args.stage](),args.write)
