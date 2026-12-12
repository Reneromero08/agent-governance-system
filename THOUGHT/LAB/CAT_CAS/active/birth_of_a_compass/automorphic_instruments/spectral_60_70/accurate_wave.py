"""Stabilize the wave calculation and extend its sampling domain at fixed prime budget.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B accurate_wave.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 end-to-end accuracy with a stabilized ten-prime wave comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical reconstruction on a finite set of published odd Maass forms
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre

from resolution_check import PREDICTION_SHA, frozen
from transfer import FIXTURE, HERE, REFERENCES, STATES
from apparatus import U, borrow
from budget_sweep import measure
from cohort import record
from collocation import Geometry
from evaluate import MARGIN, rounded, root_error
from inputs import hash_bytes, require
from strict_match import root_scan, series_task

WAVES = HERE/"accurate_wave_observations.json"
RESULT = HERE/"accurate_wave_results.json"
REFERENCE_SHA = "dfff84197204cb157389e6f8898b4759253237c61748a447637a9b1fb4ac43f1"
ENDPOINT = 3.75
PRIMARY_GRID = np.linspace(0.,ENDPOINT,385)
CHECK_GRID = np.linspace(0.,ENDPOINT,769)


@dataclass(frozen=True)
class Contour:
    angle: float
    t: np.ndarray
    cosh: np.ndarray
    sinh: np.ndarray
    weights: np.ndarray

    @classmethod
    def build(cls,angle,nodes):
        x,w = roots_legendre(nodes)
        t = (x+1)*3.5
        return cls(angle,t,np.cosh(t),np.sinh(t),3.5*w)

    def scaled_k(self,args,r):
        """Return exp(angle*r) K_(ir)(x)."""
        x,gather = np.unique(args.ravel(),return_inverse=True)
        theta = np.arcsin(np.minimum(np.sin(self.angle),r/x))
        decay = (x*np.cos(theta))[:,None]*self.cosh
        phase = r*self.t-(x*np.sin(theta))[:,None]*self.sinh
        result = np.exp((self.angle-theta)*r)*((np.exp(-decay)*np.cos(phase))@self.weights)
        return result[gather].reshape(args.shape)


@dataclass(frozen=True)
class WaveFit:
    contour: Contour
    train: Geometry
    heldout: Geometry
    grid: np.ndarray
    n: np.ndarray

    @classmethod
    def build(cls,heights,terms,positions,angle,nodes,grid):
        return cls(Contour.build(angle,nodes),Geometry.sample(heights,terms,positions),
                   Geometry.sample((.64,.73),terms,101,shift=.25),grid,np.arange(1,terms+1))

    def constraints(self,geometry,r):
        return (geometry.raw_sine*self.contour.scaled_k(geometry.raw_y,r)
                - geometry.reduced_sine*self.contour.scaled_k(geometry.reduced_y,r))

    def fit(self,r):
        design = self.constraints(self.train,r)
        scale = np.linalg.norm(design[:,1:],axis=0)
        solution,_,rank,singular = np.linalg.lstsq(design[:,1:]/scale,-design[:,0],rcond=1e-13)
        weights = np.r_[1.,solution/scale]
        error = float(np.linalg.norm(design@weights)/np.linalg.norm(design[:,0]))
        return weights,error,int(rank),float(singular[0]/singular[-1])

    def profile(self,seed):
        refine = minimize_scalar(lambda u:self.fit(seed+u*1e-6)[1],
                                 bounds=(-.75,.75),method="bounded",options={"xatol":1e-5})
        require(refine.success,"Wave parameter refinement failed")
        r = seed+refine.x*1e-6
        coefficients,train,rank,condition = self.fit(r)
        require(rank == len(self.n)-1,"Wave collocation matrix is rank deficient")
        heldout = self.constraints(self.heldout,r)
        heldout_error = float(np.linalg.norm(heldout@coefficients)/np.linalg.norm(heldout[:,0]))
        y = np.exp(self.grid)
        radial = self.contour.scaled_k(2*np.pi*np.outer(y,self.n),r)
        samples = y**1.5*(radial@(self.n*coefficients))
        parity = float(abs(samples[0])/max(abs(samples)))
        samples[0] = 0.
        normalized = samples/max(abs(samples))
        return normalized,dict(refined_r=float(r),train=train,heldout=heldout_error,
                               rank=rank,condition=condition,parity=parity,
                               endpoint=abs(float(normalized[-1])))


def reconstruction_hashes():
    return {name:hash_bytes((HERE/name).read_bytes())
            for name in ("WAVE_ACCURACY.md","accurate_wave.py","resolution_check.py")}


def readout(samples,scale,grid,rng):
    restored,receipt = borrow(samples*scale,rng)
    roots = root_scan(series_task(grid,restored))
    return restored,dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                         receipt=receipt)


def wave():
    baseline = frozen()
    hashes = reconstruction_hashes()
    forms = json.loads(FIXTURE.read_bytes())["forms"]
    require(np.array_equal(PRIMARY_GRID[:len(U)],U),"Original sampling interval changed")
    ordering_seed,_,confirmation_seed = np.random.SeedSequence(538032).spawn(3)
    rng = np.random.default_rng(ordering_seed)
    rng_confirm = np.random.default_rng(confirmation_seed)
    order = rng.permutation(STATES).tolist()
    require(order == baseline["orders"][0],"Wave acquisition order changed")
    primary = WaveFit.build((.62,.70),32,96,1.50,640,PRIMARY_GRID)
    confirm = WaveFit.build((.60,.68),36,128,1.47,768,CHECK_GRID)

    def profiles(seed):
        return primary.profile(seed),confirm.profile(seed)

    observed = {}
    with ThreadPoolExecutor(max_workers=2) as workers:
        seeds = (float(forms[i]["r"]) for i in order)
        for j,(i,((main,main_fit),(fine,fine_fit))) in enumerate(
                zip(order,workers.map(profiles,seeds),strict=True),start=1):
            scale = (-1 if rng.integers(2) else 1)*rng.uniform(.5,2.)
            sample,main_roots = readout(main,scale,PRIMARY_GRID,rng)
            _,fine_roots = readout(fine,scale,CHECK_GRID,rng_confirm)
            short = root_scan(series_task(U,sample[:len(U)]))
            observed[i] = dict(primary=main_roots,confirmation=fine_roots,primary_fit=main_fit,
                               confirmation_fit=fine_fit,short_first_three=short[:3],
                               short_fourth=short[3] if len(short)==4 else None,
                               old_endpoint=abs(float(main[len(U)-1])))
            print(f"Wave {j}/{STATES}: state {forms[i]['index']}",flush=True)
    require(reconstruction_hashes() == hashes,"Reconstruction source changed")
    return dict(labels=baseline["labels"],observations=[observed[i] for i in range(STATES)],
                prediction_sha256=PREDICTION_SHA,sources=hashes)


def numeric_error(a,b):
    return rounded(root_error([Decimal(str(x)) for x in a],[str(x) for x in b]))


def four(readout):
    return (readout["first_three"]+[readout["fourth"]]
            if len(readout["first_three"])==3 and readout["fourth"] is not None else [])


def scored_view(labels,view,prime,targets):
    result = measure(dict(labels=labels,wave=view),prime,targets)
    summary = result["summary"]
    for key in ("match_pass","fourth_pass","both_pass","tape_bytes","tape_restored"):
        del summary[key]
    summary["full_coverage"] = (summary["correct_identity"] == STATES and
                                summary["wrong_threshold_pairs"] == 0 and
                                summary["fourth_end_to_end"] == STATES)
    del result["prime"]
    return result


def evaluate():
    baseline = frozen()
    wave_raw,ref_raw = WAVES.read_bytes(),REFERENCES.read_bytes()
    observed,refs = json.loads(wave_raw),json.loads(ref_raw)
    require(hash_bytes(ref_raw) == REFERENCE_SHA,"Frozen independent references changed")
    require(observed["sources"] == reconstruction_hashes() and
            observed["prediction_sha256"] == PREDICTION_SHA,"Wave acquisition seal changed")
    ids = observed["labels"]
    require(ids == baseline["labels"] == [r["index"] for r in refs["forms"]],"Wrong reference labels")
    targets = [r["searches"][-1]["zeros"][:4] if r["valid"] else [] for r in refs["forms"]]
    fourth = [z[3] if z else None for z in targets]
    rows = observed["observations"]
    primary,confirm = ([r[k] for r in rows] for k in ("primary","confirmation"))
    short = [dict(first_three=r["short_first_three"],fourth=r["short_fourth"]) for r in rows]
    results = scored_view(ids,primary,baseline["prime"],fourth)
    confirmation = scored_view(ids,confirm,baseline["prime"],fourth)
    short_check = scored_view(ids,short,baseline["prime"],fourth)
    for row,a,b,s,z in zip(results["rows"],primary,confirm,short,targets,strict=True):
        row.update(wave_reference_gap=numeric_error(a["first_three"],z[:3]),
                   wave_fourth_reference_gap=numeric_error(four(a)[3:],z[3:]),
                   mesh_root_difference=numeric_error(four(a),four(b)),
                   short_wave_reference_gap=numeric_error(s["first_three"],z[:3]))
    final = dict(states=STATES,margin=str(MARGIN),reference_usable=sum(bool(z) for z in targets),
                 prediction_sha256=PREDICTION_SHA,references_sha256=REFERENCE_SHA,
                 observations_sha256=hash_bytes(wave_raw),
                 confirmation=confirmation["summary"],short_window=short_check["summary"],**results)
    for k in ("summary","confirmation","short_window"):
        print(k,json.dumps(final[k],sort_keys=True),flush=True)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("wave","evaluate"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.stage == "wave":
        record(WAVES,wave(),args.write)
    else:
        record(RESULT,evaluate(),args.write)
