"""Create deliberately label-free detector observations in the installed Stim environment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption
"""
from random import Random
from pathlib import Path
import json
import sys

import numpy as np
import stim

PREVIOUS = Path(__file__).resolve().parent.parent/"constructing_a_quotient"
sys.path.insert(0,str(PREVIOUS))
from families import encode,check


def settings():
    cases = []
    for kind,sizes in (("rotated",(4,6,8,12)),("unrotated",(4,6,8))):
        for d in sizes:
            for basis in ("x","z"):
                cases.append((f"surface_code:{kind}_memory_{basis}",d,d-1))
    cases += [("color_code:memory_xyz",d,d+1) for d in (5,7,9)]
    cases += [("repetition_code:memory",d,min(d+2,8)) for d in (5,15,33,65)]
    cases += [(task,3,5) for task in ("surface_code:rotated_memory_z",
              "surface_code:unrotated_memory_x","color_code:memory_xyz","repetition_code:memory")]
    Random(105682).shuffle(cases)
    return cases


def build(key,*,strip):
    check(stim.__version__=="1.16.0","Stim changed")
    task,d,rounds = key
    source = stim.Circuit.generated(task,distance=d,rounds=rounds,
                after_clifford_depolarization=.0021,after_reset_flip_probability=.0032,
                before_measure_flip_probability=.0027,before_round_data_depolarization=.0014)
    clean = stim.Circuit()
    for op in source.flattened():
        if strip and op.name=="OBSERVABLE_INCLUDE":
            continue
        clean.append(op)
    check(clean.num_observables==int(not strip),"Unexpected observable count")
    return clean.detector_error_model(decompose_errors=False,flatten_loops=True)


def shuffle(i,count,d):
    rng = Random(165707+i)
    a,b = list(range(count)),list(range(d))
    rng.shuffle(a)
    rng.shuffle(b)
    return a,b


def inject(i,model):
    n,d = model.num_errors,model.num_detectors
    ids,coords = shuffle(i,n,d)
    sampler = model.compile_sampler(seed=1603)
    cols = []
    for start in range(0,n,512):
        block = ids[start:start+512]
        records = np.zeros((len(block),(n+7)//8),dtype=np.uint8)
        for j,t in enumerate(block):
            records[j,t//8] = 1<<(t%8)
        outputs,nothing,_ = sampler.sample(len(block),bit_packed=True,recorded_errors_to_replay=records)
        check(nothing.size==0,"Logical output in public calibration")
        bits = np.unpackbits(outputs,axis=1,bitorder="little")[:,coords]
        cols.extend(np.flatnonzero(row).tolist() for row in bits)
    return [d,encode(cols)]


if __name__=="__main__":
    json.dump([inject(i,build(key,strip=True)) for i,key in enumerate(settings())],sys.stdout)
