"""Anonymous detector-only port to the pinned FORMULA circuit builder. Run under the existing Stim installation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
import ast
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

import numpy as np
import stim

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[4]/"FORMULA/baselines/v4/qec_precision_sweep/v8/code/sweep.py"
PIN = "76dedc1163ca9e3264a9c366dd654382353175317e53b3fce9ecf5d6b091f1ec"


def build(key):
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest()!=PIN or stim.__version__!="1.16.0":
        raise ValueError("Changed instrument")
    code = ast.parse(raw)
    fn, = [x for x in code.body if isinstance(x,ast.FunctionDef) and x.name=="make_circuit"]
    scope = {"stim":stim}
    exec("from __future__ import annotations\n"+ast.unparse(fn),scope)
    from types import SimpleNamespace
    distance,basis,noise = key
    circuit = scope["make_circuit"](SimpleNamespace(distance=distance,basis=basis,rounds=distance,
                                      noise_model=noise,physical_error_rate=0.004))
    return circuit.detector_error_model(decompose_errors=True)


def permutation(key,count,width):
    rng = Random("observations-01-"+str(tuple(key)))
    ids = list(range(count))
    coords = list(range(width))
    rng.shuffle(ids)
    rng.shuffle(coords)
    return ids,coords


def read(model,ids,coords,patterns):
    # Batches determine memory usage only. Each row is a distinct intervention.
    sampler = model.compile_sampler(seed=717)
    for offset in range(0,len(patterns),512):
        chunk = patterns[offset:offset+512]
        inputs = np.zeros((len(chunk),(len(ids)+7)//8),dtype=np.uint8)
        for i,trial in enumerate(chunk):
            for token in trial:
                t = ids[token]
                inputs[i,t//8] ^= 1<<(t%8)
        detectors,_,_ = sampler.sample(len(chunk),bit_packed=True,recorded_errors_to_replay=inputs)
        bits = np.unpackbits(detectors,axis=1,bitorder="little")[:,coords]
        for row in bits:
            yield np.flatnonzero(row).tolist()


def main():
    msg = json.load(sys.stdin)
    key = msg["key"]
    model = build(key)
    n = model.num_errors
    d = model.num_detectors
    ids,coords = permutation(key,n,d)
    if msg["request"]=="bank":
        answer = [d,list(read(model,ids,coords,[(i,) for i in range(n)]))]
    elif msg["request"]=="equivalent" and key==[3,"x","depol"]:
        left,right = read(model,ids,coords,msg["patterns"])
        answer = left==right
    else:
        raise ValueError("Invalid calibration port")
    json.dump(answer,sys.stdout,separators=(",",":"))


if __name__=="__main__":
    main()
