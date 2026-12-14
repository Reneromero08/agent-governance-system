"""Calibrate anonymous measurement ports on repeated preparations with all logical declarations stripped.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
"""
from random import Random
import json
import sys

import numpy as np
import stim

from spaces import Span,check


def settings():
    cases = []
    for kind,ds,extra in (("rotated",(3,5,7,11,15),3),("unrotated",(3,5,9),2)):
        for d in ds:
            cases.extend([(f"surface_code:{kind}_memory_{b}",d,d+extra,1) for b in "xz"])
    cases += [("color_code:memory_xyz",d,d+4,1) for d in (3,5,7,11)]
    cases += [("repetition_code:memory",d,12,1) for d in (7,19,67)]
    cases.append(("surface_code:rotated_memory_x",5,8,2))
    Random(3804218).shuffle(cases)
    return cases


def source(setting,*,labels):
    check(stim.__version__=="1.16.0","New simulator")
    name,d,r,k = setting
    proto = stim.Circuit.generated(name,distance=d,rounds=r)
    model = stim.Circuit()
    for j in range(k):
        for op in proto.flattened():
            if op.name=="OBSERVABLE_INCLUDE":
                if labels:
                    model.append(op.name,op.targets_copy(),j)
            elif j:
                targets = [t.value+j*proto.num_qubits if t.is_qubit_target else t
                           for t in op.targets_copy()]
                model.append(op.name,targets,op.gate_args_copy())
            else:
                model.append(op)
    check(model.num_observables==k*int(labels),"Changed logical interface")
    return model


def order(index,n,d):
    rng = Random(4992451+index)
    a,b = list(range(n)),list(range(d))
    rng.shuffle(a)
    rng.shuffle(b)
    return a,b


def as_words(data):
    return [int.from_bytes(row.tobytes(),"little")
            for row in np.packbits(data,axis=1,bitorder="little")]


def sample(index,key):
    stripped = source(key,labels=False)
    n,d = stripped.num_measurements,stripped.num_detectors
    perm,det = order(index,n,d)
    cal = stripped.compile_sampler(seed=130485+index).sample(shots=n+65)
    span = Span()
    for row in as_words((cal[1:]^cal[0])[:,perm]):
        span.add(row)
    conv = stripped.compile_m2d_converter()
    probes = np.eye(n+1,n,dtype=np.bool_)
    sensors,empty = conv.convert(measurements=probes,separate_observables=True)
    check(empty.size==0,"Leaked observation")
    D = as_words((sensors[:-1]^sensors[-1])[perm][:,det].T)
    return [n,[hex(x) for x in D],[hex(x) for x in span.rows()]]


if __name__=="__main__":
    for index,key in enumerate(settings()):
        print(json.dumps(sample(index,key),separators=(",",":")),flush=True)
