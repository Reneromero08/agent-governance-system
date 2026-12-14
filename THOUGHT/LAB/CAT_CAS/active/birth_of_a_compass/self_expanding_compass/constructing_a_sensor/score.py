"""Audit hidden logical outcomes after committing all selections, costs and refusals.

FRAME: readout
OFF-FRAME: verification of frozen sensors on reserved observations
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import sys

import numpy as np

from audit import Eliminate,panel
from meter import settings,source,order,as_words
from ports import banks,unpack
from spaces import check

ROOT = Path(__file__).resolve().parent
PIN = "3d05027934d5de80b7020fc900cf5e6b6c775d3956560d729778ac1f7c68b558"


def records(i,key,n,D,perm):
    # Generate the challenge entirely without reference to the logical output.
    sampler = source(key,labels=False).compile_sampler(seed=70496+i)
    data = sampler.sample(shots=256)[:,perm]
    rng = Random(580659+i)
    solver = Eliminate(D)
    masks = []
    for j in range(128):
        x = 0 if j<64 else rng.getrandbits(n)
        y = solver.silent(rng.getrandbits(n))
        masks.extend([x,x^y])
    noise = np.asarray([np.frombuffer(x.to_bytes((n+7)//8,"little"),dtype=np.uint8) for x in masks])
    return data^np.unpackbits(noise,axis=1,bitorder="little")[:,:n].astype(np.bool_)


def one(i,key,item):
    n = item["n"]
    D,N = unpack(item["detectors"],n),unpack(item["changes"],n)
    perm,det = order(i,n,len(D))
    raw = records(i,key,n,D,perm)
    full = source(key,labels=True)
    check(full.num_measurements==n and full.num_detectors==len(D),"Circuit shape changed")
    convert = full.compile_m2d_converter()
    reverse = np.argsort(perm)
    observations,logical = convert.convert(measurements=raw[:,reverse],separate_observables=True)
    check(np.array_equal(observations[0::2],observations[1::2]),"Detector difference")
    check(not observations[:128].any(),"Expected zero detector class")
    # Use the full calibrated circuit in a different column order.
    identity = np.eye(n,dtype=np.bool_)
    a,b = convert.convert(measurements=identity[:,reverse],separate_observables=True)
    da,db = convert.convert(measurements=np.zeros((1,n),dtype=np.bool_),separate_observables=True)
    check(as_words((a^da)[:,det].T)==D,"Detector calibration drift")
    L = as_words((b^db).T)
    determined = full.count_determined_measurements()
    d,joint,s = Eliminate(D).rank(),Eliminate(D+L).rank(),Eliminate(N).rank()
    complete = (s==len(N)==n-determined and joint==determined and
                all(not ((x&v).bit_count()&1) for v in D+L for x in N))
    check(complete,"Incomplete repeat span or missing stable directions")
    out = {name:panel(i,name,A,N,D,L,item["variants"][name],raw,logical)
           for name,A in banks(i,n,D).items()}
    return dict(key=key,n=n,detector_rank=d,determined=determined,repeat=s,validated=complete,
                independent=joint-d,panels=out,clean=n+65,probes=n+1,
                test_pairs=len(raw)//2,zero_pairs=64)


def summarize(rows):
    totals = {k:sum(row[k] for row in rows) for k in ("n","clean","probes","test_pairs","zero_pairs")}
    panels = {}
    for name in rows[0]["panels"]:
        count = Counter()
        for r in rows:
            p = r["panels"][name]
            first,last = p["variants"]
            count.update([p["expected"]])
            count.update(first_panels=int(first["correct"]),last_panels=int(last["correct"]),
                         issues=int(last["status"]=="ready"),
                         false_release=int(last["status"]=="ready" and not last["correct"]))
            if "scores" in p:
                count.update(p["scores"])
                count.update({"full_"+label:int(g) for label,g in p["guaranteed"].items()})
                count.update(tests=p["trials"],always_equal=p["always_equal"],
                             individual=int(p["single_distinguishes"]),cost=sum(last["costs"]),
                             exact_cost=sum(p["exact_costs"]))
        panels[name] = dict(count)
    return dict(totals=totals,panels=panels)


def main(mode):
    sealed = (ROOT/"sensors.holo").read_bytes()
    check(mode in ("record","check") and sha256(sealed).hexdigest()==PIN,"Wrong packet")
    cases = json.loads(sealed)["geometry"]["coordinates"]["cases"]
    rows = []
    for i,(key,item) in enumerate(zip(settings(),cases,strict=True)):
        entry = one(i,key,item)
        rows.append(entry)
        print(i,key,entry["independent"],[p["variants"][-1]["correct"]
              for p in entry["panels"].values()],flush=True)
    result = summarize(rows)
    print(result,flush=True)
    data = (json.dumps(dict(input=PIN,summary=result,rows=rows),sort_keys=True,indent=2)+"\n").encode()
    path = ROOT/"scores.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as stream:
            stream.write(data)
    check(path.read_bytes()==data,"Score changed")
    print("scores.json",sha256(data).hexdigest(),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
