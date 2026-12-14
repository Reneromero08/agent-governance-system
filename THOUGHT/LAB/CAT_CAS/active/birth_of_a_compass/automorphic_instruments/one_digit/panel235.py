"""Produce character triples, two mirror controls, fresh populations and Picard readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh panel235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

import json
import subprocess
from flint import arb,ctx
from bound235 import height,load
from panel233 import lattice
from panel234 import hide,key,cases
from panel231 import wave
from peel227 import HERE,need,digest,encoded,mode,lock,save

PLAN = "JOINT_PLAN235.md"
SRC = (PLAN,"bound235.py","bound235.json","panel235.py","read235.py","blind235.py",
       "panel233.py","panel231.py","panel234.py","bound234.json","instrument233.json",
       "lattice229.py","angular229.py","picard230.py","produce230.py","peel227.py",
       "panel234.json","grade234.json")
TRIPLES,SAMPLES,SIZE = 96,24,48


def draws(seed):
    for j in range(TRIPLES):
        x = key(seed,"coeff",j)
        a,b = (int.from_bytes(x[i:i+2],"big")%128+1 for i in (0,2))
        f = a*4*arb.pi()/arb(13).log()
        g = b*4*arb.pi()/arb(5).log()
        for y in (f,g,-f-g):
            yield (9000+4*j,32*y,0)


def fresh(seed,tag,power,n):
    return [(power+j*4,1+int.from_bytes(key(seed,tag,j)[:2],"big")%4096,0) for j in range(n)]


def points():
    return [(s*4*m,t) for reader in load("bound235.json")["readers"]
            for m,t in [(reader["x"]["high"]["m"],arb(reader["x"]["high"]["t"])/1000),
                        *((i,height()) for i in reader["ms"])] for s in (-1,1)]


def group(seed,tag,rows,fault=False):
    n = len(rows)
    a = [row[:8] for row in rows]
    b = [row[8:10]+rows[(i+int(fault))%n][10:] for i,row in enumerate(rows)]
    return [hide(seed,tag+".a",a),hide(seed,tag+".b",b)]


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {k:digest(lock(k)) for k in SRC}
    fname = "panel235.json"
    if write:
        seed = subprocess.check_output(["git","log","-1","--format=%H","--diff-filter=A",
                                        "--",PLAN],cwd=HERE,text=True).strip()
    else:
        seed = json.loads(lock(fname))["seed"]
    need(len(seed) in (40,64),"Registration")
    sites = points()
    need(len(sites)==16 and len({abs(n) for n,t in sites})==8,"Overlap")
    rows = lattice(list(draws(seed)),sites)
    trip,controls,fault = [],[],[]
    for j in range(TRIPLES):
        batch = rows[3*j:3*j+3]
        tag = "triple"+str(j)
        trip.append(group(seed,tag,batch))
        fault.append(group(seed,tag,batch,True))
        twin = [[r[i^1] for i in range(16)] for r in batch]
        controls.append(group(seed,"twin"+str(j),batch+twin))
    print("Triples",len(trip),flush=True)
    sample = []
    bank = fresh(seed,"new",9600,SAMPLES*SIZE)
    for j in range(SAMPLES):
        sub = lattice(bank[j*SIZE:j*SIZE+SIZE],sites)
        sample.append(group(seed,"sample"+str(j),sub))
    print("Regular samples",len(sample),flush=True)
    old = load("panel234.json")["seed"]
    start = sum(map(len,load("grade234.json")["references"][:15]))
    retry = group(seed,"retry",lattice(cases(old,start,4),sites))
    picard = [r for pair in wave(sites) for r in pair]
    idx = sorted({s*m for item in load("instrument233.json")["bob"][6:]
                  for m,q in item["row"] for s in (-1,1)})
    need(not {abs(m) for m in idx}&{abs(n)//4 for n,t in sites},"Shared angle")
    trans = fresh(seed,"transfer",14400,SIZE)
    held = [[] for _ in trans]
    for i in range(0,len(idx),24):
        block = lattice(trans,[(4*m,arb(1)) for m in idx[i:i+24]])
        for r,vals in zip(held,block,strict=True):
            r.extend(vals)
    # No local coefficients enter any call to the producer.
    record = dict(inputs=src,seed=seed,triple=trip,twins=controls,fault=fault,sample=sample,
                  retry=retry,picard=group(seed,"picard",picard),transfer_sites=idx,
                  transfer=hide(seed,"other",held))
    save(fname,encoded(record),write)
    print(digest(encoded(record)))


if __name__=="__main__":
    run(mode())
