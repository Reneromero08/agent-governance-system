"""Bind prices to anonymous pilots and seal the paid forecasts before grading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh collect256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import argparse
from hashlib import shake_256
import json
import sys
from pathlib import Path
from random import Random

from emit253 import disturb,PATTERNS
from observer256 import N,P,GRID,POLICIES,point,rows,U
from render256 import render
from peel227 import lock,need,digest,encoded,save

SOURCE = ("PLAN256.md","observer256.py","collect256.py","render256.py","render256.json",
          "thin256.py","thin256.json","transfer252.py","precision252.py","emit253.py",
          "peel227.py","curiosity251.py","short256.txt","long256.txt")


def signs(key):
    return [1 if v&1 else -1 for v in shake_256(("study256/"+key).encode()).digest(N)]


def packets():
    designs = json.loads(lock("thin256.json"))["grids"]
    batch = []
    for m,k in GRID.items():
        for s in (4,5):
            need(designs[m]["rows"][str(s)]==digest(encoded(rows(m,s))),"Decoder drift")
        data = [list(map(int,s.split())) for s in lock(k+"256.txt").splitlines()]
        need(len(data)==76 and all(len(x)==N and x[0]==0 for x in data),"Packets")
        for i,x in enumerate(data):
            for pat in PATTERNS:
                if pat=="random":
                    v = signs("pilot/"+str(i))
                else:
                    w = rows(m,4)[0][1 if pat[-1]=="Q" else 3]
                    s = -1 if pat.startswith("minus") else 1
                    v = [s if t>=0 else -s for t in w]
                batch.append((m,i,pat,x,disturb(x,v,0)))
    Random(256061).shuffle(batch)
    return batch


def borrow(tape,m):
    before = digest(encoded(tape))
    pair = point(tape,P,m)
    shift = 7919*U
    try:
        for j in range(N):
            tape[j] += shift
        need(point(tape,P,m)==pair,"Gain")
    finally:
        for j in range(N):
            tape[j] -= shift
    need(before==digest(encoded(tape)),"Restoration")
    return dict(restored=before,pair=pair)


def run(write,prices):
    if prices:
        record = sys.stdin.buffer.read()
        need(len(json.loads(record)["rows"])==380*len(GRID),"Prices")
        save("prices256.json",record,write)
        print("Prices",digest(record))
        return
    src = {k:digest(lock(k)) for k in SOURCE+("prices256.json",)}
    orders = json.loads(lock("prices256.json"))["rows"]
    batch = packets()
    extra = {k:set() for k in GRID.values()}
    for (m,i,key,_,first),order in zip(batch,orders,strict=True):
        need(order["method"]==m and order["tape"]==digest(encoded(first)),"Pilot binding")
        for entry in order["choice"].values():
            if entry and entry[0]==5:
                extra[GRID[m]].add(i)
    cool = render(5,extra)
    out = []
    for (m,i,key,x,first),order in zip(batch,orders,strict=True):
        noise = signs("final/"+str(i)+"/"+key)
        purchases = {}
        for entry in order["choice"].values():
            if entry is None:
                continue
            sigma,b = entry
            label = str(sigma)+"."+str(b)
            if label in purchases:
                continue
            source = x if sigma==4 else cool[GRID[m]][str(i)]
            y = first if not b else disturb(source,noise,b)
            purchases[label] = dict(readings=N*(1+int(b>0)),extra=N*b,**borrow(y,(m,sigma)))
        out.append(dict(id=i,method=m,pattern=key,trial=purchases,pilot=order["tape"]))
    data = encoded(dict(inputs=src,rows=out,cold=cool))
    save("sealed256.json",data,write)
    print("Forecasts",len(out),digest(data),{k:len(v) for k,v in cool.items()})


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    for k in ("pilots","write","check"):
        group.add_argument("--"+k,action="store_true")
    ap.add_argument("--prices",action="store_true")
    cli = ap.parse_args()
    if cli.pilots:
        for m,i,k,x,y in packets():
            print(m,*y)
    else:
        run(cli.write,cli.prices)
