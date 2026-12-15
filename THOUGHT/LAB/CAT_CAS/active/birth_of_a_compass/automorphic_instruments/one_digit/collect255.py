"""Supply anonymous pilots and remeasure at the committed prices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh collect255.py --check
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

from emit253 import disturb,PATTERNS
from observer255 import N,P,METHODS,POLICIES,point,rows,U
from peel227 import lock,need,digest,encoded,save

GRIDS = dict(old="dense251.txt",selected="selected255.txt",edge="edge255.txt")
SOURCE = ("PLAN255.md","observer255.py","collect255.py","render255.py","render255.json",
          "spacing255.py","selector255.py","design255.json","transfer252.py","precision252.py",
          "predict253.py","repair253.py","emit253.py","peel227.py","curiosity251.py",
          "quiet251.py","guard254.py",*GRIDS.values())


def signs(key):
    return [1 if v&1 else -1 for v in shake_256(("study255/"+key).encode()).digest(N)]


def packets():
    design = json.loads(lock("design255.json"))["row_digests"]
    for m in METHODS:
        need(design[m]==digest(encoded(rows(P,m))),"Different projection")
        data = [list(map(int,s.split())) for s in lock(GRIDS[m]).splitlines()]
        need(len(data)==76 and all(len(x)==N for x in data),"Scope")
        for i,x in enumerate(data):
            for pat in PATTERNS:
                if pat=="random":
                    v = signs("pilot/"+str(i))
                else:
                    w = rows(P,m)[0][1 if pat[-1]=="Q" else 3]
                    s = -1 if pat.startswith("minus") else 1
                    v = [s if t>=0 else -s for t in w]
                yield m,i,pat,x,disturb(x,v,0)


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
        need(len(json.loads(record)["rows"])==380*len(METHODS),"Prices")
        save("prices255.json",record,write)
        print("Prices",digest(record))
        return
    sources = {k:digest(lock(k)) for k in SOURCE+("prices255.json",)}
    orders = json.loads(lock("prices255.json"))["rows"]
    out = []
    for (m,i,key,tape,first),order in zip(packets(),orders,strict=True):
        need(order["method"]==m and order["tape"]==digest(encoded(first)),"Changed pilot")
        noise = signs("final/"+str(i)+"/"+key)
        requested = {order[k] for k in POLICIES}
        purchases = {}
        for b in sorted(requested-{None}):
            y = first if b==0 else disturb(tape,noise,b)
            purchases[str(b)] = dict(readings=N*(1+int(b>0)),extra=N*b,**borrow(y,m))
        out.append(dict(id=i,method=m,pattern=key,trial=purchases,pilot=order["tape"]))
    data = encoded(dict(inputs=sources,rows=out))
    save("sealed255.json",data,write)
    print("Forecasts",len(out),digest(data))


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
