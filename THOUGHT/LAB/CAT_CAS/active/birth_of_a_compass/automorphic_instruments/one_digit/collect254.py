"""Supply anonymous pilots, then simulate only the sealed purchases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh collect254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import argparse
from hashlib import shake_256
import json

from emit253 import disturb,PATTERNS
from observer254 import N,P,METHODS,POLICIES,point,rows,U
from peel227 import lock,need,digest,encoded,save
from transfer252 import line,moments

SOURCE = ("PLAN254.md","observer254.py","collect254.py","dense251.txt","prices254.json",
          "transfer252.py","precision252.py","predict253.py","repair253.py","emit253.py",
          "peel227.py","curiosity251.py","quiet251.py")


def signs(key):
    return [1 if v&1 else -1 for v in shake_256(("study254/"+key).encode()).digest(N)]


def packets():
    data = [list(map(int,s.split())) for s in lock("dense251.txt").splitlines()]
    need(len(data)==76 and all(len(x)==N for x in data),"Scope")
    for i,x in enumerate(data):
        for pattern in PATTERNS:
            if pattern=="random":
                v = signs("pilot/"+str(i))
            else:
                w = moments()[1][0] if pattern[-1]=="Q" else line(P)
                s = -1 if pattern.startswith("minus") else 1
                v = [s if t>=0 else -s for t in w]
            yield i,pattern,x,disturb(x,v,0)


def borrow(tape):
    before = digest(encoded(tape))
    pairs = {m:point(tape,P,m) for m in METHODS}
    shift = 7919*U
    try:
        for j in range(N):
            tape[j] += shift
        need(all(point(tape,P,m)==pairs[m] for m in METHODS),"Unknown gain")
    finally:
        for j in range(N):
            tape[j] -= shift
    need(before==digest(encoded(tape)),"Restoration")
    return dict(restored=before,pairs=pairs)


def run(write):
    sources = {k:digest(lock(k)) for k in SOURCE}
    orders = json.loads(lock("prices254.json"))["rows"]
    out = []
    for (i,key,tape,first),order in zip(packets(),orders,strict=True):
        need(order["tape"]==digest(encoded(first)),"Changed pilot")
        noise = signs("final/"+str(i)+"/"+key)
        requested = {order[m][k] for m in METHODS for k in POLICIES}
        purchases = {}
        for b in sorted(requested-{None}):
            y = first if b==0 else disturb(tape,noise,b)
            purchases[str(b)] = dict(readings=N*(1+int(b>0)),extra=N*b,**borrow(y))
        # Clean prediction is a diagnostic computed only after purchases.
        out.append(dict(id=i,pattern=key,trial=purchases,pilot=digest(encoded(first)),
                        clean=borrow(tape) if key=="random" else None))
    data = encoded(dict(inputs=sources,rows=out))
    save("sealed254.json",data,write)
    print("Forecasts",len(out),digest(data))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    for k in ("pilots","write","check"):
        group.add_argument("--"+k,action="store_true")
    cli = ap.parse_args()
    if cli.pilots:
        for *_,y in packets():
            print(*y)
    else:
        run(cli.write)
