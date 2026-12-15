"""Acquire shared odd packets and seal all predictions before the independent fits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh collect257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import argparse
import json
import sys
from pathlib import Path
from random import Random
from hashlib import shake_256
from math import log

import numpy as np
from sample242 import seeds
from levels240 import solve
from picard230 import extend
from rerender251 import pack
from waves251 import kernel
from emit253 import disturb,PATTERNS
from bank257 import N,U,STEP,SIG,PRIMES,ARMS,POLICIES,members,rows,point,check_bank
from peel227 import need,encoded,digest,save,lock

SOURCE = ("PLAN257.md","bank257.py","bank257.json","observer257.py","thin256.py",
          "frontier255.py","transfer252.py","spacing255.py","emit253.py","peel227.py",
          "rerender251.py","dense251.txt","waves251.py","sample242.py","levels240.py",
          "picard230.py","scan239.json","levels240.json","levels241.json","levels242.json")


def render(settings):
    a,b,ang,index,_ = kernel(64,4)
    L = np.log(np.unique(a*a+b*b))
    matrices = {s:np.exp(-.5*np.outer(s+1j*np.arange(N)*STEP,L)) for s in settings}
    old = [list(map(int,l.split())) for l in lock("dense251.txt").splitlines()]
    levels = seeds()
    need(len(levels)==len(old)==76,"Frozen panel")
    output = {s:[] for s in settings}
    for i,z in enumerate(levels):
        raw,err = solve(z,26,62,256)
        need(max(err)<1e-8,"Odd fit")
        tab = extend(raw,31,q=228)
        offset = ((i*37)%83-41)*log(2)
        need(pack(tab,64,4,offset).tolist()==old[i],"Historical source drift")
        c = np.bincount(index,weights=ang*tab[a,b])
        for s,M in matrices.items():
            wave = abs(M@c)
            need(wave.min()>1e-13,"Magnitude unresolved")
            v = np.rint(U*(np.log(wave)+offset)).astype(np.int64)
            output[s].append((v-v[0]).tolist())
    return output


def noise(key):
    code = shake_256(("study257/"+key).encode()).digest(N)
    return [1 if k&1 else -1 for k in code]


def pilots():
    data = json.loads(lock("pilot257.json"))
    out = []
    for i,x in enumerate(data["tapes"]):
        for name in PATTERNS:
            if name=="random":
                v = noise("pilot/"+str(i))
            else:
                target = rows(97,4)[0][1 if name.endswith("Q") else 3]
                sign = 1 if name.startswith("plus") else -1
                v = [sign if w>=0 else -sign for w in target]
            out.append((i,name,disturb(x,v,0)))
    Random(2577300).shuffle(out)
    return out


def borrow(y,s,targets):
    before = digest(encoded(y))
    answer = {str(p):point(y,p,s) for p in targets}
    try:
        for j in range(N):
            y[j] += U*7919
        need({str(p):point(y,p,s) for p in targets}==answer,"Gain")
    finally:
        for j in range(N):
            y[j] -= U*7919
    need(digest(encoded(y))==before,"Tape restoration")
    return dict(packet=before,ordered=answer)


def trials(i,k,y,quote,tapes):
    need(digest(encoded(y))==quote["tape"],"Binding")
    purchases = {}
    for p in ARMS:
        for label in POLICIES:
            s,d = quote["choices"][str(p)][label]
            need(s in SIG and d>0,"No registered reuse")
            purchases.setdefault((s,d),set()).update(members(p))
    need(set(s for s,d in purchases)==set(SIG),"Unpaid setting")
    ans = {}
    for (s,d),targets in sorted(purchases.items()):
        paid = disturb(tapes[s][i],noise(f"final/{i}/{k}"),d)
        ans[f"{s}.{d}"] = dict(readings=2*N,extra=N*d,**borrow(paid,s,sorted(targets)))
    return dict(id=i,key=k,pilot=quote["tape"],paid=ans)


def run(arg):
    need(encoded(check_bank())==encoded({k:v for k,v in json.loads(lock("bank257.json")).items()
                                        if k!="inputs"}),"Grid drift")
    if arg.pilots:
        for _,_,y in pilots():
            print(*y)
        return
    src = {f:digest(lock(f)) for f in SOURCE}
    src["collect257.py"] = digest(Path(__file__).read_bytes())
    if arg.render:
        tag = "pilot257.json"
        body = encoded(dict(inputs=src,tapes=render([4])[4]))
    elif arg.prices:
        tag = "prices257.json"
        body = sys.stdin.buffer.read()
        need(len(json.loads(body)["rows"])==380,"Prices")
    else:
        src.update({f:digest(lock(f)) for f in ("prices257.json","pilot257.json")})
        prices = json.loads(lock("prices257.json"))["rows"]
        fresh = render([5,6])
        tapes = {4:json.loads(lock("pilot257.json"))["tapes"],**fresh}
        records = [trials(i,k,y,q,tapes) for (i,k,y),q in zip(pilots(),prices,strict=True)]
        tag = "sealed257.json"
        body = encoded(dict(inputs=src,fresh=fresh,rows=records))
    save(tag,body,arg.write)
    print(tag,digest(body),flush=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    sub = a.add_mutually_exclusive_group()
    sub.add_argument("--render",action="store_true")
    sub.add_argument("--pilots",action="store_true")
    sub.add_argument("--prices",action="store_true")
    act = a.add_mutually_exclusive_group()
    act.add_argument("--check",action="store_true")
    act.add_argument("--write",action="store_true")
    q = a.parse_args()
    need(q.check or q.write or q.pilots,"Replay mode")
    run(q)
