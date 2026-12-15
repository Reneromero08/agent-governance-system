"""Rebuild the numerical wave tables and audit the conditional assumptions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh truth260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

import os
from fractions import Fraction as F
from math import log,ceil
from pathlib import Path
from random import Random
import numpy as np
from flint import arb,ctx

from sample242 import seeds
from levels240 import solve
from picard230 import extend
from waves251 import kernel
from rerender251 import pack
from observer258 import NS
from posterior260 import tapes,residuals,U,E,PRICE,Z,lift
from thin258 import COORD,ODD,caps,MAX
from frame257 import ball
from grade254 import load
from peel227 import need,save,encoded,lock,digest,mode

SOURCE = ("truth260.py","PLAN260.md","TIGHTPLAN260.md","contour260.json",
          "tight260.json","local260.json","posterior260.json","posterior260.py","thin258.py",
          "stimulus260.json","run258.py","sample242.py","levels240.py","picard230.py",
          "waves251.py","rerender251.py","dense251.txt","observer258.py")
R = 1<<112


def path():
    return Path(os.environ["TMPDIR"])/"reference260.f8"


def table():
    a,b,angle,index,_ = kernel(64,4)
    identities = seeds()
    old = [list(map(int,l.split())) for l in lock("dense251.txt").splitlines()]
    need(len(identities)==len(old)==76,"Archive")
    rows = []
    for i,s in enumerate(identities):
        raw,err = solve(s,26,62,256)
        need(max(err)<1e-8,"Odd fit")
        tab = extend(raw,31,q=228)
        need(pack(tab,64,4,((i*37)%83-41)*log(2)).tolist()==old[i],"Prior archive")
        c = np.bincount(index,weights=angle*tab[a,b])
        need(c[0]!=0 and len(c)==len(NS)+1,"Anchor")
        rows.append(c[1:]/c[0]*(5/np.asarray(NS))**3.5)
        if i%16==15:
            print("reference",i+1,flush=True)
    idx = list(range(76))
    Random(260101).shuffle(idx)
    data = np.asarray([rows[i] for i in idx],dtype="<f8")
    if not path().exists():
        with path().open("xb") as f:
            f.write(data.tobytes())
    need(not path().is_symlink() and path().read_bytes()==data.tobytes(),"Reference cache")
    return idx,data


def exact(row):
    return [F(float(x)) for x in row]


def audit(data,record,env,amp):
    # Use the binary64 vector exactly. No projection or bin choice.
    q = exact(data)
    need(sum(map(abs,q))<F(38,100),"True table mass")
    v = dict(zip(NS,q,strict=True))
    escape = [m for m in COORD if abs(v[m])>env[F(m,5)]]
    mismatch = {m<<k:v[m<<k]-v[m]*v[5<<k] for m in ODD
                for k in range(1,9) if m<<k<=MAX}
    mismatch[2560] = v[2560]-v[80]*(v[160]-v[40]/128)
    need(set(mismatch)==set(NS)-set(COORD),"Lift audit")
    delta = [abs(x-F(y,Z)) for x,y in zip(q,lift(record["x"]),strict=True)]
    error = sum(ball(e)*w for e,w in zip(delta,amp,strict=True))
    return dict(outside=escape,product_misses=sum(bool(a) for a in mismatch.values()),
                max_defect=str(max(map(abs,mismatch.values()))),
                halfplane=int((PRICE*error).upper().ceil().unique_fmpz()))


def run():
    packet = tapes()
    for u in load("local260.json")["rows"]:
        need(digest(packet[:,u["index"]].tobytes())==u["input"],"Last retry")
    ids,data = table()
    ctx.prec,ctx.threads = 192,1
    predictions = load("posterior260.json")["rows"]
    amps = [(arb(m)/5)**(arb(13)/4) for m in NS]
    odds,ladder = caps()
    env = odds | ladder
    out = []
    for i,inputs,truth,p,t,u in zip(ids,packet.T,data,predictions,
            load("contour260.json")["rows"],load("tight260.json")["rows"],strict=True):
        h = digest(inputs.tobytes())
        need(p["input"]==t["input"]==u["input"]==h,"Binding")
        out.append(dict(id=i,input=h,**audit(truth,p,env,amps)))
    # A dyadic approximation is used only for replaying the data generator's
    # log errors. Over the sensor line it changes the log by <1/U.
    need(len(NS)*U*2<R,"Raw rounding guard")
    coeffs = [[round(v*R) for v in exact(row)] for row in data]
    lo,hi = [2*U]*76,[0]*76
    for j,_,y in residuals(packet,coeffs,R):
        for col,s in enumerate(zip(*y,strict=True)):
            lo[col],hi[col] = min(lo[col],min(s)),max(hi[col],max(s))
    def verdict(t):
        return "in" if t+7<=E*U else "out" if t-7>E*U else "borderline"
    for v,x,y in zip(out,lo,hi,strict=True):
        v.update(lo=x-U,hi=y-U,fixed=verdict(max(abs(x-U),abs(y-U))),
                 free=verdict(F(y-x,2)))
    print("Coverage",max(p["halfplane"] for p in out)/PRICE,
          "box misses",sum(bool(p["outside"]) for p in out),
          "identity misses",sum(bool(p["product_misses"]) for p in out),flush=True)
    print("Gain",[(k,t,sum(p[k]==t for p in out))
                    for k in ("fixed","free") for t in ("in","borderline","out")])
    return dict(rows=out,scale=PRICE,log_scale=U,guard=7,epsilon=str(E),
                archive=digest(data.tobytes()))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("truth260.json",encoded(dict(inputs=src,**run())),write)
