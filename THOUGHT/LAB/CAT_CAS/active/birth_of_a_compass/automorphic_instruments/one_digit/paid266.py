"""Certify past-visit costs and construct a pair on a worst-debit extension.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh paid266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
import numpy as np
from grant266 import SRC as BASE
from audit266 import setup,verify,response,H,SAFE,D
from grade254 import load,check
from bare265 import vectors
from judge265 import Frame,mask
from live265 import expand
from wall264 import direct
from double261 import cache,E,SCALE,ball,bounds
from flint import arb
from peel227 import mode,save,need,digest,encoded,lock

SRC = BASE+tuple("""
grant266.json paid266.py audit266.py audit266.json odd266.py bare265.py
meet265.json live265.py wall264.py grade261.py worlds261.py
""".split())


def extend(f,A,c,P,q,bank,rows,n):
    y,cost = response(A,c,q)
    extra = []
    for j in np.flatnonzero(abs(y)>SAFE).tolist():
        s = 1 if y[j]>0 else -1
        r = abs(int(y[j]))-SAFE
        u,i = max((F(SAFE-s*int(v[j]),fee),i) for i,(v,fee) in rows.items())
        extra.append((r/u,j,i,F(r,SAFE-s*int(rows[i][0][j]))))
    extra.sort(reverse=True)
    chosen = extra[:n]
    ids = P+[j for _,j,_,_ in chosen]
    need(len(set(ids))==len(P)+n and sum(d for d,_,_,_ in chosen)<cost,"Budget")
    total = 1+sum(t for _,_,_,t in chosen)
    combined = [(b+sum(t*bank[i]["point"][k] for _,_,i,t in chosen))/total
                for k,b in enumerate(q)]
    need(max(map(abs,combined[:-1]))<=D and abs(combined[-1])<=143*D,"Box")
    objective = sum(int(x)*u for x,u in zip(c,combined,strict=True))
    need(objective>H,"Payment")
    h = combined[-1]
    tape = np.frombuffer(cache().read_bytes(),"<i8")
    need(digest(tape.tobytes())==load("double261.json")["packet"]["sha256"],"Column")
    errors = []
    for j in ids:
        need(abs(sum(int(x)*u for x,u in zip(A[j],combined,strict=True)))<=SAFE,"Row")
        g,phi = f.sensor(j)
        U = sum(phi[p]*ball(E*t/D) for p,t in zip(f.ps,combined[:-1],strict=True))
        for s in (1,-1):
            err = abs(abs(g+s*U).log()+1+s*ball(E*h/D)-arb(int(tape[j]))/SCALE)
            need(err<ball(E),"Raw tape")
            errors.append(bounds(err,10**24)[1])
    roots = direct(f,combined[:-1])
    need(roots["pass_direct"],"Independent separation")
    return dict(ids=ids,peak=max(errors),limit=str(E),tick=10**24,roots=roots,
                factors=[[j,i,str(t)] for _,j,i,t in chosen],
                mixture=[str(x/D) for x in combined],objective=str(objective/D**2))


def run():
    t,g,first = [load(k+"266.json") for k in ("repair","grant","audit")]
    for a in (g,t,first):
        check(a["inputs"])
    need(first["nonlinear"]["lower"]>62025793,"Missing transport")
    A,c = setup(t)
    points = t["paths"]["feedback"]["points"]
    rows = {}
    for i,p in enumerate(points):
        if p["point"] is not None:
            y,cost = response(A,c,p["point"])
            need(np.max(abs(y))<=SAFE and cost<0,"Correction")
            rows[i] = y,-cost
    pivot = load("meet265.json")["trials"][0]
    node = expand(pivot["dag"])[-1][0]
    anchors = mask(A[:,:-1],vectors(pivot)[node])
    need(len(anchors)==8 and load("bare265.json")["summary"]["depth"]==8,"Root")
    out = {}
    pair = None
    for k,r in g["trials"].items():
        ids = r["paid"]
        if r["q"] is None:
            out[k] = dict(paid=ids,total=len(ids),lower=0)
            continue
        z,_ = response(A,c,r["q"])
        need(len(set(ids))==len(ids) and max(abs(z[ids]))<=SAFE,"Paid")
        v = verify(A,c,rows,r)
        out[k] = dict(v,paid=ids,total=len(ids)+v["lower"])
        if k=="old":
            pair = extend(Frame(),A,c,ids,r["q"],points,rows,v["lower"]-1)
    need(all(out[str(j)]["paid"]==[j] for j in anchors),"Branch")
    summary = dict(universal=min(out[str(j)]["total"] for j in anchors),
                   given={k:x["total"] for k,x in out.items() if not k.isdigit()},
                   covered=len(pair["ids"]) if pair else None,
                   separated=pair["roots"]["lower"] if pair else None)
    need(digest(A.tobytes())==t["rows"],"Restored")
    print("Conditional",summary,flush=True)
    return dict(summary=summary,trials=out,pair=pair)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("paid266.json",encoded(dict(inputs=src,**run())),write)
