"""Resolve a single transcript by parity-balanced contrasts at one height.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh blind232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
from flint import arb,acb,ctx

from angular229 import TICKS
from search232 import HEIGHT,ITER,SCALE
from peel227 import HERE,digest,encoded,save,lock,mode,need

VARIANTS = ("clean","a+","a-","b+","b-","reverse")


def clip(x):
    return (abs(x+2)-abs(x-2))/2


def dot(q,y):
    return sum(a*b for a,b in zip(q,y,strict=True))


def response(x,z):
    return -abs(1-x*z+z*z).log()


def setup(d):
    row = dict(d["row"])
    sites = sorted(set(row)|{-m for m in row})
    q = [arb(row.get(m,0))/SCALE for m in sites]
    angle = acb(2,1).arg()
    t = arb(d["height"])/HEIGHT
    delta = t*arb(5).log()/2
    z = [acb(0,-delta-4*m*angle).exp()/125 for m in sites]
    l = acb(0,-t*arb(2).log()/2).exp()/8
    i,j = (sites.index(m) for m in d["pair"])
    return q,z,l,i,j


def read(y,ops):
    q,z,l,i,j = ops
    a = b = arb(0)
    for _ in range(ITER):
        residual = [v-response(a,u)-response(b,w)+a*u.real+b*w.real
                    for v,u,w in zip(y,z,reversed(z),strict=True)]
        a,b = clip(dot(q,residual)),clip(dot(q[::-1],residual))
    def stripped(k):
        return y[k]-response(a,z[k])-response(b,z[-k-1])
    s = (stripped(i)-stripped(j))/2
    # Invert the ramified contrast on [-2,2], saturating at either end.
    def contrast(x):
        return (response(x,l)-response(x,-l))/2
    lo,hi = arb(-2),arb(2)
    for _ in range(70):
        mid = (lo+hi)/2
        v = contrast(mid)
        if s<v:
            hi = mid
        elif s>v:
            lo = mid
        else:
            need(abs(v-s)<arb(1)/10**22,"Bisection precision")
            lo,hi = mid-arb(1)/10**20,mid+arb(1)/10**20
            break
    d = (lo+hi)/2+arb(0,(hi-lo)/2)
    return d,a,b


def predict(logs,ops):
    q = ops[0]
    need(len(logs)==len(q),"Resolution")
    out = []
    for name in VARIANTS:
        row = q[::-1] if name[0]=="b" else q
        e = {"+":95,"-":-95}.get(name[-1],0)
        y = [arb(v)/TICKS-(1+arb(e*int((w>0)-(w<0)))/10**7).log()
             for v,w in zip(logs,row,strict=True)]
        if name=="reverse":
            y.reverse()
        triple = read(y,ops)
        guesses = [int((x.mid()*SCALE+arb(1)/2).floor().unique_fmpz()) for x in triple]
        need(all(abs(x*SCALE-k)<1 for x,k in zip(triple,guesses,strict=True)),"Uncertain output")
        out.append(guesses)
    return out


def run(write):
    ctx.prec,ctx.threads = 256,1
    src = {f:digest(lock(f)) for f in ("blind232.py","panel232.py","BAND_PLAN232.md",
                                      "search232.json","search232.py","angular229.py","peel227.py")}
    raw = (HERE/"panel232.json").read_bytes()
    src["panel232.json"] = digest(raw)
    data = json.loads(raw)
    need(data["ticks"]==TICKS and all(src[k]==v for k,v in data["inputs"].items() if k in src),
         "Metadata")
    designs = {str(r["cap"]):r for r in json.loads(lock("search232.json"))["rows"]}
    inputs = dict(fresh=data["fresh"],primary=[a for a,b in data["pairs"]],
                  conjugate=[b for a,b in data["pairs"]])
    out = {}
    for name,idx in data["index"].items():
        ops = setup(designs[name])
        out[name] = {p:[predict([v[i] for i in idx],ops) for v in rows] for p,rows in inputs.items()}
        print("Cap",name,flush=True)
    packet = encoded(dict(inputs=src,unit=SCALE,variants=VARIANTS,predictions=out))
    save("blind232.json",packet,write)
    print("Sealed forecasts",digest(packet))


if __name__=="__main__":
    run(mode())
