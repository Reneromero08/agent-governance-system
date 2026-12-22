"""Use the independently inverted cosine sector to test branch and rank claims.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolate a second Picard line and test one angular projection on four branches
OFF-FRAME: certified full-level spectrum, supplied Hecke laws, resolved angular coefficients, exact symmetry sector
"""
from pathlib import Path
from hashlib import sha256
import json,sys
from fractions import Fraction
from flint import arb,acb,ctx
def need(ok,msg):
    if not ok:
        raise ValueError(msg)
def get(name):
    return json.loads(Path(name+".json").read_text())
def record(name,x):
    if "--check" in sys.argv:
        need(x==get(name),"drift "+name)
    else:
        with open(name+".json","x") as f:
            f.write(json.dumps(x,separators=(",",":"))+"\n")
ctx.prec,ctx.threads=448,1

Z=10**16
ctx.prec=160
def box(v):
    def ceil(x):
        return int((x*Z).upper().ceil().unique_fmpz())
    return [-ceil(-v),ceil(v)]
def unpack(z):
    return arb(z[0]).union(arb(z[1]))/Z
def rect(v):
    return [box(v.real),box(v.imag)]
def unrect(z):
    return acb(*map(unpack,z))

from math import isqrt
from flint import acb_mat
ctx.prec=200


def fields(e,o):
    ee,oo=get(e),get(o)
    need(ee["center"]==oo["center"],"center")
    def mapping(t):
        return {(a,b):arb(l).union(arb(h))/t["scale"] for a,b,l,h in t["rows"]}
    C,W=mapping(ee),mapping(oo)
    sq=1+C[4,3]-C[5,0]
    need(sq>0 and C[1,0]==1 and W[2,1]==1,"scale")
    d=(sq/2).sqrt()
    def coeff(z,sgn):
        x,y=int(z.real),int(z.imag)
        a,b=sorted((abs(x),abs(y)),reverse=True)
        if b==0 or a==b:
            return C[a,b]
        sign=1 if x*y*(abs(x)-abs(y))>0 else -1
        return C[a,b]+sgn*sign*d*W[a,b]
    return -C[1,1],coeff


def audit():
    sources=[fields("../picard_pair/even","../picard_transport/odd"),fields("second","odd")]
    need(sources[1][0]<sources[0][0],"order")
    tails=get("spatial")
    p,q=3+2j,4+1j
    u,v=p.conjugate(),q.conjugate()
    inds=[p*p,u*u,13,q*q,v*v,17,p*q,p*v,u*q,u*v]
    results={}
    broken=[]
    for k,(tag,f) in enumerate(reversed(sources)):
        for j,sgn in enumerate((1,-1)):
            row=str(k)+str(j)
            for i,z in enumerate(inds):
                truth=f(z,sgn)
                a=unpack(tails["point"][row][i])
                b=unpack(tails["propagated"][row][i])
                results[row+"_"+str(i)]=dict(truth=box(truth),point=box(abs(a-truth))[1],
                    propagated=box(abs(b-truth))[1],overlap=b.overlaps(truth))
                if i in [0,1,3,4]:
                    broken.append(box(abs(a+1-truth))[0])
    keys=get("keys")
    total=sum(map(sum,keys))
    H={}
    err=arb(0,arb("1e-8").upper())
    for name,r in get("packet").items():
        n=int(name)
        out=acb(0)
        for a in range(1,isqrt(n)+1):
            b=isqrt(n-a*a)
            if a*a+b*b!=n:
                continue
            coef=sum(w*f(complex(a,b),sign) for (_,f),pair in zip(sources,keys,strict=True)
                     for w,sign in zip(pair,(1,-1),strict=True))/total
            out+=acb(a,-b)**4/n**2*coef
        H[n]=out+acb(err,err)
        need(H[n].overlaps(unrect(r)),"independent packet")
    det=acb_mat([[H[m*n] for n in [1,9,13,17]] for m in [1,2,5,10]]).det()
    cap=Z*3//100
    scores={k:sum(v[k]<cap for v in results.values()) for k in ["point","propagated"]}
    report=dict(scale=Z,errors=results,scores=scores,overlap=sum(v["overlap"] for v in results.values()),
        worst_point=max(v["point"] for v in results.values()),worst_propagated=max(v["propagated"] for v in results.values()),
        damage_floor=min(broken),direct_det=rect(det),lower=box(abs(det))[0])
    print({k:v for k,v in report.items() if k!="errors"})
    record("spatial_results",report)
    need(scores["point"]==40 and min(broken)>cap and abs(det)>0,"control or central miss")


if __name__=="__main__":
    audit()
