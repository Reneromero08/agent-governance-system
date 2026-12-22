"""The arithmetic dictionary is opened only after geometric prediction.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection geometry from unpaired field values and transfer to new arithmetic
OFF-FRAME: Gaussian parent, unit-invariant quadratic twists, calibrated coordinates and spatial values
"""
from pathlib import Path
import sys,cmath
sys.path.insert(0,str(Path("../picard_twist").resolve()))
from reader import *
from math import prod
import source
source.files=[("odd","even",2+1j)]
ctx.prec=256

def identify(r,d):
    n=r["map"][3]
    if type(n)!=int or not d["which"] or n<2:
        return None
    w=cmath.exp(4j*r["offset"][1])
    options=[]
    for x in range(1,isqrt(n)+1):
        y=isqrt(n-x*x)
        if x*x+y*y==n:
            options.append((abs(w-complex(x,-y)**8/n**4),x,y))
    options.sort()
    if not options:
        return None
    gap,x,y=options[0]
    if len(options)>1 and gap>=options[1][0]:
        return None
    factors=[l for l in addresses(n) if character(l,[x,y])==0]
    if prod(map(size,factors))!=n:
        return None
    return dict(factors=factors,closest=gap,next=options[1][0] if len(options)>1 else None)

def direct(key,rows,tail):
    z=sum(w*prod(character(l,p) for l in key) for p,w in rows)
    e=arb(0,tail.upper())
    return rect(z+acb(e,e))

def gas():
    val,two=source.energy(0)
    fee=source.tail(val)[0]
    rows=[]
    for m in range(1,485):
        for w in source.reps(m):
            a,b=val(w)
            rows.append(([int(w.real),int(w.imag)],(two if m==2 else a+b)*(acb(-7,-3)*arb(m).log()/2).exp()))
    f=lambda key:direct(key,rows,fee)
    out=[]
    for row in get("labels"):
        if row is None:
            out.append(None)
            continue
        key=row["factors"]
        out.append(dict(full=f(key),mirror=f([l[::-1] if l[1] else l for l in key]),
                        singles=[f([l]) for l in key] if len(key)>1 else []))
    return dict(rows=out,plain=f([]),tail=up(fee))

if __name__=="__main__":
    if sys.argv[1]=="labels":
        protect(["fit","sense"],"labels")
        record("labels",[identify(r,d) for r,d in zip(get("fit"),get("sense"),strict=True)])
    else:
        protect(["labels","odd","even"],"forecast")
        record("forecast",gas())
