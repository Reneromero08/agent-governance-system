"""Post-seal independent integer obstruction. Approximate proposals, exact interval checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_compass").resolve()))
from core import *
from random import Random
import numpy as np
from functools import lru_cache


@lru_cache(None)
def nodes(q):
    r=R(q).log()
    return [C(0,(15-2*j)*r*7/40).exp() for j in range(16)]


def witness(row,q):
    z=nodes(q)
    usable=[(j,a,h) for j,(a,h) in enumerate(row) if 2*h<U]
    d=[C(0,-a*R.pi()/U).exp() for j,a,h in usable]
    x=[z[j]*v for v,(j,a,h) in zip(d,usable,strict=True)]
    y=[z[j]*v for v,(j,a,h) in zip(x,usable,strict=True)]
    e=[R.pi()*h/U for j,a,h in usable]
    m=np.array([[float(a.imag),float(a.real),float(b.imag),float(b.real)]
                for a,b in zip(x,y,strict=True)])
    b=np.array([float(v.imag) for v in d])
    w=1/(np.array(list(map(float,e)))+1e-12)
    u=np.linalg.lstsq(m*w[:,None],b*w,rcond=None)[0]
    lam=w*w*(b-m@u)
    if np.max(np.abs(lam))==0:
        return None
    r=[int(round(v)) for v in (2**40/np.max(np.abs(lam)))*lam]
    def dot(t):
        return sum(v*h for v,h in zip(t,r,strict=True))
    lhs=abs(dot(d).imag)
    bound=2*abs(dot(x))+abs(dot(y))+4*sum(abs(h)*v for h,v in zip(r,e,strict=True))
    if lhs>bound:
        return r
    return None


if __name__=="__main__":
    guard(["blind"],"dual")
    out=[]
    for row in load("blind"):
        control=row[:]
        Random(20261222).shuffle(control)
        result=[]
        for s in (row,control):
            if all(intersects(d,[0,0]) for d in s):
                result.append(None)
                continue
            result.append({str(q):w for q in range(2,65) if (w:=witness(s,q)) is not None})
        out.append(result)
    save("dual",out)
    print("independent integer witnesses",sum(len(t or {}) for x in out for t in x))
