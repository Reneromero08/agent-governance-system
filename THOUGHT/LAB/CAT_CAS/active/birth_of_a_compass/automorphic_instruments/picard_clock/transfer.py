"""Propagate the measured continuous phase with rational endpoints.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *

import read,split,residual as r
from fractions import Fraction as F

def exclusion(row,extra,phase):
    I=r.I
    u=I(*[F(x,Z) for x in phase])
    need(0<u.l<=u.h<1,"degenerate phase")
    s=1-u
    g,P,Q,base,cross,D=r.residual(row,extra)
    eps=F(3,100)
    q0=F(155,100)
    domains=[]
    if Q.l<=q0:
        domains.append((P,I(Q.l,min(q0,Q.h))))
    if Q.h>q0:
        high=P.h
        if base[1].h<q0:
            cap=(max(abs(cross.l),abs(cross.h))+eps/2)**2/(q0-base[1].h)
            high=min(high,base[0].h+cap)
        if high>=P.l:
            domains.append((I(P.l,high),I(max(q0,Q.l),Q.h)))
    alpha=1-I(1)/(4*u)
    beta=I(1)/(4*s)-1
    drift=I(min(0,alpha.l,beta.l)*eps,max(0,alpha.h,beta.h)*eps)
    gaps=[]
    for p,q in domains:
        err=alpha*p+beta*q+2*(s-u)+drift-D
        gaps.append(max(F(0),err.l,-err.h))
    need(domains,"empty refinement")
    return int(min(gaps)*Z//1)

def apply(data,phase):
    u=unpack(phase)
    w=read.window()
    rad=arb(data["radius"])/Z
    rows=[]
    for values in data["values"]:
        read.targets=targets
        read.leakage=original
        old=read.analyze(values,rad,w)
        b=unrect(old["shells"][-1])
        out=dict(first=rect(b),triple=rect(acb((4*u-3)*b.real,(4*u-1)*b.imag)),floor=old["floor"])
        if old["floor"]==3:
            extra=list(map(rect,split.enclose(values,rad,w)))
            out.update(gap=exclusion(old,extra,phase),extra=extra)
            if out["gap"]>0:
                out["floor"]=4
        rows.append(out)
    return rows

original=read.leakage
if __name__=="__main__":
    protect(["phase","../picard_raw/gas"],"forecast")
    matches=get("phase")["matches"]
    out=[apply(get("../picard_raw/gas"),entry["phase"]) for entry in matches]
    record("forecast",out)
    print("floors",[[[y["floor"],y.get("gap")] for y in x] for x in out])
