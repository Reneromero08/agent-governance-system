"""Rational checks of anonymous geometry, integer screening and residual implication.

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

from residual import I,unpack as pair
from itertools import permutations
from math import prod
from fractions import Fraction as F
from transfer import exclusion

def det(a,b):
    return a[0]*b[1]-a[1]*b[0]

def spans(z):
    return z.l<=0<=z.h

def clock():
    p=get("phase")
    a=list(map(pair,p["points"]))
    candidates=[]
    margins=[]
    for i,j,k in permutations(range(3)):
        d=det(a[i],a[j])
        f=det(a[j],a[k])
        need(not spans(d) and not spans(f),"zero determinant possible")
        diff=d-f
        if spans(diff):
            candidates.append(j)
        else:
            margins.append(int(min(abs(diff.l),abs(diff.h))*Z))
    match,=p["matches"]
    need(candidates==[match["middle"]]*2,"middle not forced")
    i=match["middle"]
    middle=a[i]
    endpoints=[z for j,z in enumerate(a) if j!=i]
    t=I(-2,2)
    for h,m in enumerate(middle):
        need(not spans(m),"zero component")
        num=endpoints[0][h]+endpoints[1][h]
        v=num/m if m.l>0 else (-num)/(-m)
        t=I(max(t.l,v.l),min(t.h,v.h))
    return t,min(margins)

def candidate(n):
    # cos(4 theta) = -7/25. Recurrence is rational at every order.
    a,b=F(1),F(-7,25)
    for j in range(n//4):
        a,b=b,-F(14,25)*b-a
    return 2*a

if __name__=="__main__":
    t,margin=clock()
    phase=t.sq()/4
    cases=get("../picard_raw/split")["answers"]
    rows=get("../picard_raw/floors")["rows"]
    gaps=[exclusion(rows[v["index"]],v["extra"],phase.box()) for v in cases]
    need(gaps[0]>0 and gaps[1]==0,"rational transfer failed")
    top=get("orders")["first_excluded_and_up"]
    # sqrt(2)<99/70 and pi<22/7.
    c=1-F(99,70)*(F(22,7)**2/6-1)
    lower=c*prod(F(top+j,1)/F(44,7) for j in range(-5,6,2))**2
    need(top>=8 and c>F(8,100) and lower>get("left")[1],"coarse bound")
    fit=[n for n in range(0,top,4) if t.l<=candidate(n)<=t.h]
    need(fit==get("orders")["compatible"],"survivors")
    alias=get("cross")["trace_alias"]
    need(alias>=top and t.l<=candidate(alias)<=t.h,"trace rival")
    out=dict(margin=margin,trace=t.box(),phase=phase.box(),gaps=gaps,ceiling_floor=int(lower),fit=fit)
    print(out)
    record("audit",out)
