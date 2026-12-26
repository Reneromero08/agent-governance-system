"""Prove membership or exclusion directly from the rational witness and Arb endpoints.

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
from check import project
from random import Random
from collections import Counter


def local(r,q,j):
    z=C(0,-R(q).log()*(2*j-15)*7/40).exp()
    return 1+z*(r[0]+z*r[1])


def polys(v):
    u,w,x,y=v
    return C(u,w),C(x,y)


def equations(row):
    for j,(m,h) in enumerate(row):
        if 2*h>=U:
            continue
        if m>U//2:
            m-=U
        need(2*(abs(m)+h)<U,"sector")
        for sign in (-1,1):
            angle=R.pi()*(m+sign*h)/U
            yield j,C(sign*angle.cos(),-sign*angle.sin())


def judge(i,s,q,proposal,row,box,observed):
    if proposal is None:
        return dict(status="unresolved")
    vals,dual=[[R(x)/10**13 for x in a] for a in proposal]
    A,B=polys(vals)
    domain=polys(list(map(R,box)))
    eq=list(equations(row))
    if (abs(A)+abs(B)<1 and abs(B)>0 and
            all((d*local((A,B),q,j)).imag<0 for j,d in eq)):
        missed=[]
        if not s:
            for n,t in enumerate(("-7.11","6.12","9.43")):
                x=C(0,-R(t)*R(q).log()/2).exp()
                y=1+x*(A+B*x)
                z=project([y.real.str(45,more=True),y.imag.str(45,more=True)])
                if not intersects(z,measure(observed[n])):
                    missed.append(n)
        return dict(status="witness",missed=missed)
    if abs(domain[0])+abs(domain[1])<1 and all(u>=0 for u in dual):
        const=a=b=C(0)
        for (j,d),u in zip(eq,dual,strict=True):
            z=C(0,R(q).log()*(15-2*j)*7/40).exp()
            const+=d*u
            a+=d*u*z
            b+=d*u*z*z
        if (const+a*domain[0]+b*domain[1]).imag>0:
            return dict(status="excluded")
    return dict(status="unresolved")


if __name__=="__main__":
    data=load("proposals")
    table=load("grade")
    train=load("blind")
    fits=load("forecast")
    test=load("test")
    key=load("key")
    out=[]
    targets=[(r["row"],s,int(q)) for r in table for s in (0,1)
             for q in fits[r["row"]][s]["direct"] if s or int(q)!=r["q"]]
    need(targets==[(i,s,q) for i,s,q,_ in data],"roster")
    for i,s,q,p in data:
        y=train[i][:]
        if s:
            Random(20261222).shuffle(y)
        result=judge(i,s,q,p,y,fits[i][s]["direct"][str(q)]["box"],test[key[i]])
        prime=all(q%d for d in range(2,isqrt(q)+1))
        out.append(dict(row=i,control=s,q=q,prime=prime,**result))
    for s in (0,1):
        for i in sorted({a["row"] for a in out if a["control"]==s}):
            z=[a for a in out if a["row"]==i and a["control"]==s]
            print(s,i,Counter(a["status"] for a in z),[(a["q"],a["missed"]) for a in z if a["status"]=="witness"])
    save("rivals",out)
