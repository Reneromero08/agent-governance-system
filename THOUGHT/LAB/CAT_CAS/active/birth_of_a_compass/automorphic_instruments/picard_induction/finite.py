"""Analytic shell estimates for a finite determination test and an odd-sector check.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion
"""
from common import *
from recover import radial
def shell(j,y):
    a=arb(4)/5
    t=2*pi*y*a.sin()
    first=(2*j+3)**2*2*(j+1)*y*(65*a-j*t).exp()*(pi/(2*j*t)).sqrt()
    ratio=(arb(j+2)/(j+1))**3*(-t).exp()
    need(ratio<1,"series")
    return first/(1-ratio)
def bound():
    v=[radial(arb(r))(arb(70)) for r in get("centers")]
    need(min(x.lower() for x in v)>arb(1)/20,"normalizer")
    a=arb(1)/50
    t=2*pi*a.sin()
    low=(65*a).exp()*(pi/2).sqrt()/t/(2*arb(1).exp()).sqrt()
    need(low<16,"low bound")
    high=shell(22,1/arb(2).sqrt())
    cusp=shell(1,26)
    need(high<arb(1)/100 and cusp<arb(1)/100,"contraction")
    ans=[]
    for q in masks:
        j=27*q*26
        small=shell(j,arb(1)/(27*q))
        need(small<arb("1e-7"),"low height")
        ans.append([q,j,up(small)])
    return dict(at70=list(map(box,v)),high=up(high),cusp=up(cusp),small=ans)
def odd():
    data=[]
    for n in (5,13,17):
        for row in get("test"+str(n)):
            if row["p"][0]<row["p"][1]:
                continue
            v=unpack(row["W2"])-2*unpack(row["W"])*unpack(row["C"])
            need(v.contains(0),"odd defect")
            data.append([row["center"],n,box(v)])
    print("odd",sum(max(-x,y)<3*Z//100 for i,n,(x,y) in data),len(data))
    return data
if __name__=="__main__":
    b=bound()
    print(b)
    record("finite",dict(bounds=b,odd=odd()))
