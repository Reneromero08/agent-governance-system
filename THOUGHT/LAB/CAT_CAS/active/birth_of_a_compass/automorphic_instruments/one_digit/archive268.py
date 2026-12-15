"""Replay reflection and angular inversion on sealed finite data only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify268.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels
OFF-FRAME: tests compatibility without identifying a physical state
"""
from collections import Counter
from fractions import Fraction as F
from math import isqrt
from flint import ctx, arb

from grade254 import load,check
from sample242 import seeds
from posterior260 import lift,NS,Z,X
from invert268 import k,amplitude,up,down,UNIT
from peel227 import need,mode,encoded,save


def mirror():
    grades=load("grade261.json")
    check(grades["inputs"])
    e,u=grades["uncertainty"],grades["reference_unit"]
    need(e==100 and u==10**12 and not grades["summary"]["problems"],"Root audit")
    def inside(x,y,r):
        return u//2+r<x<6*u-r and 435*u//1000+r<y<12615*u//1000-r
    def squared(p,q):
        return sum((x-y)**2 for x,y in zip(p,q,strict=True))
    tally=Counter()
    closest=None
    for row in grades["rows"]:
        pts=[z["reference"] for z in row["points"]]
        need(len(pts)==row["rectangle"]["count"]==-row["rectangle"]["reverse"]
             and not row["mistakes"],"Complete")
        for i,p in enumerate(pts):
            need(inside(*p,e) and all(squared(p,q)>4*e**2 for q in pts[:i]),"Disjoint")
            image=[2*u-p[0],p[1]]
            if not inside(*image,e):
                need(image[0]+e<u//2,"Straddles")
                tally["outside"]+=1
                continue
            d=min(squared(image,q) for q in pts)
            if d>4*e**2:
                tally["absent"]+=1
                case=(isqrt(d)-2*e,row["id"],p)
                closest=min(closest,case) if closest else case
            else:
                tally["possible"]+=1
        tally["levels_with_miss"]+=int(any(inside(2*u-x,y,e) and
            all(squared([2*u-x,y],q)>4*e**2 for q in pts) for x,y in pts))
    g=load("worlds261.json")
    check(g["inputs"])
    t=load("cluster261.json")
    a=t["first"]["moments"]
    disks=a["arms"]["packed"]+a["groups"]+t["second"]["extended"]
    need(all(z["outer"]["count"]==7 and z["group"]["count"]==2 for z in g["worlds"])
         and sum(z["count"] for z in disks)==7,"Controls")
    counts=[]
    for cx in (750000,1250000):
        hits=0
        for j,z in enumerate(disks):
            c,r=z["center"],z["radius"]
            need(inside(c[0]*10**6,c[1]*10**6,r*10**6) and
                 all(squared(c,q["center"])>(r+q["radius"])**2 for q in disks[:j]),"Disks")
            d=squared(c,[cx,10**7])
            if r<200000 and d<(200000-r)**2:
                hits+=z["count"]
            else:
                need(d>(200000+r)**2,"Touching")
        counts.append(hits)
    return dict(absent=tally["absent"],possible=tally["possible"],outside=tally["outside"],
                affected=tally["levels_with_miss"],clearance=closest,unit=u,controls=counts)


def compare():
    post,ref=load("posterior260.json"),load("truth260.json")
    check(post["inputs"])
    check(ref["inputs"])
    levels=list(map(F,seeds()))
    need(post["grid"]==X and len(levels)==76 and min(levels)>28 and max(levels)<51,"Seeds")
    ctx.prec,ctx.threads=224,1
    norms=[5]+list(NS)
    weights={m:amplitude(m,F(1))*(arb(m)/5)**3*(arb(m)/5).sqrt() for m in norms}
    models={}
    for a,b in zip(post["rows"],ref["rows"],strict=True):
        need(a["input"]==b["input"] and b["id"] not in models,"Packet key")
        models[b["id"]]=[weights[m]*v/Z for m,v in zip(norms,[Z]+lift(a["x"]),strict=True)]
    need(sorted(models)==list(range(76)),"Coverage")
    rows=[]
    for j,r in enumerate(levels):
        basis=[k(m,F(1),r) for m in norms]
        def measure(index):
            terms=[v*w for v,w in zip(models[index],basis,strict=True)]
            mass=sum(map(abs,terms))
            need(mass>0,"Mass")
            ratio=abs(sum(terms))/mass
            return [max(0,down(ratio*UNIT)),up(ratio*UNIT)]
        rows.append(dict(id=j,r=str(r),matched=measure(j),shifted=measure((j+1)%76)))
    def stats(key):
        a=[row[key] for row in rows]
        lo=sorted(v[0] for v in a)
        hi=sorted(v[1] for v in a)
        return dict(pass_count=sum(z<UNIT//10000 for z in hi),
                    fail_count=sum(z>=UNIT//10000 for z in lo),
                    median=[(lo[37]+lo[38])//2,(hi[37]+hi[38]+1)//2],
                    min=lo[0],max=hi[-1])
    return dict(unit=UNIT,rows=rows,matched=stats("matched"),shifted=stats("shifted"))


if __name__=="__main__":
    data=dict(mirror=mirror(),diagnostic=compare())
    print(data["mirror"],data["diagnostic"]["matched"],data["diagnostic"]["shifted"])
    save("archive268.json",encoded(data),mode())
