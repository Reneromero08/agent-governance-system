"""Unseal labels, check square-based registration and new spatial directions.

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
from itertools import chain


def chart(path):
    s=load(path)
    return {(a,b):R(l).union(R(h))/s["scale"] for a,b,l,h in s["rows"]}


def reference(i):
    odd,even=[chart(j) for j in (("../picard_transport/odd","../picard_pair/even")
                               if i==0 else ("../picard_registration/odd","../picard_registration/even"))]
    d=((1+even[4,3]-even[5,0])/2).sqrt()
    need(d>0 and odd[2,1]==1,"normalization")
    for x,y in [(2,1),(3,2),(4,1),(5,2),(6,1)]:
        p=x*x+y*y
        for sign in [1,-1]:
            c=even[x,y]+sign*d*odd[x,y]
            w=C(x,-sign*y)**4/p**2
            a=-c*w/R(p).sqrt()
            b=w*w/p
            need(abs(c)<2 and abs(a)<2 and abs(b)<1,"in domain")
            yield p,a,b


def score():
    key=load("key")
    blind=load("blind")
    test=load("test")
    forecast=load("forecast")
    dual=load("dual")
    table=[]
    for group in range(2):
        for j,truth in enumerate(chain([None],reference(group))):
            raw=11*group+j
            i=key.index(raw)
            m,sh=forecast[i]
            u,v=dual[i]
            observed=list(map(measure,test[raw]))
            need(all(z!=FULL for z in observed),"undefined test")
            if truth is None:
                need(m["intact"] and sh["intact"] and u is None and v is None,"intact")
                need(all(intersects(z,[0,0]) for z in observed),"full reference")
                continue
            q,a,b=truth
            need(not m["intact"] and not sh["intact"],"false intact")
            need(q in m["integers"] and str(q) in m["direct"] and str(q) not in u,"lost truth")
            c=m["direct"][str(q)]
            need(all(R(w).overlaps(z) for w,z in zip(c["box"],(a.real,a.imag,b.real,b.imag),strict=True)),"square")
            def test_box(d):
                pred=list(map(project,d["predicted"]))
                return [x[1] if intersects(x,y) else -1 for x,y in zip(pred,observed,strict=True)]
            radii=test_box(c)
            need(min(radii)>=0,"holdout mismatch")
            wrong=[int(n) for n,d in m["direct"].items() if int(n)!=q and min(test_box(d))>=0]
            energy=0
            for k,z in enumerate(blind[i]):
                t=R(14*k-105)/20
                x=C(0,-t*R(q).log()/2).exp()
                h=1+x*(a+b*x)
                d=C(0,-R.pi()*z[0]/U).exp()
                need(not abs((d*h).imag)>R.pi()*z[1]/U*abs(h),"line inconsistency")
                energy+=z[1]
            cells=sum(r-l for l,r in m["cover"])
            table.append(dict(group=group*6,row=i,q=q,orientation=j%2,usable=m["usable"],
                avg_width=energy/(8*U),cover=m["integers"],size=cells,visits=m["visits"],
                pieces=len(m["cover"]),direct=list(map(int,m["direct"])),radii=radii,
                wrong_survivors=wrong,dual=len(u),control_dual=len(v),control_visits=sh["visits"],
                control_cover=sh["integers"],control_direct=list(map(int,sh["direct"]))))
    return table


if __name__=="__main__":
    data=score()
    for rows in (data[:10],data[10:],data):
        print("n",len(rows),"single",*[sum(len(r[k])==1 for r in rows) for k in ["cover","direct"]],
              "control empty",*[sum(not r[k] for r in rows) for k in ["control_cover","control_direct"]],
              "dual",sum(r["dual"] for r in rows),sum(r["dual"]==62 for r in rows),
              "visits",sum(r["visits"]+r["control_visits"] for r in rows),
              "worst",max(max(r["radii"]) for r in rows)/U,
              "wrong held",sum(len(r["wrong_survivors"]) for r in rows))
    save("grade",data)
