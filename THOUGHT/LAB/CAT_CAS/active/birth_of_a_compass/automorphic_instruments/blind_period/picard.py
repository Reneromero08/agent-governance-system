"""Interval predictions for the first occupied Picard window. No anonymous samples.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from interface import *
from itertools import combinations

COORD=[(2,1),(3,2),(4,1),(5,2)]
QG=[a*a+b*b for a,b in COORD]


def interval(row,scale):
    return R(row[0]).union(R(row[1]))/scale


def get(source,a,b):
    [row]=[u for u in source["rows"] if u[:2]==[a,b]]
    return interval(row[2:],source["scale"])


def geometry(shift,events):
    half=[2*R.pi()/R(q).log() for q in QG]
    heights=[R(shift)+sum(t*(1 if m&(1<<i) else -1) for i,t in enumerate(half)) for m in range(16)]
    gaps=[]
    for t in heights:
        need(abs(t)<12,"window")
        for row in events["events"]:
            if row["kind"] in ("plus","minus"):
                gaps.append(abs(abs(t)-interval([row["lo"],row["hi"]],events["divisor"])))
    return heights,float(min(x.lower() for x in gaps))


def face(t,i,c,z):
    q=QG[i]
    a=C(1)
    for m,height in enumerate(t):
        if m&(1<<i):
            continue
        x=z*(-C(1,height)*R(q).log()/2).exp()
        v=1-c*x+x*x
        need(not v.contains(0),"local pole")
        a*=v if m.bit_count()%2==0 else v.conjugate()
    return a/a.conjugate()


def certify(shift):
    ev=load("../picard_pair/events")
    t,margin=geometry(shift,ev)
    odd=load("../picard_transport/odd")
    even=load("../picard_pair/even")
    transport=load("../picard_transport/transport")
    d=interval(transport["local"]["squared"],transport["scale"]).sqrt()
    out=[]
    for i,(a,b) in enumerate(COORD):
        z=C(a,-b)**4/(a*a+b*b)**2
        u,v=get(even,a,b),d*get(odd,a,b)
        c,h=u+v,u-v
        need(abs(c)<2 and abs(h)<2,"unit roots")
        left=face(t,i,c,z)
        right=face(t,i,h,z.conjugate())
        flip=face(t,i,c,z.conjugate())
        vals=[C(1),left,right,left*right]
        gaps=[float(abs(x-y).lower()) for x,y in combinations(vals,2)]
        out.append(dict(q=QG[i],minimum=min(gaps),flip=float(abs(left-flip).lower()),
                        values=list(map(envelope,vals))))
    return dict(shift=shift,site_margin=margin,rows=out,
                certified=256 if margin>0 and all(r["minimum"]>0 for r in out) else None)


if __name__=="__main__":
    rows=[certify(s) for s in ("0",".375")]
    for r in rows:
        print(r["shift"],r["site_margin"],r["certified"],[(x["q"],x["minimum"],x["flip"]) for x in r["rows"]])
    save("window",rows)
