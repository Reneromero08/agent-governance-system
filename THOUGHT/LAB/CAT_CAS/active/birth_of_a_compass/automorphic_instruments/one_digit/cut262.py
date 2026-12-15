"""Choose directions for a midpoint bound before reading selected times.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cut262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from itertools import combinations
from flint import arb
from sites262 import Frame
from fan262 import circle,UNIT
from double261 import bounds
from grade254 import load,check
from peel227 import need,digest,lock,mode,encoded,save

SRC = ("CUT262.md","cut262.py","sites262.py","fan262.py","fan262.json",
       "support262.json","rays262.json","double261.py")
TARGET = 62025793


def schedule(groups,mask):
    return sorted(set.union(*(g for k,g in enumerate(groups) if k>=8 or mask&(1<<k))))


def radius(widths,mask):
    # Two sides of each strip. Symmetry fixes the first sign.
    edges = []
    for i in range(8):
        if mask>>i&1:
            t = arb.pi()*i/8
            edges.append((t.cos(),t.sin(),arb(widths[i])/UNIT))
    vertices = []
    for i,j in combinations(range(len(edges)),2):
        a,b,c = edges[i]
        d,e,f = edges[j]
        det = a*e-b*d
        need(det>0,"Parallel")
        for t in (1,-1):
            x,y = (c*e-b*f*t)/det,(a*f*t-d*c)/det
            gaps = [w-abs(u*x+v*y) for k,(u,v,w) in enumerate(edges) if k!=i and k!=j]
            if any(h<0 for h in gaps):
                continue
            need(all(h>0 for h in gaps),"Degenerate vertex")
            vertices.append((x*x+y*y).sqrt())
    need(len(vertices)>=2,"Empty polygon")
    return max(v.upper() for v in vertices),2*len(vertices)


def bound(f,widths,mask):
    s,vertices = radius(widths,mask)
    b = arb(widths[8]**2+widths[9]**2).sqrt()/UNIT
    args = (f.a2,f.a3,s,b)
    _,small = circle(f.a,f.f,f.u,arb(48)/1000,*args)
    extra,big = circle(f.a,f.f,f.u,arb(1)/5,*args)
    return dict(vertices=vertices,speed=bounds(s,UNIT)[1],excess=big["excess"],
                upper=bounds(2*(s+extra),UNIT)[1],inner=small["q"],outer=big["q"])


def run():
    quote = load("rays262.json")
    check(quote["inputs"])
    fan = load("fan262.json")
    widths = fan["dual"]["axes"]
    need(len(widths)==10 and fan["summary"]["diameter"]==TARGET,"Price point")
    groups = [{j for j,y in q["dual"]} for q in quote["quotes"]]
    f = Frame()
    sweep = []
    for mask in range(256):
        if mask.bit_count()>=2:
            pool = schedule(groups,mask)
            price = bound(f,widths,mask)
            sweep.append([mask,len(pool),price["upper"]])
    accepted = [t for t in sweep if t[2]<=TARGET]
    need(len(sweep)==247,"Incomplete")
    mask,count,hi = min(accepted,key=lambda t:(t[1],t[0].bit_count(),t[0])) if accepted else sweep[-1]
    active = [k for k in range(8) if mask>>k&1]+[8,9]
    summary = dict(passed=len(accepted),mask=mask,axes=active,sites=count,
                   upper=hi,improves=bool(accepted and count<603),limit=TARGET)
    print("Design only",summary,flush=True)
    return dict(summary=summary,schedule=schedule(groups,mask),price=bound(f,widths,mask),
                uniform=bound(f,widths,255),sweep=sweep,unit=UNIT)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("cut262.json",encoded(dict(inputs=src,**run())),write)
