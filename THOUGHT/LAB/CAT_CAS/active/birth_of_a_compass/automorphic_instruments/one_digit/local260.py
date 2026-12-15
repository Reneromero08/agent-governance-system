"""Use local real parts on the remaining ungraded boundaries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh local260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from fractions import Fraction as F
from flint import arb,acb_poly
from contour260 import (VERTICES,A,X0,Y0,point,turn,distance,nearest,
                        high,series,PRICE,ball)
from grade254 import load
from observer258 import NS
from peel227 import lock,need,digest,save,mode,encoded

SRC = ("LOCALPLAN260.md","local260.py","tight260.json","tight260.py","contour260.py",
       "posterior260.json","contour260.json","observer258.py")


def retry(p,r):
    cache = {}
    def read(z):
        if z not in cache:
            x,y = z
            a = p(point(x-X0,y-Y0))
            cache[z] = nearest(a.real*PRICE),nearest(a.imag*PRICE)
        return cache[z]
    parts = 16
    total = 0
    hits = []
    for a,b in zip(VERTICES,VERTICES[1:]+VERTICES[:1],strict=True):
        dx,dy = (b[0]-a[0])/parts,(b[1]-a[1])/parts
        h = ball(abs(dx)+abs(dy))
        for j in range(parts):
            x,y = a[0]+j*dx,a[1]+j*dy
            mid = point(x+dx/2-X0,y+dy/2-Y0)
            local = p(acb_poly([mid,1]))
            m = arb(0)
            for v in reversed(local.derivative().derivative().coeffs()):
                m = m*h/2+abs(v)
            for k in range(13):
                n = 1<<k
                tick = high(m*h*h*PRICE/(8*n*n))+2
                changes = 0
                reserve = None
                for i in range(n):
                    u,v = (x+i*dx/n,y+i*dy/n),(x+(i+1)*dx/n,y+(i+1)*dy/n)
                    sigma = min(u[0],v[0])
                    local_r = high(r*arb(2)**ball((A-sigma)/2)) if sigma>A else r
                    margin = distance(read(u),read(v))-tick-local_r
                    if margin<=0:
                        break
                    changes += turn(read(u),read(v))
                    reserve = margin if reserve is None else min(reserve,margin)
                else:
                    total += changes
                    hits.append((reserve,n))
                    break
            else:
                return dict(count=None,reason="mesh_limit",vertices=len(cache))
    need(len(hits)==4*parts and total>=0,"Oriented loop")
    return dict(count=total,vertices=len(cache),panels=len(hits),
                margin=min(a for a,b in hits),leaves=sum(b for a,b in hits))


def run():
    previous = load("tight260.json")["rows"]
    records = load("posterior260.json")["rows"]
    need(min(NS)==10 and len(records)==len(previous)==76,"Ratio and size")
    ids = [i for i,row in enumerate(previous) if row["rectangle"]["count"] is None]
    polys = series([records[i] for i in ids])
    result = []
    for i,p in zip(ids,polys,strict=True):
        need(previous[i]["input"]==records[i]["input"],"Packet")
        result.append(dict(index=i,input=records[i]["input"],
                           rectangle=retry(p,previous[i]["radius"])))
    print(result)
    return dict(unit=PRICE,rows=result)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("local260.json",encoded(dict(inputs=src,**run())),write)
