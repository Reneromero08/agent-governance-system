"""Cross-check the common column directly and all 184 midpoints by residues.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh exact266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import arb,acb
from grade254 import check,load
from pick263 import moment,DEN,UNIT
from coherent262 import distance
from sites262 import Frame
from double261 import H,E,X,Y,SCALE,ball,bounds
from grade261 import RADIUS
from prices264 import TARGET
from peel227 import encoded,digest,lock,mode,save,need
from theory194 import proof

SRC = tuple("""
exact266.py same266.json path266.json shared266.json call266.json
CompassOmit.lean CompassMixed.lean call266.py pick266.py pick266.json
pick263.py sites262.py grade261.py grade254.py angle264.py double261.py
coherent262.py prices264.py offer262.py peel227.py theory194.py
""".split())


def verify():
    p,q,w,r = [load(k+"266.json") for k in ("same","path","shared","call")]
    for record in (p,q,r):
        check(record["inputs"])
    need(p["unit"]==DEN==UNIT==10**12,"Precision")
    ids = r["ids"]
    need(len(ids)==92 and sorted(set(ids))==ids==p["ids"]==load("pick266.json")["ids"],
         "Identical dictionary")
    need([q["transcript"]]==w["columns"] and len(r["answers"])==1,"Same tape")
    ticks = q["transcript"]
    need(len(ticks)==len(ids) and all(type(v)==int and -2**62<=v<2**62 for v in ticks),"Wire")
    answer = r["answers"][0]
    need(answer["key"]==digest(encoded(ticks)),"Binding")
    f = Frame()
    # Reconstruct directly at s_j from the coefficients at the
    # double zero. Do not use the sensor routine or its phases.
    prepared = []
    for j,k in zip(ids,ticks,strict=True):
        z = acb(ball(7-X),ball(j*H-Y))
        e = {u:(-z*v).exp() for u,v in f.f.items()}
        a = sum(v*e[u] for u,v in f.a.items())
        b = [f.u[u]*e[u]*ball(E)/DEN for u in f.ps]
        prepared.append((a,b,arb(k)/SCALE))

    def certify(v,g,skip=None):
        need(len(v)==139 and all(type(x)==int and abs(x)<=DEN for x in v)
             and type(g)==int,"Parameter")
        gain = 1+ball(E*F(g,DEN))
        cost = []
        for j,(a,b,y) in zip(ids,prepared,strict=True):
            u = a+sum(t*x for t,x in zip(b,v,strict=True))
            delta = abs(abs(u).log()+gain-y)
            if j!=skip:
                need(delta<ball(E),"Outside noise")
                cost.append(bounds(delta,10**24)[1])
            else:
                need(delta>ball(E),"Hidden worlds still indistinct")
        return moment(f,v),max(cost)

    central,peak = certify(p["selected"]["shift"],0)
    delivered = None
    upper = r["certificate"]["summary"]["joint"]
    if answer["ok"]:
        code = answer["code"]
        xy = [int(code[j:j+40],2)-2**39 for j in (1,41)]
        need(code[0]=="1" and xy==answer["offset"],"Reply")
        delivered = distance(xy,central)+3
        need(delivered<=answer["bound"]==upper+2<=TARGET,"Surrogate error")
    else:
        need(answer["code"]=="0"*81,"Abstention")
    rows = []
    for j,item,record in zip(ids,p["selected"]["pairs"],q["rows"],strict=True):
        need(j==item["omit"]==record["omit"],"Omission")
        points = []
        for side,roots in zip(item["sides"],record["roots"],strict=True):
            m,cost = certify(side[:-1],side[-1],j)
            peak = max(cost,peak)
            need(len(roots)==2,"Root count")
            d = [sum(y)-2*int(base*UNIT) for y,base in zip(zip(*roots,strict=True),(X,Y),strict=True)]
            need(distance([2*i for i in m],d)<=2*(RADIUS+2),"Series and disks disagree")
            points.append(m)
        lo = distance(*points)-4
        need(lo>TARGET,"Unforced site")
        rows.append(dict(index=j,lower=lo,offsets=points))
    lowest = min(rows,key=lambda z:z["lower"])
    summary = dict(count=len(ids),forced=len(rows),upper=upper,lower=lowest["lower"],
                   critical=lowest["index"],peak=peak,bits=r["bits"],delivered=delivered,
                   visits=r["visits"],sensor=63*len(ids),depth=27*len(ids))
    print("Independent series",summary,flush=True)
    return dict(summary=summary,control=central,checks=rows,
                proof=proof("CompassOmit",("hit","adaptive","fixed")))


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("exact266.json",encoded(dict(inputs=src,**verify())),write)
