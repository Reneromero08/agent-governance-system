"""Certify ten minimax prices with free gain and select times before reading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh opt263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import arb,arb_mat
from sites262 import Frame,HIGH
from double261 import N,E,SCALE,ball,bounds
from offer262 import C
from gain263 import D
from cut262 import bound,schedule,TARGET,UNIT
from grade254 import load,check
from peel227 import need,lock,digest,mode,save,encoded

SRC = ("opt263.py","GAIN263.md","gain263.py","gain263.json","sites262.py","double261.py",
       "fan262.py","offer262.py","cut262.json","cut262.py","grade254.py","peel227.py")


def active(f,bank,t,k):
    n = len(f.ps)+1
    support = [j for j,v in t["rows"]]
    need(not t["boxes"] and n==len(set(support))==len(support),"Non-sensor basis")
    B = arb_mat([bank[j] for j in support])
    inv = B.inv()
    signs = arb_mat([[1 if y>0 else -1] for j,y in t["rows"]])
    c = arb_mat([[v] for v in f.price(k)]+[[0]])
    primal = inv*signs
    dual = inv.transpose()*c
    need((B*primal).contains(signs) and (B.transpose()*dual).contains(c),"Equality")
    margin = min((v*y).lower() for v,y in zip(signs.entries(),dual.entries(),strict=True))
    box = 1-max(abs(v).upper() for v in primal.entries()[:-1])
    value = (dual.transpose()*signs)[0,0]
    need(margin>0 and box>0 and (c.transpose()*primal)[0,0].overlaps(value),"Sign or box")
    # Include the free coordinate in the step size, never in the box.
    cost = max(sum(abs(inv[i,j]) for i in range(n)).upper() for j in range(n))*100/99
    return primal.entries(),set(support),margin,box,value,cost


def minimax(f,bank,ids,quotes):
    tests = [active(f,bank,q,k) for k,q in enumerate(quotes)]
    mat = arb_mat([p[0] for p in tests]).transpose()
    gaps = [arb(1) for _ in tests]
    for off in range(0,len(ids),128):
        rows = ids[off:off+128]
        vals = arb_mat([bank[j] if j in bank else f.row(j)+[1] for j in rows])*mat
        for k,p in enumerate(tests):
            gaps[k] = min([gaps[k]]+[(1-abs(vals[i,k])).lower()
                                     for i,j in enumerate(rows) if j not in p[1]])
    certs = []
    for k,(_,s,margin,box,value,cost) in enumerate(tests):
        step = min(gaps[k],box)/(2*cost)
        record = dict(optimum=bounds(value,HIGH),box=bounds(box,HIGH)[0],
                      slack=bounds(gaps[k],HIGH)[0],smallest=bounds(margin,HIGH)[0],
                      movement=bounds(cost,HIGH)[1],step=bounds(step,HIGH)[0],
                      deletion=bounds(step*margin,HIGH)[0])
        need(min(record["deletion"],record["step"],record["slack"],record["box"],
                 record["smallest"])>0,"Deletion proof")
        certs.append(record)
    return dict(required=len(bank),deletions=sum(len(v[1]) for v in tests),
                minimum=min(r["deletion"] for r in certs),axes=certs,unit=HIGH)


def caps(f,bank,quotes):
    t = len(f.ps)*E*100/99
    need(0<t<1,"Log radius")
    tail = t*t/(2*(1-t))
    scale = 1+(F(1,2*SCALE)+tail)/E
    rows = []
    for k,t in enumerate(quotes):
        need(sum(y for j,y in t["rows"])==0,"Free gain")
        length = sum(abs(y) for j,y in t["rows"])
        v = [a-sum(bank[j][i]*y for j,y in t["rows"])/D for i,a in enumerate(f.price(k))]
        error = sum(abs(x) for x in v)
        width = (error+ball(scale*F(length,D)))*C*ball(E)
        rows.append(dict(mass=length,residual=bounds(error,HIGH)[1],width=bounds(width,UNIT)[1]))
    return dict(rows=rows,noise=str(scale),residual_unit=HIGH,mass_unit=D)


def choose(f,q,prices):
    widths = [p["width"] for p in prices["rows"]]
    groups = [{j for j,y in t["rows"]} for t in q]
    data = []
    for mask in range(256):
        if mask.bit_count()>=2:
            r = bound(f,widths,mask)
            data.append([mask,len(schedule(groups,mask)),r["upper"]])
    passed = [r for r in data if r[2]<=TARGET]
    def pick(t):
        return t[1],t[0].bit_count(),t[0]
    mask,n,hi = min(passed,key=pick) if passed else min(data,key=lambda t:(t[2],*pick(t)))
    axes = [k for k in range(8) if mask>>k&1]+[8,9]
    summary = dict(axes=axes,sites=n,upper=hi,passed=len(passed),mask=mask)
    return dict(summary=summary,schedule=schedule(groups,mask),sweep=data,
                price=bound(f,widths,mask),all_axes=bound(f,widths,255))


def run():
    data = load("gain263.json")
    check(data["inputs"])
    f = Frame()
    need(data["unit"]==D and data["primes"]==f.ps and len(f.ps)==139,"Model")
    result = []
    for a,ids in zip(data["arms"],(load("cut262.json")["schedule"],list(range(N))),strict=True):
        q = a["quotes"]
        bank = {j:f.row(j)+[1] for j in sorted({j for t in q for j,y in t["rows"]})}
        need(len(ids)==a["count"] and len(q)==10 and set(bank)<=set(ids),"Times")
        price = caps(f,bank,q)
        choice = choose(f,q,price)
        print("Design",len(ids),choice["summary"],flush=True)
        opt = minimax(f,bank,ids,q)
        print("Exact",opt["required"],opt["minimum"],flush=True)
        result.append(dict(grid=len(ids),optima=opt,linear=price,**choice))
    return dict(arms=result,unit=UNIT,target=TARGET)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("opt263.json",encoded(dict(inputs=src,**run())),write)
