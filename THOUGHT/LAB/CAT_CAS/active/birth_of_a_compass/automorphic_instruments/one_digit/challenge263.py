"""Decode the purchased support and oppose it with two waves on each original grid.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh challenge263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
import numpy as np
from flint import arb
from sites262 import Frame
from double261 import ball,bounds,cache,E,N,SCALE
from offer262 import C
from gain263 import D
from opt263 import TARGET,UNIT
from cut262 import bound
from grade254 import load,check
from coherent262 import RADIUS,distance,locate
from peel227 import need,save,encoded,lock,digest,mode

SRC = ("challenge263.py","opt263.py","opt263.json","GAIN263.md","gain263.json","gain263.py",
       "sites262.py","double261.py","double261.json","offer262.py","cut262.py","cut262.json",
       "fan262.py","scout262.json","centroid262.json","coherent262.py","grade261.py",
       "grade260.py","worlds261.py","grade254.py","peel227.py")
ERR = 10**24


def stream(bits):
    s = len(bits)
    packed = int(bits+"0"*(-s%8),2).to_bytes((s+7)//8,"big")
    recovered = "".join(f"{u:08b}" for u in packed)[:s]
    need(recovered==bits,"Packing")
    return recovered,dict(bits=s,stored=len(packed)*8,sha256=digest(packed))


def packet(choice,quotes):
    # The selection and the certificate do not carry any other observations.
    ids = choice["schedule"]
    axes = choice["summary"]["axes"]
    n = len(ids)
    rank = {j:i for i,j in enumerate(ids)}
    mask = choice["summary"]["mask"]
    need(0<n<512 and len(set(ids))==n and min(ids)>=0 and max(ids)<N,"Schedule")
    a,s = stream(f"{n:09b}{mask:08b}"+"".join(f"{j:014b}" for j in ids))
    pool = [int(a[b:b+14],2) for b in range(17,len(a),14)]
    indices = [j for j in range(8) if int(a[9:17],2)>>j&1]+[8,9]
    need(int(a[:9],2)==n and pool==ids and axes==indices,"Header")
    def signed(x,k):
        need(0<=x+2**(k-1)<2**k,"Price range")
        return format(x+2**(k-1),f"0{k}b")
    with cache().open("rb") as src:
        def read(j):
            src.seek(8*j)
            z = src.read(8)
            need(len(z)==8,"Short tape")
            return int.from_bytes(z,"little",signed=True)
        b,o = stream("".join(signed(read(j),63) for j in pool))
    y = {j:int(b[63*i:63*i+63],2)-2**62 for i,j in enumerate(pool)}
    pairs = [(j,h) for k in indices for j,h in quotes[k]["rows"]]
    c,p = stream("".join(f"{rank[j]:09b}"+signed(h,41) for j,h in pairs))
    blocks = [(pool[int(c[i:i+9],2)],int(c[i+9:i+50],2)-2**40) for i in range(0,len(c),50)]
    need(blocks==pairs and len(pairs)==140*len(indices),"Prices")
    rows = {k:blocks[i*140:i*140+140] for i,k in enumerate(indices)}
    bill = dict(schedule=s,readings=o,certificate=p,sites=n,depth=27*n,
                stored=sum(t["stored"] for t in (s,o,p)))
    return y,rows,bill


def replay(y,rows):
    # Standalone nominal verifier. Recompute every selected derivative
    # and all projections. Also give a larger arbitrary-data diameter.
    f = Frame()
    t = E*len(f.ps)*100/99
    scale = 1+(t*t/(2*(1-t))+F(1,2*SCALE))/E
    need(t<1,"Tail")
    l = {k:f.price(k) for k in rows}
    at = {j:[] for j in y}
    mass = {}
    for k,pairs in rows.items():
        need(sum(v for _,v in pairs)==0,"Nuisance")
        mass[k] = sum(abs(v) for _,v in pairs)
        for j,v in pairs:
            at[j].append((k,arb(v)/D))
    for j,tick in y.items():
        g,ph = f.sensor(j)
        need(at[j] and abs(abs(g).log()-arb(tick-SCALE)/SCALE)<=arb(1)/(2*SCALE),"Common tape")
        r = [(ph[p]/g).real for p in f.ps]
        for k,v in at[j]:
            l[k] = [x-v*w for x,w in zip(l[k],r,strict=True)]
    widths = [0]*10
    for k in rows:
        cap = (ball(F(mass[k],D)*scale)+sum(abs(u) for u in l[k]))*ball(E)*C
        widths[k] = bounds(cap,UNIT)[1]
    mask = sum(1<<k for k in rows if k<8)
    price = bound(f,widths,mask)
    # Reweight by exp(3.3 z) about the double root. Bound the whole
    # prior on the large circle, then use the strip price for the
    # half-difference, whose gain and data cancel.
    from fan262 import circle
    r = arb(1)/5
    _,contour = circle(f.a,f.f,f.u,r,f.a2,f.a3,arb(price["speed"])/UNIT,
                       arb(widths[8]**2+widths[9]**2).sqrt()/UNIT)
    mag = ball(E)*sum(abs(f.u[p])*(r*abs(arb(33)/10-f.f[p])).exp() for p in f.ps)
    b = mag*UNIT/contour["margin"]
    need(0<b<1,"Prior too large")
    rem = r*price["outer"]*b/(1-b)
    general = dict(ratio=bounds(b,UNIT)[1],extra=bounds(rem,1)[1],
                   diameter=2*price["speed"]+bounds(rem,1)[1],margin=contour["margin"])
    return price,general


def witness(a,ids,mid,row):
    # Deliberately stronger lower test. Give the reader all 384
    # original times or all 10240, including the discarded ones.
    f = Frame()
    raw = cache().read_bytes()
    need(len(raw)==N*8 and digest(raw)==mid["input"],"Challenge")
    tape = np.frombuffer(raw,"<i8")
    values = [ball(F(z,D)*F(49999,50000)) for z in a["quotes"][0]["proposal"]]
    v = dict(zip(f.ps,values[:-1],strict=True))
    h = values[-1]
    need(all(abs(t)<=1 for t in v.values()),"Bounded prime motion")
    worst = [0,0]
    for j in ids:
        g,ph = f.sensor(j)
        u = ball(E)*sum(t*ph[p] for p,t in v.items())
        tick = arb(int(tape[j])-SCALE)/SCALE
        need(abs(abs(g).log()-tick)<=arb(1)/(2*SCALE),"Tick")
        for i,k in enumerate((1,-1)):
            e = abs(abs(g+k*u).log()+k*ball(E)*h-tick)
            need(e<ball(E),"No common log observation")
            worst[i] = max(worst[i],bounds(e,ERR)[1])
    delta = {p:ball(E)*t*f.u[p] for p,t in v.items()}
    waves = [locate(k,f.a,delta,f.f,f.a2,row,mid) for k in (1,-1)]
    left,right = waves
    cross = min(distance(p,q) for p in left["reference"] for q in right["reference"])
    gap = distance(left["total"],right["total"])//2-2*RADIUS
    return dict(worlds=waves,sites=len(ids),tolerance=bounds(ball(E),ERR),errors=worst,
                gain=bounds(h*ball(E),ERR),lower=gap,cross=cross-2*RADIUS)


def run():
    data = load("gain263.json")
    choice = load("opt263.json")
    for t in (choice,data):
        check(t["inputs"])
    mid, = load("centroid262.json")["groups"]
    row, = [r for r in load("scout262.json")["rows"] if r["input"]==mid["input"]]
    out = []
    for a,c,ids in zip(data["arms"],choice["arms"],(load("cut262.json")["schedule"],range(N)),strict=True):
        y,rows,bill = packet(c,a["quotes"])
        p,uniform = replay(y,rows)
        need(c["price"]==p and c["grid"]==len(ids) and set(y)<=set(ids),"Independent replay")
        print("Priced",len(y),p,uniform,flush=True)
        w = witness(a,ids,mid,row)
        u = p["upper"]
        need(0<w["lower"]<=u<=uniform["diameter"],"Inconsistent witness")
        s = dict(grid=len(ids),sites=len(y),floor=w["lower"],ceiling=u,individual=w["cross"],
                 uniform=uniform["diameter"],hit=u<=TARGET,blocked=w["lower"]>TARGET,
                 close=100*u<=105*w["lower"],ten=len(c["optima"]["axes"])==10)
        print("Challenge",s,flush=True)
        out.append(dict(summary=s,certificate=p,uniform=uniform,cost=bill,witness=w))
    a,b = [x["summary"] for x in out]
    predictions = dict(old_impossible=a["blocked"],old_refuted=a["hit"],exact=b["ten"],
                       diameter=b["ceiling"]<65000000,ratio=b["close"])
    return dict(arms=out,predictions=predictions,unit=UNIT,error_unit=ERR)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("challenge263.json",encoded(dict(inputs=src,**run())),write)
