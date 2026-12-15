"""Transmit the corrected center from the public device and integer readings alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pick267.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import acb,arb
from geom267 import N,polygon,circle,root_up,encode_point
from shape267 import instrument,round_checked,interp,ball,UNIT
from double261 import SCALE
from prices264 import C,D
from pick264 import pack,read_column
from grade254 import load,check
from peel227 import lock,need,save,digest,encoded,mode

SRC = tuple("""
device267.json shape267.json geom267.py shape267.py pick267.py off267.json
pick264.py prices264.py double261.py codec265.py joint266.py grade254.py peel227.py
""".split())


def result(z,r):
    xy = [round_checked(x*UNIT) for x in (z.real,z.imag)]
    need(all(-2**39<=a<2**39 for a in xy),"Coordinate")
    return dict(offset=xy,bound=r+2)


def decide(f,ticks,logs,rows,A,widths,report):
    # Form differences of the integers before any conversion.
    first = ticks[0]
    moved = [x-first for x in ticks]
    net = [arb(x)/SCALE-(g-logs[0]) for x,g in zip(moved,logs,strict=True)]
    def price(w):
        need(sum(w)==0,"Gain")
        u = sum(v*n for v,n in zip(net,w,strict=True))*C*UNIT/D
        return round_checked(u)
    centers = [price(w) for w in rows]
    planes = [(n,N*(c-w-2),N*(c+w+2)) for n,w,c in
              zip(A,widths,centers[:3]+centers[5:],strict=True)]
    corners = polygon(planes)
    r,z,size = circle(corners)
    rad = root_up(r)
    need(rad<=report["summary"]["linear"],"Triangle certificate")
    linear = acb(*map(ball,z))/UNIT
    amp = acb(*centers[3:5])/UNIT
    p0,p1 = amp/f.a2,-2*linear
    p2,p3 = [u*amp+v*p1 for u,v in interp(f)]
    shifted = linear+(p0*p3+p1*p2)/2
    costs = report["nonlinear"]
    plain = result(linear,rad+costs["plain"])
    estimate = result(shifted,rad+costs["after"])
    wire = "1"+"".join(f"{a+2**39:040b}" for a in estimate["offset"])
    need(len(wire)==81 and [x+first for x in moved]==ticks,"Return")
    return dict(ok=True,code=wire,plain=plain,estimate=estimate,centers=centers,
                linear=rad,circle=encode_point(z),contacts=size,
                corners=[encode_point(pt) for pt in corners])


def run(t):
    need(set(t)=={"columns"},"Unexpected input")
    q = load("shape267.json")
    check(q["inputs"])
    d = load("device267.json")
    m,ids,axes,rows,A,widths,_ = instrument(d)
    need(q["ids"]==digest(encoded(ids)) and axes==q["angles"] and
         A==q["normals"] and [2*(w+2) for w in widths]==q["linear"],"Binding")
    logs = [abs(m.f.sensor(j)[0]).log() for j in ids]
    records = []
    for column in t["columns"]:
        packed = pack(column)
        values = read_column(packed,len(ids))
        try:
            record = decide(m.f,values,logs,rows,A,widths,q)
        except (ValueError,ArithmeticError) as e:
            record = dict(ok=False,code="0"*81,reason=str(e))
        need(pack(values)==packed and values==column,"Restore")
        records.append(dict(key=digest(encoded(column)),result=record))
    visits = len(records)*len(ids)
    pad = lambda n:8*((n+7)//8)
    setup = pad(len(d["time"]))+pad(len(d["proof"]))
    repeat = pad(63*len(ids))+pad(81)
    summary = dict(sent=sum(r["result"]["ok"] for r in records),
                   calls=len(records),visits=visits,depth=27*visits,setup=setup,
                   sensor=63*visits,answer=81*len(records),repeat=repeat,
                   total=setup+len(records)*repeat)
    print("Disk reader",summary,flush=True)
    return dict(summary=summary,records=records)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("pick267.json",encoded(dict(inputs=src,**run(load("off267.json")))),write)
