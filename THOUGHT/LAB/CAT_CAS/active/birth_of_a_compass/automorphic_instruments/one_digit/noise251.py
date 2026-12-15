"""Exact arithmetic on shared perturbations of the archived angular log tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh noise251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

from math import isqrt
import json

from grade251 import U,LIMIT
from peel227 import HERE,digest,encoded,mode,need,save
from quiet251 import dense
from theory194 import proof

P = 10**15
K = P*U
EPS = 9500000
BASE = ("SharedError.lean","noise251.py","dense251.txt","replay251.py","contrast251.json",
        "rerender251.json","grade251.json","quiet251.py","curiosity251.py")


def rounded():
    # The definition of this new rational observer is the integer stencil,
    # not the floating implementation that proposed it.
    a,b = dense(4,64)
    W = [[int(round(x*P)) for x in row] for row in a]
    for w in W:
        w[0] = -sum(w[1:])
    return dict(matrix=W,offset=[int(round(v*P)) for v in b],precision=P)


def dot(w,x):
    return sum(a*b for a,b in zip(w,x,strict=True))


def up(x,d):
    return -(-x//d)


def bound(center,width,linear,boxes):
    # The discriminant numerator is measured in K^2 and only its positive
    # square root enters the unordered weights. Round both ends outward.
    d,s,q = center
    u,v,_ = width
    D = 2*K*q-s*s
    lo = D-linear-v*v
    hi = D+linear
    if lo<0:
        return None
    l = isqrt(lo)
    h = isqrt(hi)
    h += int(h*h<hi)
    outer = ((2*(d-u),2*(d+u)),(s-v-h,s+v-l),(s-v+l,s+v+h))
    return max(up(max(y-2*P*a,2*P*b-x),2*P)
               for (x,y),(a,b) in zip(outer,boxes,strict=True))


def analyze(row,boxes,stencil):
    w = stencil["matrix"]
    center = [dot(line,row)+b*U for line,b in zip(w,stencil["offset"],strict=True)]
    d,s,q = center
    width = [sum(map(abs,x))*EPS for x in w]
    eu,ev,ew = width
    shared = [K*b-s*a for a,b in zip(w[1],w[2],strict=True)]
    independent = 2*(K*ew+abs(s)*ev)
    combined = 2*EPS*sum(map(abs,shared))
    need(combined<=independent,"Triangle bound")
    # A concrete perturbation against the upper root using the gradient
    # near the lower admissible endpoint. Check by exact squaring.
    witness = None
    threshold = (boxes[2][0]-LIMIT)*P
    signs = [1 if K*b+2*(threshold-s)*a<0 else -1 for a,b in zip(w[1],w[2],strict=True)]
    v,t = (dot(line,signs) for line in w[1:])
    for noise in range(EPS,20000001,100000):
        z = s+noise*v
        D = 2*K*(q+noise*t)-z*z
        h = 2*threshold-z
        if h>0 and 0<=D<h*h:
            witness = dict(log_ticks=noise,signs="".join("+" if x==1 else "-" for x in signs),
                           excess_numerator=h*h-D)
            break
    return dict(central=bound(center,[0,0,0],0,boxes),
                independent=bound(center,width,independent,boxes),
                shared=bound(center,width,combined,boxes),witness=witness)


def run(write):
    sources = {n:digest((HERE/n).read_bytes()) for n in BASE}
    proofs = proof("SharedError",("joint","pixel","append","enclosure"))
    packet = (HERE/"dense251.txt").read_text().splitlines()
    forecast = json.loads((HERE/"rerender251.json").read_bytes())["rows"]
    refs = json.loads((HERE/"grade251.json").read_bytes())["rows"]
    stencil = rounded()
    need(all(sum(w)==0 for w in stencil["matrix"]),"Gain leakage")
    out = []
    for line,ref,f in zip(packet,refs,forecast,strict=True):
        x = list(map(int,line.split()))
        data = b"".join(a.to_bytes(8,"little",signed=True) for a in x)
        need(len(x)==1535 and x[0]==0 and digest(data)==f["64.4.1"]["digest"],"Packet hash")
        out.append(analyze(x,ref["ref"]["weights"],stencil))
    need(len(out)==76,"Panel size")
    report = {}
    for k in ("central","independent","shared"):
        need(all(r[k] is not None for r in out),"Invalid root bound")
        report[k] = dict(covered=sum(r[k]<=LIMIT for r in out),
                         worst=max(r[k] for r in out),
                         level=max(range(len(out)),key=lambda i:out[i][k]))
    attacks = [(r["witness"]["log_ticks"],i) for i,r in enumerate(out) if r["witness"]]
    print(report,"witnesses",sorted(attacks)[:3])
    save("noise251.json",encoded(dict(sources=sources,laws=proofs,log_ticks=EPS,unit=U,
                                       stencil=stencil,rows=out,summary=report)),write)


if __name__=="__main__":
    run(mode())
