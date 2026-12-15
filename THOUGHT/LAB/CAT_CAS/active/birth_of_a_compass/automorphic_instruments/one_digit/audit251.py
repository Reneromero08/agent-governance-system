"""Independently check the rational reader's interval decisions and adverse tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

from decimal import Decimal,localcontext
from fractions import Fraction
from math import isqrt
import json
from pathlib import Path

from peel227 import digest,encoded,mode,need,save

HERE = Path(__file__).resolve().parent
U = 10**12
H = 3*U//100


def read(name):
    return json.loads((HERE/name).read_text())


def evaluate(w,b,x):
    return [sum(i*j for i,j in zip(row,x,strict=True))+c*U for row,c in zip(w,b,strict=True)]


def certify(v,w,k,e,boxes,claimed):
    # Direct integer test against the two threshold planes for each
    # weight. No extraction, rounding or approximation of a square root.
    d,s,q = v
    tests = []
    ud,us,uq = (e*sum(map(abs,t)) for t in w)
    a,b = boxes[0]
    p = k//U
    tests.append(d-ud>=p*(b-claimed) and d+ud<=p*(a+claimed))
    radius = sum(2*e*abs(k*y-s*x) for x,y in zip(w[1],w[2],strict=True))
    lo = 2*k*q-s*s-radius-us*us
    hi = 2*k*q-s*s+radius
    need(lo>=0,"Invalid radicand")
    for sign,(a,b) in zip((-1,1),boxes[1:],strict=True):
        minimum = 2*p*(b-claimed)-(s-us)
        maximum = 2*p*(a+claimed)-(s+us)
        if sign<0:
            minimum,maximum = -maximum,-minimum
        tests.append((minimum<=0 or minimum**2<=lo) and maximum>=0 and maximum**2>=hi)
    need(all(tests) and claimed<=H,"Whole box not protected")


def audit():
    result = read("noise251.json")
    stencil = result["stencil"]
    P = stencil["precision"]
    k = P*U
    w,b = stencil["matrix"],stencil["offset"]
    need(all(sum(r)==0 and len(r)==1535 for r in w),"Gain")
    need(result["unit"]==U and result["log_ticks"]==9500000,"Units")
    g = read("grade251.json")
    forecasts = read("rerender251.json")
    lines = (HERE/"dense251.txt").read_text().splitlines()
    need(len(lines)==76,"Population")
    attack = []
    delta = Fraction(0)
    for j,(line,old,f,rec) in enumerate(zip(lines,g["rows"],forecasts["rows"],
                                          result["rows"],strict=True)):
        x = list(map(int,line.split()))
        v = evaluate(w,b,x)
        boxes = old["ref"]["weights"]
        certify(v,w,k,9500000,boxes,rec["shared"])
        delta = max(delta,*(abs(Fraction(y,k)-Fraction(z)) for y,z in
                            zip(v,f["64.4.1"]["clean"]["moments"],strict=True)))
        h = rec["witness"]
        if h:
            # Physically apply the signs, re-center and then check the
            # upper sorted root against the *near* end of the interval.
            need(set(h["signs"])<={"+","-"},"Noise sign")
            m = h["log_ticks"]
            yy = [t+(m if a=="+" else -m) for t,a in zip(x,h["signs"],strict=True)]
            d,s,q = evaluate(w,b,[y-yy[0] for y in yy])
            gap = 2*k*q-s*s
            cut = 2*P*(boxes[2][0]-H)-s
            need(cut>0 and 0<=gap<cut**2,"False counterexample")
            with localcontext() as context:
                context.prec = 45
                miss = Decimal(boxes[2][0])/U-(s+Decimal(gap).sqrt())/(2*k)
            attack.append((m,j,format(miss,".10f")))
    need(delta<Fraction(1,10**9),"Large change in estimate")
    return dict(passed=len(lines),worst_moment_change=str(delta),
                attacks=sorted(attack),sources={p:digest((HERE/p).read_bytes())
                for p in ("noise251.json","audit251.py","dense251.txt","grade251.json","rerender251.json")})


if __name__=="__main__":
    create = mode()
    report = audit()
    print(report["passed"],report["attacks"][:3],report["worst_moment_change"])
    save("audit251.json",encoded(report),create)
