"""Rational grade against the separate transport chart and branch controls.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test a one-class operator identity on genuine Picard waves
OFF-FRAME: supplied automorphy, spectral interval and projected spatial access
"""
from fractions import Fraction as F
from pathlib import Path
from hashlib import sha256
import sys
import json


def need(t,s):
    if not t:
        raise ValueError(s)


def load(name,pin):
    raw = Path(name).read_bytes()
    need(sha256(raw).hexdigest()==pin,"changed evidence")
    return json.loads(raw)


def disk(a,d):
    x,y = [F(v,d) for v in a]
    need(x<=y,"order")
    return x,y


def sq(x):
    a,b = x
    return (0 if a<=0<=b else min(a*a,b*b)),max(a*a,b*b)


def shift(x,c):
    return x[0]+c,x[1]+c


def contains(x,y):
    return x[0]<=y[0]<=y[1]<=x[1]


def separation(x,y):
    return max(x[0]-y[1],y[0]-x[1])


def audit():
    ref = load("../picard_transport/transport.json","081096dd9aa6d723618bb61db0678344e2db60e04b961d7d7dd8f64513f70ab4")
    data = load("return.json","715236f8093dddc9b75af7b9223aa6f70af58167a686075512452991abdba56c")
    S = data["scale"]
    rows = {}
    count,base = 0,0
    for rec in data["rows"]:
        a,b = rec["b"]
        q = a*a+b*b
        k,t = rec["power"],rec["branch"]
        need((a,abs(b)) in ((2,1),(3,2)) and k in (1,2) and abs(t)==1,"coverage")
        need(rec["size"]==9*q**k and rec["radial"][0]>0,"sites")
        count += rec["size"]
        base += q*rec["size"]
        x = disk(rec["real"],S)
        y = disk(rec["imag"],S)
        need(contains(y,(0,0)),"imaginary")
        # The reader knows the coefficients are real. Also test both
        # coordinates together without that assumption.
        need((x[1]-x[0])**2+(y[1]-y[0])**2<4*F(3,100)**2,"accuracy")
        def target(branch):
            label = "plus" if b*branch>0 else "minus"
            u = disk(ref["local"]["rows"][a-2][label],ref["scale"])
            return u if k==1 else shift(sq(u),-1)
        need(contains(x,target(t)),"true transport interval")
        need(separation(x,target(-t))>0,"wrong branch")
        if k==2:
            need(separation(shift(x,-q),target(t))>0,"omitted dilation")
        rows[a,b,t,k] = x
    need(len(rows)==len(data["rows"])==16,"missing tests")
    results = []
    for a,b,t,k in sorted(rows):
        if k!=1:
            continue
        x,y = rows[a,b,t,1],rows[a,b,t,2]
        l,h = sq(x)
        det = (l-y[1],h-y[0])
        need(contains(det,(1,1)) and det[0]>0,"determinant")
        results.append(dict(prime=[a,b],branch=t,
                            determinant=[str(i) for i in det],
                            prime_gap=str(separation(x,rows[a,b,-t,1])),
                            square_gap=str(separation(y,rows[a,b,-t,2]))))
    return dict(projected=count,underlying=base,comparisons=results)


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    a = audit()
    path = Path("audit.json")
    if sys.argv[1:]:
        need(a==json.loads(path.read_bytes()),"audit drift")
    else:
        with path.open("x") as out:
            print(json.dumps(a,indent=1),file=out)
    print(a["projected"],a["underlying"],len(a["comparisons"]))
