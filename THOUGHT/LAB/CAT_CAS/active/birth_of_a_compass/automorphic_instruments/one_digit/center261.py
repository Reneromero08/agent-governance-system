"""Price the centroid of the same pair and compare its depth to resolving both roots.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh center261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import arb
from double261 import system,D,Q,GAIN,bounds,UNIT,ball
from resolution261 import K,price,BASE,N
from grade254 import load,check
from theory194 import proof
from peel227 import lock,need,mode,encoded,digest,save

SRC = ("center261.py","CompassCenter.lean","resolution261.py","resolution261.json",
       "double261.py","double261.json","worlds261.json","theory194.py","verify188.py")
LOW = 340000000
HIGH = 2360000000000
TOP = F(1,50000)
LAWS = tuple("residue odd shift separation approx bits".split())


def threshold(h,coefficient):
    b = 0
    while h*2**b<=coefficient*BASE:
        b += 1
    return b


def quote(h):
    need(0<h<=TOP,"Target")
    lo,hi = threshold(h,LOW),threshold(h,HIGH)
    full = price(h)
    need(lo<=hi<=lo+13,"Price")
    return dict(h=str(h),centroid=[lo,hi],pair=[full["lower"],full["upper"]],
                saved_at_least=max(0,full["lower"]-hi),sites=N,
                precision_units=hi*N,side_bits=0)


def run():
    for f in SRC:
        if f.endswith(".json"):
            check(load(f)["inputs"])
    c,f,v,_,_ = system()
    a = sum(t*f[m]**2 for m,t in c.items())/2
    b = -sum(t*f[m]**3 for m,t in c.items())/6
    residue = v/a*(-f[Q]-b/a)
    data = load("double261.json")
    clearance = F(data["proof"]["clearance"][0],UNIT)
    # The original circle bound is valid at d=0 as well as +/-d.
    m = abs(v)*(f[Q]/20).exp()/ball(clearance)
    need(m<132 and abs(residue)>arb(348)/1000,"Residue and ratio")
    tail = F(132**3,20)*D**2/(1-(132*D)**2)
    need(132*D<1 and 0<tail<F(8,1000),"Odd series tail")
    need(TOP/F(17,100)<D and F(17,100)*GAIN==LOW,"Necessary")
    need(load("resolution261.json")["K"]==K and
         K*5000*(F(1,100)+TOP)<HIGH<8192*LOW,"Sufficient")
    w = load("worlds261.json")
    def twice_center(j):
        return [sum(p) for p in zip(*w["worlds"][j]["reference"],strict=True)]
    shift = [x-y for x,y in zip(twice_center(1),twice_center(2),strict=True)]
    dist = arb(sum(z*z for z in shift)).sqrt()/(2*w["unit"])
    need(dist-2*arb(w["root_error"])/w["unit"]>ball(D*F(34,100)),"Observed witness")
    rows = []
    for h in (TOP,F(1,10**5),F(1,10**6),F(1,10**7),F(1,10**9),F(1,10**12)):
        row = quote(h)
        half = quote(h/2)
        for label,step in (("centroid",1),("pair",2)):
            need(half[label]==[b+step for b in row[label]],"Halving")
        rows.append(row)
        print(row["h"],row["centroid"],row["pair"],row["saved_at_least"],flush=True)
    return dict(prices=rows,necessary=LOW,sufficient=HIGH,unit=UNIT,
                contour_ratio=bounds(m),residue=bounds(abs(residue)),odd_tail=str(tail),
                twice_center_delta=shift,reference_unit=w["unit"],
                maximum=str(TOP),lean=proof("CompassCenter",LAWS))


if __name__=="__main__":
    write = mode()
    src = {n:digest(lock(n)) for n in SRC}
    save("center261.json",encoded(dict(inputs=src,**run())),write)
