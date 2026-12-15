"""Price a guaranteed bottleneck radius for two isolated complex zeros.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh resolution261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import ceil
from flint import ctx

from prices261 import Budget,GAMMA,PRICE,BINS
from double261 import GAIN,D,X
from thin258 import BASE
from posterior260 import E,N
from margin260 import sufficient
from grade254 import load,check
from peel227 import lock,need,digest,save,mode,encoded

SRC = ("resolution261.py","budget261.json","prices261.py","double261.py","double261.json",
       "worlds261.json","margin260.py","tight260.json","thin258.json","posterior260.py",
       "thin258.py","grade254.py","MARGIN260.md")
LOW = 210000000
K = 47000000000
HIGH = 42828750000
TAU = F(21,200)
TOP = F(3,1000)
RATIO = F(27,20)


def price(h):
    h = F(h)
    need(0<h<=TOP,"Outside isolated-pair range")
    def threshold(n):
        b = 0
        while n*BASE>=h*h*2**b:
            b += 1
        return b
    a,b = threshold(LOW),threshold(HIGH)
    need(a<=b<=a+8,"Width")
    rho = F(load("thin258.json")["design"]["rate"])
    k = 0
    while rho**k > BASE/(100000*2**b):
        k += 1
    return dict(h=str(h),lower=a,upper=b,iterations=k+16,sites=N,channel=1,
                precision_units=N*b,side_bits=0,delta=str(h*h/TAU))


def run():
    ctx.prec,ctx.threads = 192,1
    for f in SRC:
        if f.endswith(".json"):
            check(load(f).get("inputs",{}))
    ref = load("double261.json")
    p,scale = ref["proof"],ref["unit"]
    need(ref["gain"]==GAIN and D==F(ref["shift"])==GAIN*E and
         F(p["ratio"][0],scale)>F(244,1000) and F(p["factor"][0],scale)>2 and
         F(p["radius"][1],scale)*F(104,100)<F(1,100),"Class")
    need(TOP**2/TAU<D and F(133,100)**2*F(244,1000)>4*TAU and
         F(141,100)**2<2 and TAU*GAIN==LOW,"Necessary")
    data = load("budget261.json")
    need(data["bins"]==BINS and data["unit"]==PRICE,"Units")
    joint = F(sufficient()["exact_upper"])
    # GAMMA is only a homogeneous scale for this ideal bound.
    j = ceil(GAMMA*PRICE*91*10**9)
    i = int((X-F(1,50)-F(1,2))*BINS)
    packed = F(Budget(data["axis"]).charge(i,j),PRICE)/GAMMA
    need(joint<91*10**9 and i==58 and packed<K,"Uniform approximation")
    t = TOP*100/RATIO
    need(t==F(2,9) and F(35,36)**2+t*t<1 and
         F(35,36)-t==F(3,4) and RATIO>F(4,3),"Matching slack")
    need(K*RATIO**2/2==HIGH and HIGH<256*LOW and E==BASE/2**27,"Sufficient")
    rows = [price(h) for h in (TOP,F(1,500),F(1,1000),F(1,10000),F(1,10**6),F(1,10**9))]
    for r in rows:
        h = F(r["h"])
        half = price(h/2)
        need(all(half[k]==r[k]+2 for k in ("lower","upper")),"Quadratic scaling")
        print(r["h"],r["lower"],r["upper"],flush=True)
    return dict(joint=str(joint),bin=i,scaled_ticks=j,packed=str(packed),K=K,
                reserve=str(K-packed),ratio=str(RATIO),lower=LOW,upper=HIGH,prices=rows)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("resolution261.json",encoded(dict(inputs=src,**run())),write)
