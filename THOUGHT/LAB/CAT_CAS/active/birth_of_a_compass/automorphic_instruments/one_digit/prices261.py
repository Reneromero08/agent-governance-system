"""Combine a joint certificate with frequency caps before continuing toward a zero.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh prices261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from functools import lru_cache
from math import ceil
from itertools import accumulate
from bisect import bisect_left
from flint import ctx,arb
from frame257 import ball
from thin258 import ODD,MAX,COORD,caps
from major259 import design
from tight260 import rates
from posterior260 import U,E,NS,PRICE
from contour260 import high,Q,A,B
from grade254 import load,check
from peel227 import need,lock,save,encoded,digest,mode

SRC = ("PLAN261.md","prices261.py","thin258.json","thin258.py","major259.py",
       "tight260.py","joint259.py","posterior260.json","posterior260.py",
       "observer258.py","contour260.py","frame257.py","grade254.py")
DEFECT = F(4,10**15)
EFFECTIVE = E*F(101,100)+DEFECT/F(61,100)
GAMMA = F(8,10**14)
BINS = 256
FACTOR = 10**15
AXES = ("uniform","slow","packed")


def axis_caps(v):
    # At sigma 1/2, in PRICE ticks. Split off the unstructured
    # absolute defect. This table prices only the product lift.
    odd,two = caps()
    a = {m:GAMMA*v[m] for m in COORD}
    for m in ODD:
        for k in range(1,9):
            if (m<<k)<=MAX:
                a[m<<k] = a[m]*two[1<<k]+a[5<<k]*odd[F(m,5)]
    a[2560] = a[80]*(two[32]+two[8]/128)+two[16]*(a[160]+a[40]/128)
    need(sorted(a)==NS and NS[0]==10 and len(a)==1267,"Support")
    return [high(PRICE*ball(a[m])*(arb(m)/5)**(arb(13)/4)) for m in NS]


@lru_cache(maxsize=1)
def logs():
    return [(arb(m)/5).log()/2 for m in NS]


@lru_cache(maxsize=1500)
def discounts(i):
    # Round the real part left. Every phase costs at most this much.
    need(0<=i<=(B-A)*BINS,"Rectangle")
    if not i:
        return (FACTOR,)*len(NS)
    h = -arb(i)/BINS
    return tuple(high(FACTOR*(h*ell).exp()) for ell in logs())


@lru_cache(maxsize=1500)
def direct(i):
    # A defect with fixed absolute mass at sigma seven is worst at
    # the largest available norm throughout our rectangle.
    sigma = A+F(i,BINS)
    return high(PRICE*ball(DEFECT)*(arb(MAX)/5)**ball((7-sigma)/2))


class Budget:
    def __init__(self,upper):
        self.upper = upper
        self.sums = tuple(accumulate(upper))
        self.cache = {}

    def charge(self,i,joint):
        j = bisect_left(self.sums,joint)
        need(0<=j<len(NS),"Joint budget")
        # Fill the slowest decaying coefficients first. The last
        # bucket can be fractional. Prefix products are shared.
        d = discounts(i)
        if i not in self.cache:
            self.cache[i] = tuple(accumulate(a*b for a,b in zip(self.upper,d,strict=True)))
        cost = self.cache[i][j]-(self.sums[j]-joint)*d[j]
        return (cost+FACTOR-1)//FACTOR

    def limits(self,left,joint):
        # left in millionths on the real axis.
        need(A*Q<=left<=B*Q,"Outside price region")
        i = int((left-int(A*Q))*BINS//Q)
        full = joint+direct(0)
        slow = (full*discounts(i)[0]+FACTOR-1)//FACTOR
        optimal = self.charge(i,joint)+direct(i)
        need(0<optimal<=slow+1<=full+1,"Nested caps")
        return full,slow,min(slow,optimal)


def run():
    ctx.prec,ctx.threads = 192,1
    d,v = design()
    rate = rates(d,v)
    data = load("posterior260.json")
    need(data["restored"] and data["unit"]==U and data["price"]==PRICE,"Residual units")
    caps = axis_caps(v)
    budget = Budget(caps)
    rows = []
    rejected = []
    shared = ceil(rate["projection"]*EFFECTIVE/E)
    labels = [500000,625000,750000,1000000,1500000,2000000,4000000,6000000]
    for r in data["rows"]:
        t = F(r["projected"],U)
        gamma = EFFECTIVE+t/(1-F(d["rate"]))
        need(gamma<=GAMMA,"Free-coordinate cap")
        # Retain the first failed scale calculation as a negative
        # control. Never pass it to the search, even as a proposal.
        a,b = gamma*F(rate["dynamics"]),t*F(rate["residual"])
        old = shared+ceil(a)+ceil(b)
        joint = shared+ceil(PRICE*a)+ceil(PRICE*b)
        exact = F(shared,PRICE)+a+b
        need(old<PRICE*exact<=joint<PRICE*exact+2,"Charge units")
        rejected.append(old)
        # Earlier public widened envelope. This test has no wave labels.
        need(7111723239<=joint+direct(0)<=7128596412,"Original envelope")
        rows.append(dict(input=r["input"],joint=joint,split=NS[bisect_left(budget.sums,joint)],
                         gamma=str(gamma),limits=[budget.limits(x,joint) for x in labels]))
    need(len({r["input"] for r in rows})==76,"Distinct anonymous inputs")
    print("Price caps",[(x,rows[0]["limits"][k]) for k,x in enumerate(labels)])
    need(rejected==[v["joint"] for v in load("prices261.json")["rows"]],"Negative control")
    return dict(unit=PRICE,bins=BINS,factor=FACTOR,rows=rows,axis=caps,
                rejected_file=digest(lock("prices261.json")),
                shared=shared,correction=direct(0),rate=rate,slice=labels)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("budget261.json",encoded(dict(inputs=src,**run())),write)
