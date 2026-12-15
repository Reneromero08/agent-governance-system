"""Price a future root measurement on a disk whose isolation is certified from the pilot.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh scout262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import ceil,isqrt
from prices261 import Budget,direct,discounts,FACTOR,BINS,GAMMA
from posterior260 import E,PRICE
from pilot262 import CAP
from contour260 import A,Q
from search261 import LADDER,Reader,gap
from peel227 import need

NM = 1000*Q
PAD = 2
TARGETS = (3000000,1000000)
RADII = sorted(set(LADDER)|{m*(1<<j) for m in (2,3) for j in range(1,18)
                            if m*(1<<j)<=262144})


def index(left):
    return int((left-int(A*Q))*BINS//Q)


class Scaled:
    def __init__(self,budget,row):
        self.scale = F(row["scale100"],100)
        self.ticks = ceil(row["joint"]/self.scale)
        self.budget = budget
        need(self.ticks<=CAP,"Unpriced fit")

    def limits(self,left,joint):
        i = index(left)
        full = joint+direct(0)
        slow = (full*discounts(i)[0]+FACTOR-1)//FACTOR
        packed = ceil(self.scale*self.budget.charge(i,self.ticks))+direct(i)
        return full,slow,min(packed,slow)


def within(x,R,n,e,m):
    # x and R in 10^-9. This comparison eliminates both radicals.
    # At exact equality allow the next tick so later root finding
    # always has a strictly positive allowance.
    return e<m and (x>=2*R or e*(4*R*R+x*x)**n < m*(4*R*x)**n)


def floor_bound(R,n,e,m):
    # Smallest positive integer above the sharp radius.
    need(n in (1,2) and 0<e<m,"Transfer conditions")
    lo,hi = 0,2*R
    while hi-lo>1:
        x = (lo+hi)//2
        if within(x,R,n,e,m):
            hi = x
        else:
            lo = x
    return hi


def elementary(R,r,n,e,m):
    # At a new zero the pilot's product lower bound suffices for
    # n=1. For n=2 also charge the converse direction.
    if n==1:
        return (R+r)*e//m+1
    d = max((R+r)**2*e//m,(2*R)**2*e//(m-e))
    return isqrt(d)+1


def center_bound(R,n,e,m):
    return R*e//(n*(m-e))+1


def profile(reader,z,r,n):
    # r is already certified. A second accepted radius can only
    # enclose the same roots because multiplicities are positive.
    budget = reader.budget.budget
    result = []
    for R in RADII:
        if R<r or R>=gap(z):
            continue
        margin = reader.disk(z,R,n)[2]
        if margin<=0:
            continue
        i = index(z[0]-R)
        cost = budget.limits(z[0]-R,CAP)[2]+1
        # Independent ideal approximation with no product defect.
        # Leave one tick for rational approximation before rescaling.
        exact = budget.charge(i,CAP)+1
        data = dict(radius=R,margin=margin,error=cost,ideal=exact,
                    factor=margin*Q**n//(R+r)**n)
        if cost<margin:
            data.update(radius_nm=floor_bound(1000*R,n,cost,margin)+PAD,
                        elementary_nm=elementary(1000*R,1000*r,n,cost,margin)+PAD,
                        center_nm=center_bound(1000*R,n,cost,margin)+PAD)
        result.append(data)
    need(result and result[0]["radius"]==r,"Missing inner circle")
    return result


def quote(circles,n,h,midpoint):
    # Higher depths are conditional on an exact product satisfying the
    # pilot bounds. The archived table defect is never scaled away.
    need(E<GAMMA and 91*10**9*E*PRICE<CAP,"Exact iteration reserve")
    for d in range(27,128):
        ok = []
        for j,a in enumerate(circles):
            R = 1000*a["radius"]
            m = a["margin"]*(1<<(d-27))
            e = a["ideal"]
            if e>=m:
                continue
            limit = center_bound(R,n,e,m) if midpoint else floor_bound(R,n,e,m)
            if limit+PAD<=h:
                ok.append((limit+PAD,j))
        if ok:
            b,i = min(ok)
            return dict(depth=d,outer=i,bound=b)
    return None


def certificate(reader,item):
    z,r,n = tuple(item["center"]),item["radius"],item["count"]
    circles = profile(reader,z,r,n)
    def best(key):
        choices = [(c[key],i) for i,c in enumerate(circles) if key in c]
        if not choices:
            return None
        b,i = min(choices)
        return dict(bound=b,outer=i)
    cert = dict(center=list(z),count=n,inner=r,profile=circles,match=best("radius_nm"),
                control=best("elementary_nm"),center_price=best("center_nm"),
                factor=max(a["factor"] for a in circles))
    if n==2:
        cert["future"] = [dict(h=h,pair=quote(circles,n,h,False),
                               midpoint=quote(circles,n,h,True)) for h in TARGETS]
    return cert


def choice(t,key="match"):
    return min(t["inner"]*1000,t[key]["bound"] if t[key] else 10**18)


def bill(row,groups,total):
    paid = sum(t["count"] for t in groups)
    need(total is None or paid<=total,"Overclaim")
    plans = []
    for h in TARGETS:
        def count(key):
            return sum(t["count"] for t in groups if choice(t,key)<=h)
        now = sum(t["count"] for t in groups if t["inner"]*1000<=h)
        later = count("match")
        request = row["depth"]==24 and (total is None or total!=now)
        plans.append(dict(h=h,now=now,later=later,extra=later-now,control=count("control"),
                          complete=total==now,upgrade=request))
    return plans
