"""One calibrated amplitude at a time. Bound the archived four-site projection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh lazy242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts without ordering the estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from functools import lru_cache
from math import ceil, floor, fsum, sqrt
from os import pread

from flint import acb, arb, ctx

from bound235 import load
from forecast241 import T
from hop242 import RADIUS, WIDTH, C
from mera242 import SITES, FIRST
from peel227 import HERE, need

ORDER = (0,1,3,2)  # descending absolute template amplitude, independent of data
EPS = 0.0016
NOISE = (1+EPS)*1e-5


@lru_cache(None)
def template(seed):
    # Known site geometry only. Cache never contains a measured value.
    with ctx.workprec(192):
        r = arb(seed)
        h,p = r/14,arb.pi()
        radial = (acb(2*p*arb(5).sqrt()*h).bessel_k(acb(0,r)).real
                  *(p*r/2).exp()*h/(r**(arb(2)/3)))
        def entry(a,b):
            x,y = p*a/500,p*b/500
            return float(radial*4*((2*x).sin()*y.sin()-x.sin()*(2*y).sin()))
        return tuple(entry(*site) for site in SITES)


def envelope(seed,values):
    """Enclose x_hat, the rounded four-site projection, from a measured prefix."""
    b = template(seed)
    n = len(values)
    need(1<=n<=4, "Prefix length")
    total = fsum(z*z for z in b)
    power = fsum(b[i]**2 for i in ORDER[:n])
    proj = 2*fsum(b[i]*(v/100000) for i,v in zip(ORDER,values))/power
    if n==4:
        x = round(proj*10**9)*1000
        return x,x
    # The unobserved part of b determines how much orthogonal residual
    # can project onto the observed part. The packed four-vector has
    # Euclidean rounding radius 1e-5. Add half a nanounit and two ticks.
    s = sqrt(max(0,1-power/total))
    factor = 2*s/((1-EPS)*sqrt(power))
    a = factor*EPS*sqrt(total)/2
    bias = factor*NOISE
    need(0<a<1 and proj>bias, "Unsupported geometry or orientation")
    lo = floor(T*(proj-bias)/(1+a))-502
    hi = ceil(T*(proj+bias)/(1-a))+502
    need(lo*C>RADIUS and hi<=4*T, "Cannot fold signs")
    return lo,hi


class Archive:
    """Packet store. The observer sees one scalar per request, never a row."""
    def __init__(self):
        self.rows = load("offset242.json")["rows"]
        self.n = len(self.rows)
        need(self.n==76 and FIRST==43, "Different catalogue")

    def __enter__(self):
        self.file = (HERE/"sample242.json").open("rb",buffering=0)
        return self

    def __exit__(self,*args):
        self.file.close()

    def read(self,i,k):
        seed,positions = self.rows[i]
        start,count = positions[ORDER[k]]
        return seed,int(pread(self.file.fileno(),count,start))


class Meter:
    """Read-once per component tour. A warm query can reuse its first site."""
    def __init__(self,read,headers=None):
        self.read = read
        self.prefix = {}
        self.headers = headers
        self.calls = []

    def probe(self,i,n):
        if i not in self.prefix:
            self.prefix[i] = [self.headers[i]] if self.headers is not None else []
        row = self.prefix[i]
        need(len(row)==n-1, "Nonincremental query")
        self.calls.append((i,n))
        row.append(self.read(i,n-1))
        seed = row[0][0]
        return envelope(seed,[v for _,v in row])
