"""Choose a readout for one Euler coefficient, before any gas observation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -I -S -B gas_preflight.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a representation before seeing any comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one free local factor in a normalized product
OFF-FRAME: validates the prior information needed for a gas guarantee

Independent of the Lab. Real parts are integers in tenths. The target
factor is free in [-2,2]. All other included factors must be exact.
A green light requests the opposite phase, not an arbitrary reading.
No parameter can be certified by a decision alone.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import gcd, isqrt

ACC, T = Q(3,100), Q(1,100000)
UNIT, LIMIT, PERIOD = 10**25, 10000, 210


def prime(n):
    return n>=2 and all(n%d for d in range(2,isqrt(n)+1))


PRIMES = tuple(n for n in range(2,LIMIT+1) if prime(n))
DENSITY = Q(sum(gcd(i,PERIOD)==1 for i in range(PERIOD)),PERIOD)


def tick(n,k):
    # floor(UNIT / n^(k/10)) from above by integer Newton iteration.
    a = UNIT**10//n**k
    if not a:
        return 0
    x = 1<<((a.bit_length()+9)//10)
    while True:
        y = (9*x+a//x**9)//10
        if y>=x:
            break
        x = y
    if not x**10<=a<(x+1)**10:
        raise ArithmeticError("Invalid root bracket")
    return x


def top(n,k):
    return Q(tick(n,k)+1,UNIT)


@lru_cache(maxsize=4096)
def w(p,k):
    n = tick(p,k)
    return tuple(v/(1+v*v) for v in (Q(n,UNIT),Q(n+1,UNIT)))


def contrast(a,b):
    # Minimum at gap 2*ACC over allowed pair centers.
    m = max(ACC-2,min(2-ACC,(b-a)/(2*a*b)))
    return ACC*(a+b)/(1+m*(b-a)+(ACC*ACC-m*m)*a*b)


@lru_cache(maxsize=8192)
def bracket(p,site,base):
    a,b = w(p,base)
    c,d = w(p,site)
    if min(a,c)<=0:
        # The ablation uses p<=10000, sigma<=4.5.
        raise ValueError("Increase scale for this signal")
    return contrast(a,c),contrast(b,d)


@lru_cache(maxsize=48)
def sums(k):
    # Short prefix of upward-rounded prime powers, summed from the right.
    d = [0]*(LIMIT+1)
    s = 0
    for p in reversed(PRIMES):
        d[p] = tick(p,k)+1
    for n in range(LIMIT,0,-1):
        a = d[n]
        d[n] = s
        s += a
    return d


@lru_cache(maxsize=4096)
def log_side(cut,k):
    # For each residue coprime to 210, integrate from X-210 to infinity.
    # Each prime above X belongs to one of these progressions.
    x = max(cut,LIMIT)
    small = Q(sums(k)[cut],UNIT) if cut<LIMIT else 0
    rest = DENSITY*top(x-PERIOD,k-10)*Q(10,k-10)
    return 2*(small+rest)/(1-top(cut,k))


@lru_cache(maxsize=8192)
def log_budget(cut,site,base,tail):
    if tail=="known":
        return Q(0)
    if tail not in ("unit","hecke"):
        raise ValueError("Unknown tail model")
    shift = 0 if tail=="unit" else 5
    if min(site,base)<=10+shift:
        return None
    return log_side(cut,site-shift)+log_side(cut,base-shift)


def decide(p,cut,site=25,base=25,*,tail="hecke",prefix_exact=False,tolerance=T):
    """Return (action, reason, allowable signal interval, log-tail budget).

    unit requires unit local roots beyond cut. hecke uses the elementary
    level-one bound, known assumes the remaining background is given.
    The latter describes an ideal control, never a shortcut on data.
    """
    if not all(type(n) is int for n in (p,cut,site,base)) or not (
            2<=p<=LIMIT and prime(p) and p<=cut and 11<=min(site,base)<=max(site,base)<=45):
        raise ValueError("Invalid prime, cutoff or real part")
    if not isinstance(tolerance,Q) or not 0<tolerance<1 or type(prefix_exact) is not bool:
        raise ValueError("Supply an exact rational tolerance and boolean prefix flag")
    lo,hi = bracket(p,site,base)
    budget = log_budget(cut,site,base,tail)
    if hi<tolerance:
        why = "precision"
    elif lo<tolerance:
        why = "rounding"
    elif budget is None:
        why = "no_bound"
    elif tolerance+budget>lo*(1-budget):
        why = "tail"
    elif not prefix_exact:
        why = "prefix"
    else:
        return "gas","within_budget",(lo,hi),budget
    return "reflection",why,(lo,hi),budget


def dispatch(p,cut,read_gas,reflect,**settings):
    # A fallback receives no reading. Its output needs independent checks.
    action,why,bounds,budget = decide(p,cut,**settings)
    if action=="gas":
        return read_gas(p,cut,settings.get("site",25),settings.get("base",25),
                        (settings.get("tolerance",T)+budget)/(1-budget))
    return reflect(p,why)


if __name__=="__main__":
    for p in (31,37,139):
        for k in (25,17):
            for cut,tail in ((p,"known"),(p,"unit"),(10**9,"unit")):
                a,b,(l,h),z = decide(p,cut,k,k,tail=tail,prefix_exact=True)
                print(p,k/10,cut,tail,a,b,"limits in ppm",float(l*10**6),float(z*10**6))
