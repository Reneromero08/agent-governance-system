"""Certified phase-family cuts. No future proposal or grading outcome is an input.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from collections import defaultdict
from math import gcd
from functools import lru_cache


def root(a,b,q):
    # Phases satisfying a*r+b = 0 modulo q.
    h = gcd(a,q)
    if b%h:
        return None
    m = q//h
    return (0,1) if m==1 else ((-b//h*pow(a//h,-1,m))%m,m)


def intersect(x,y):
    a,p = x
    b,t = y
    z = root(p,a-b,t)
    if z is not None:
        k,n = z
        return a+p*k,p*n


def phases(roots):
    # Close under compatible intersections. In a chain each nonempty
    # intersection is already one of its two arguments.
    src = set(roots)-{None,(0,1)}
    periods = sorted({m for x,m in src})
    if any(b%a for a,b in zip(periods,periods[1:])):
        closure = set(src)
        for x in src:
            closure.update(y for z in list(closure) if (y:=intersect(x,z)) is not None)
        src = closure
    return sorted({x for x,m in src} or {0})


def active(roots,r):
    return sum(1<<k for k,v in enumerate(roots) if v is None or r%v[1]!=v[0])


class Cuts:
    def __init__(self,P):
        self.P = P
        self._mask = lru_cache(maxsize=None)(self._hit)
        self._base = lru_cache(maxsize=None)(self._fixed)
        self.measure = lru_cache(maxsize=None)(self._measure)
        self.gaps = defaultdict(set)
        for i,a in enumerate(P.g):
            for j,b in enumerate(P.g):
                if i!=j:
                    h = gcd(a-b,P.q)
                    self.gaps[h].add((P.z[i]-P.z[j])%h)

    def _hit(self,need,detectors):
        once = twice = 0
        for j,mask in enumerate(self.P.members):
            if detectors>>j&1:
                twice |= once&mask
                once |= mask
        return once if need==1 else twice

    def _fixed(self,family):
        # Bound for EVERY table that preserves pair agreement counts.
        # Same-address or old contact comparisons have constant status.
        # A nonconstant line can also meet another somewhere for every
        # allowed table. Two such meetings need not be simultaneous.
        P = self.P
        need,terms = P.form(family)
        upper = 0
        sure = []
        for j,(a,b,d,t) in enumerate(terms):
            if a==b:
                if t%P.q:
                    upper |= 1<<j
            else:
                upper |= 1<<j
                h = gcd(d,P.q)
                if self.gaps[h]=={(-t)%h}:
                    sure.append(j)
        static = self._mask(need,upper)
        stable = static
        for j in sure:
            stable &= self._mask(need,upper^(1<<j))
        return static,stable

    def literal(self,pos,index,mode):
        P = self.P
        family,r = divmod(pos,P.q)
        table = P.tables[index]
        need,terms = P.form(family)
        D = 0
        for j,(a,b,d,t) in enumerate(terms):
            if (P.z[table[a]]-P.z[table[b]]+t+d*(r+P.offset(index,mode,j)))%P.q:
                D |= 1<<j
        return self._mask(need,D)

    def _measure(self,family,index,mode):
        P = self.P
        table = P.tables[index]
        need,terms = P.form(family)
        roots = [root(d,P.z[table[a]]-P.z[table[b]]+t+d*P.offset(index,mode,j),P.q)
                 for j,(a,b,d,t) in enumerate(terms)]
        reps = phases(roots)
        live = P.all
        single = P.all
        upper = active([None if v!=(0,1) else v for v in roots],0)
        constant = self._mask(need,upper)
        for j,v in enumerate(roots):
            if v and v[1]>1:
                single &= self._mask(need,upper^(1<<j))
        single &= constant
        minimum = P.all.bit_count()
        for r in reps:
            hit = self._mask(need,active(roots,r))
            live &= hit
            minimum = min(minimum,hit.bit_count())
        static,stable = self._base(family)
        assert live&single==live and single&stable==single and stable&static==stable
        n = P.all.bit_count()
        feat = (n-live.bit_count(),n-static.bit_count(),n-stable.bit_count(),
                n-constant.bit_count(),n-single.bit_count(),n-minimum)
        return live,feat,len(reps),tuple(roots)

    def close(self):
        self._mask.cache_clear()
        self._base.cache_clear()
        self.measure.cache_clear()
