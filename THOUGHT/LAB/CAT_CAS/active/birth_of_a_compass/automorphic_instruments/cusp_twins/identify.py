"""Search a product grammar only after the independent arithmetic fit.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate a changed reflection scale from genuine local loss and predict an intact critical value
OFF-FRAME: normalized real modular waves, integer dual expansions, good prime erasures and a separate balanced product model
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,need,load,save
from flint import arb as R,acb as C,ctx
from math import isqrt,gcd,prod
ctx.prec=245
ctx.threads=1
from functools import lru_cache
from flint import fmpz_poly as F


@lru_cache(None)
def factors(d):
    return [p for p in range(2,d+1) if d%p==0 and all(p%j for j in range(2,isqrt(p)+1))]


@lru_cache(None)
def kr(a,m):
    return prod((0 if a%p==0 else 1 if pow(a,(p-1)//2,p)==1 else -1) for p in factors(m))


def partitions(n,l,start=1):
    if not l:
        if not n:
            yield []
    else:
        for j in range(start,1+n//l):
            for r in partitions(n-j,l-1,j):
                yield [j]+r


@lru_cache(None)
def pent(d,H):
    c=[1]+[0]*(H-1)
    j=1
    while d*j*(3*j-1)//2<H:
        for n in [d*j*(3*j-1)//2,d*j*(3*j+1)//2]:
            if n<H:
                c[n]=(-1)**j
        j+=1
    return F(c)


def qseries(parts,m,H):
    poly=F([1])
    for j in parts:
        poly=(poly*pent(j,H)).truncate(H)
    return [int(poly[n-1])*kr(n,m) for n in range(1,H+1)]


@lru_cache(None)
def balanced(k):
    for_test=[]
    for u in partitions(24,2*k):
        N=u[0]*u[-1]
        if all(a*b==N for a,b in zip(u,reversed(u))):
            for_test.append((N,u))
    return for_test


def identify(center,ary):
    k=center["weight"]
    solutions=[]
    for B,u in balanced(k):
        m=isqrt(center["parent"]//B)
        if not m or B*m*m!=center["parent"] or gcd(B,m)>1 or m%2==0 or prod(factors(m))!=m:
            continue
        if qseries(u,m,49)==ary["parent"]:
            solutions.append(dict(B=B,terms=u,twist=m))
    need(solutions,"incomplete grammar")
    return solutions


def integral(N,k,eps,a):
    h=R(k)/2
    c=2*R.pi()/R(N).sqrt()
    s=C(h,"1.25")
    H=len(a)
    # j starts at 1. y^(h-1) <= exp(h(y-1)) on y>=1.
    ratio=(-c).exp()*(R(H+2)/(H+1))**7
    err=4*R(H+1)**7*(-c*(H+1)).exp()/((c*(H+1)-h)*(1-ratio))
    need(ratio<1 and c*(H+1)>h and err<R("1e-25"),"tail")
    z=sum(v*C(c*j).gamma_upper(s)*(-s*(c*j).log()).exp()
          for j,v in enumerate(a,1) if v)
    e=R(0,err.upper())
    return (s*c.log()).exp()/s.gamma()*(z+eps*z.conjugate()+C(e,e))


def forecast(b,t):
    cases=identify(b,t)
    ans=[]
    k,N=b["weight"],b["parent"]
    for g in cases:
        m=g["twist"]
        H=max(256,25*(isqrt(N)+1))
        a=qseries(g["terms"],m,H)
        v=integral(N,k,t["epsilon"],a)
        v0=integral(g["B"],k,1,qseries(g["terms"],1,256)) if m!=1 else v
        def pair(w):
            return [z.str(42,more=True) for z in (w.real,w.imag)]
        ans.append(dict(**g,fresh=a[49:256],value=pair(v),base=pair(v0)))
    return ans


if __name__=="__main__":
    guard(["centers","coefficients"],"answers")
    out=[forecast(b,t) for b,t in zip(load("centers"),load("coefficients"),strict=True)]
    print("candidates",list(map(len,out)),flush=True)
    save("answers",out)
