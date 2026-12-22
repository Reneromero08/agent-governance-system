"""Audit by coefficient cuts, eta recurrence and a shifted Mellin split.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: detect interacting prime directions by finite differences and transfer the cut
OFF-FRAME: bounded multiaffine integer dilation family, five primes, one unused axis, deleted series oracle
"""
import sys
from pathlib import Path
from itertools import combinations
from functools import cache
from math import prod
from flint import acb,arb,ctx
base=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(base/"two_masks"))
from observe import read,save,guard,need
ctx.prec=416

from math import gcd
from collections import Counter
ctx.prec=480
P=(2,3,5,7,11)
D=prod(P)
pairs=list(combinations(P,2))
divs=[n for n in range(1,D+1) if D%n==0]
masks=[(p,) for p in P]+pairs
S=(acb(7)/6,acb(50,191)/100,acb(37,261)/100)
K=1700


@cache
def series(N):
    ds={24:[2,4,6,12],32:[4,8]*2,36:[6]*4}[N]
    a=[0]*(K+1)
    for d in ds:
        for i in range(d,K+1,d):
            for j in range(i,K+1,i):
                a[j]-=i
    f=[0,1]
    for j in range(2,K+1):
        z=sum(a[i]*f[j-i] for i in range(1,j))
        need(z%(j-1)==0,"integrality")
        f.append(z//(j-1))
    return f


def char(n,b):
    return [acb(0),acb(1),acb(0,b),acb(0,-b),acb(-1)][n%5]


@cache
def values(N,b,j):
    # Shift the split away from the Fricke fixed point.
    g=2*arb.pi()/(arb(25*N).sqrt())
    s=S[j]
    f=series(N)
    def gauss(sign):
        return sum(char(i,b)*acb(0,2*arb.pi()*sign*i/5).exp() for i in range(5))
    eps=char(-N,b)*gauss(1)/gauss(-1).conjugate()
    need(abs(eps).contains(1),"root")
    def side(t,v,sign):
        total=acb(0)
        for n in range(1,K):
            if not f[n] or n%5==0:
                continue
            y=acb(n*g)
            total+=f[n]*char(n,b*sign)/arb(n).sqrt()*(y*t).gamma_upper(v+arb(1)/2)/y**v
        x=K*g*t
        ratio=(arb(K+1)/K)**3*(-g*t).exp()
        need(x>4 and ratio<1 and g<1,"tail")
        tail=2*K**2*x*(-x).exp()/(g**2*(1-ratio))
        e=arb(0,tail.upper())
        return total+acb(e,e)
    L=(side(arb(6)/5,s,1)+eps*side(arb(5)/6,1-s,-1))*acb(g)**s/(s+arb(1)/2).gamma()
    local={}
    for p in P:
        u=char(p,b)*acb(p)**(-s)
        local[p]=1-f[p]*u/arb(p).sqrt()+(u*u if N%p else 0)
    return L,local


@cache
def var(d,j):
    return (acb(d).log()*(arb(1)/2-S[j])).exp()


def at(N,b,terms,j,mask):
    L,local=values(N,b,j)
    return L*prod(local[p] for p in mask)*sum(a*var(d,j) for d,a in terms if gcd(d,prod(mask))==1)


def cuts(terms):
    c=dict(terms)
    need(c[1]==1 and len(c)==len(terms) and all(d in divs and 0<abs(h)<=2 for d,h in terms),"cap")
    need(any(all(d%p for d in c) for p in P),"unused")
    v=lambda n:c.get(n,0)
    good=[t for t in divs if 1<t<D and all(v(d)==v(gcd(d,t))*v(gcd(d,D//t)) for d in divs)]
    return [[p,q] for p,q in pairs if not any(t%p==0 and t%q for t in good)]


def compare(tick,y):
    need(abs(acb(*tick)/10**87-y)<arb("1e-80"),"raw measurement")


def controls():
    # Exact alias M=1-2*x2 at s=3/2, with x2=1/2.
    need(cuts([[1,1],[15,1],[30,-2]])==[[2,3],[2,5],[3,5]],"true block")
    need(1-2*(arb(1)/2)==0 and abs(1-2*var(2,0))>0,"alias")
    # Sibling worlds agree coefficientwise on all nonempty deletions.
    t=[[[1,1],[D,h]] for h in [-1,1]]
    for m in divs[1:]:
        need(all([(d,a) for d,a in u if gcd(d,m)==1]==[(1,1)] for u in t),"twins")
    for j in range(3):
        need(abs(at(24,1,t[0],j,())-at(24,1,t[1],j,()))>arb("1e-5"),"separated")
    return dict(alias_edge=[3,5],alias_lost=True,identical_masks=len(divs)-1,distinct_full=3)


def audit():
    keys,gas,choices,replies,predictions=map(read,["keys","gas","requests","reply","predictions"])
    need(len(keys)==152,"roster")
    static={e:0 for e in pairs}
    chosen=Counter()
    stars=Counter()
    nlinks=0
    maps=0
    correct=0
    worst=arb(0)
    for key,opening,r,answers,pred in zip(keys,gas,choices,replies,predictions,strict=True):
        N,b,terms=key
        edges=cuts(terms)
        maps+=int(edges==r["linked"])
        nlinks+=len(edges)
        stars[r["stars"]]+=1
        u,v=r["ask"]
        chosen[u,v]+=1
        need([u,v]==next(list(e) for e in pairs if list(e) not in edges),"edge choice")
        for m,t in zip(masks,opening,strict=True):
            compare(t,at(*key,0,m))
        for j,row,guess in zip((1,2),answers,pred,strict=True):
            h={m:at(*key,j,m) for m in masks}
            for m,t in zip([(u,),(v,),(u,v)],row,strict=True):
                compare(t,h[m])
            F=at(*key,j,())
            error=abs(F-acb(*guess)/10**60)
            worst=worst.max(error)
            correct+=int(error<arb("1e-50"))
            for p,q in pairs:
                need(abs(h[p,q])>0,"baseline pole")
                err=abs(F-h[p,]*h[q,]/h[p,q])
                need(err<arb("1e-50") or err>arb("1e-50"),"control undecided")
                static[p,q]+=int(err<arb("1e-50"))
    def table(count):
        return {str(k):count[k] for k in sorted(count)}
    return dict(maps=maps,linked=nlinks,stars=table(stars),chosen=table(chosen),answers=correct,
                raw=len(keys)*21,worst_below_2e_60=bool(worst<arb("2e-60")),fixed=table(static),
                best_fixed=max(static.values()),controls=controls())


if __name__=="__main__":
    out=audit()
    print(out)
    save("results",out,"--check" in sys.argv)
    need(out["maps"]==152 and out["answers"]==304 and out["best_fixed"]<304,"falsified")
