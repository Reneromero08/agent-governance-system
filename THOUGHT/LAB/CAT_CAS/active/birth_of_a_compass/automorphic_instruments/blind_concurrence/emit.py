"""Construct masked complex cusp waves, separately from the observer.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer complex Euler factors before testing scalar reflection
OFF-FRAME: known primes, at most two exceptional masks, supplied degree cap and gamma family
"""
import sys,json
from pathlib import Path
from functools import cache
from itertools import combinations
from flint import arb,acb,ctx,acb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import read,save,guard,need,signal
ctx.prec=204

from flint import fmpz_poly
from secrets import SystemRandom
from math import isqrt

FACTORS={1:[1]*24,11:[1,1,11,11],14:[1,2,7,14],15:[1,3,5,15]}
P=[2,3,5,7,11,13,17]
S=[acb(arb(1)/2,arb(n)/10) for n in (4,14,26)]+[acb(arb(n)/100,arb(191)/100) for n in (37,63)]


def panel():
    return [[N,q,b,m] for N in FACTORS for q,b in [(1,0),(5,1),(5,-1),(13,4),(13,-4)]
            if q==1 or N%q for m in (1,35,36,-36)]


@cache
def series(N):
    # Pentagonal series product. First exponent sum(factors)/24=1.
    f=fmpz_poly([0,1])
    for d in FACTORS[N]:
        a=[0]*1301
        for j in range(-40,41):
            h=d*j*(3*j-1)//2
            if h<len(a):
                a[h]=(-1)**abs(j)
        f=f.mul_low(fmpz_poly(a),1301)
    return [int(f[j]) for j in range(1301)]


@cache
def arithmetic(N,q,b):
    ch=[acb(1)]
    if q>1:
        ch=[acb(0)]*q
        for j in range(q-1):
            ch[pow(2,j,q)]=acb(0,2*arb.pi()*b*j/(q-1)).exp()
    tau=sum(x*acb(0,2*arb.pi()*j/q).exp() for j,x in enumerate(ch))
    eps=ch[N%q]*tau**2/q
    need(abs(eps).contains(1),"root")
    k=len(FACTORS[N])//2
    f=series(N)
    a=[acb(0)]+[ch[j%q]*f[j]/(arb(j).sqrt()*j**(k//2-1)) for j in range(1,len(f))]
    return a,eps,k


@cache
def value(N,q,b,j):
    a,eps,k=arithmetic(N,q,b)
    s=S[j]
    r=arb(k-1)/2
    g=2*arb.pi()/(q*arb(N).sqrt())
    size=18*q*(isqrt(N)+1)+38
    need(size<len(a),"series")
    def upper(v,dual):
        x=g*size
        ratio=(arb(size+1)/size)**(k//2+1)*(-g).exp()
        need(ratio<1 and x>k,"tail")
        error=2*size*x**(k//2)*(-x).exp()/(1-ratio)
        z=arb(0,error.upper())
        return sum((a[n].conjugate() if dual else a[n])*acb(n)**(-v)*acb(n*g).gamma_upper(v+r)
                   for n in range(1,size) if not a[n].is_zero())+acb(z,z)
    first=upper(s,False)
    second=first.conjugate() if j<3 else upper(1-s,True)
    return (first+eps*acb(g)**(2*s-1)*second)/(s+r).gamma()


def reading(key,p,j):
    N,q,b,m=key
    s=S[j]
    a,_,_=arithmetic(N,q,b)
    u=acb(p)**(-s)
    out=value(N,q,b,j)*(1-a[p]*u+(a[p]**2-a[p*p])*u*u)
    if abs(m)%p:
        if m==35:
            out*=1-acb(35)**(arb(1)/2-s)
        if abs(m)==36:
            t=acb(6)**(arb(1)/2-s)
            out*=1+t*(1 if m>0 else -1)/3+t*t
    z=[int((x.mid()*10**24).floor().unique_fmpz()) for x in (out.real,out.imag)]
    need(abs(out-acb(*z)/10**24)<arb("1e-18"),"disk")
    return z


if __name__=="__main__":
    replay="--check" in sys.argv
    if sys.argv[1]=="opening" and not replay:
        keys=panel()
        SystemRandom().shuffle(keys)
        save("keys",keys,False)
    keys=read("keys")
    need(len(keys)==72 and sorted(keys)==sorted(panel()),"keys")
    if sys.argv[1]=="opening":
        save("gas",[[[reading(key,p,j) for j in range(3)] for p in P] for key in keys],replay)
    elif sys.argv[1]=="reply":
        save("reply",[[reading(key,p,3) for p in r["ask"]] for key,r in zip(keys,read("requests"),strict=True)],replay)
    else:
        raise ValueError("stage")
