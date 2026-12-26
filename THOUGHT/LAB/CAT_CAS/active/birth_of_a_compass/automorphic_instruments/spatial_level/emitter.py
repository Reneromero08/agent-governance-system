"""Direct theta wave and analytically committed dilation polynomials.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test level descent and separate committed dilation rivals with spatial measurements
OFF-FRAME: holomorphic weight-one congruence cusp forms, common prefix and spatial access
"""
from shared import *
from functools import lru_cache
from math import isqrt,prod
from secrets import SystemRandom
from flint import arb_mat
from hashlib import sha256
PI=R.pi()
L=4096


def nextprime(n):
    for p in range(n+1,2*n):
        if all(p%j for j in range(2,isqrt(p)+1)):
            return p
    raise ValueError("prime")


def roster():
    p=[nextprime(L)]+[nextprime(x) for x in SCALE]
    spoof=[nextprime(4300+3000*j) for j in range(7)]
    need(len(set(p+spoof))==17,"directions")
    return p,spoof


def schedule():
    p,b=roster()
    order=list(range(len(p)+2))
    if "--check" in sys.argv:
        order=load("committed")["order"]
    else:
        SystemRandom().shuffle(order)
    need(sorted(order)==list(range(len(p)+2)),"permutation")
    M=max([D*prod(b)**3]+[D*q**3 for q in p])
    need(3*M.bit_length()+100<BITS,"grid")
    save("committed",dict(order=order,single=p,spoof=b,max_level=str(M),
                          construction="fixed signed analytic cofactors, first largest minor in magnitude"))
    print("maximum level bits",M.bit_length())


@lru_cache(None)
def coefficients(limit):
    i,F=next((i,F) for i,(d,F,order) in enumerate(load("../hidden_euler/secret")) if d==D)
    labels=load("../hidden_euler/basis")[i]["phase"][1]
    t=(R(5).sqrt()-1)/2
    raw={}
    for (a,b,c),h in zip(F,labels,strict=True):
        da,db=[(2,0),(0,1),(-1,-1)][h//5] if a!=1 else (1,0)
        for y in range(isqrt(4*a*limit//D)+1):
            u=isqrt(4*a*limit-D*y*y)
            for x in range(-((b*y+u)//(2*a)) if y else 1,(u-b*y)//(2*a)+1):
                n=a*x*x+b*x*y+c*y*y
                r=raw.setdefault(n,[0,0])
                r[0]+=da
                r[1]+=db
    need(raw[1]==[1,0] and raw.get(2,[0,0])==raw.get(3,[0,0])==[0,0],"normalization")
    if limit>=L:
        given=load("../outside_inventory/signal")["coefficients"]
        need(all(raw.get(n,[0,0])==v for n,v in enumerate(given,1)),"old prefix")
    return [(n,a+b*t) for n,(a,b) in sorted(raw.items()) if a or b]


def theta(z):
    q=(2*PI*C(-z.imag,z.real)).exp()
    u=abs(q)
    need(u<1,"disk")
    M=0 if u<R("1e-45") else max(1,int((R(96)/(2*PI*z.imag)).upper().ceil().unique_fmpz()))
    need(M<=500000,"direct sum cap")
    error=(M+1)*u**(M+1)/(1-u)**2
    tail=R(0,error.upper())
    ans=C(tail,tail)
    if M:
        width=isqrt(M)+1
        a=[C(1)]
        for j in range(width):
            a.append(q*a[-1])
        b=[C(1)]
        for j in range(width):
            b.append(b[-1]*a[-1])
        for n,c in coefficients(500000 if M>L else L):
            if n>M:
                break
            h,l=divmod(n,width)
            ans+=c*b[h]*a[l]
    return ans


def distortion(p,z):
    # P=1+X-X^2*2*Re(p^(-w))/p^5+X^3/p^5.
    p0=R(p)
    r=p0**C("2.5","-1.25")
    return theta(p*z)-(2*r.real*theta(p*p*z)-theta(p**3*z))/p**5


def cofactors(primes):
    columns=[[distortion(p,z) for z in point(D,R(39)/20)] for p in primes]
    A=[[part(z) for z in row] for row in zip(*columns)
       for part in (lambda u:u.real,lambda u:u.imag)]
    v=[(-1)**j*arb_mat([r[:j]+r[j+1:] for r in A]).det() for j in range(7)]
    j=max(range(7),key=lambda i:float(abs(v[i])))
    need(abs(v[j])>0 and all(abs(v[j])>abs(v[i]) for i in range(7) if j!=i),"rank")
    v=[x/abs(v[j]) for x in v]
    for row in A:
        u=sum(a*b for a,b in zip(row,v))
        need(u.contains(0) and abs(u)<R("1e-24"),"fixed spoof")
    return v


def emit():
    c=load("committed")
    p,b=c["single"],c["spoof"]
    v=cofactors(b)
    print("normalized cofactors",[float(x) for x in v],flush=True)
    def readings(H,t):
        cols=[]
        for z in point(H,t):
            # The original at D uses its bare theta sum. At latter scales use
            # Poisson only for the base, with independent direct copies.
            src=theta(z) if H==D else C(0,1)*theta(-1/(D*z))/(R(D).sqrt()*z)
            single=[distortion(q,z) for q in p]
            combo=sum(h*distortion(q,z) for h,q in zip(v,b))
            vals=[src]+[src+x for x in single]+[src+combo]
            col=[packed(vals[j]) for j in c["order"]]
            need(all(abs(value(x)-vals[j])<E/1000 for x,j in zip(col,c["order"])),"quantization")
            cols.append(col)
        return [list(row) for row in zip(*cols)]
    t=height(load("coin")["seed"])
    save("raw",dict(announced=readings(D,R(39)/20),fresh=[readings(H,t) for H in SCALE]))


if __name__=="__main__":
    if sys.argv[1]=="commit":
        schedule()
    else:
        emit()
