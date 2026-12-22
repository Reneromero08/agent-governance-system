"""Finite local recurrence test without brightness, sign or an erasure list.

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


def integer(x):
    v=x.unique_fmpz()
    need(v is not None,"unresolved integer")
    return int(v)


def ask(row):
    q=(-2*R.pi()*400000/40000).exp()
    rem=2*2**14*q/(1-q*(R(3)/2)**14)
    need(4*rem<R("1e-18"),"cusp")
    a,b=[R(u)/10**9+R(0,"1.000000001e-9") for u in row]
    k,L=integer((2*a-b)/R(2).log()),integer(800000*R.pi()/(a-b))
    need(1<=k<=12 and 1<=L<=40000,"scale")
    return [k,L]


def coefficients(k,L,packet):
    def decode(j,pair):
        z=C(R(j)/128,R(4).log()/(2*R.pi()))
        raw=C(*(R(x)/2**160+R(0,R(2)**-160) for x in pair))
        return raw/(C(0,-R(L).sqrt())*z)**k
    half=[decode(j,pair) for j,pair in enumerate(packet)]
    need(len(half)==65 and all(half[j].imag.contains(0) for j in [0,-1]),"conjugation")
    f=C.dft(half+[v.conjugate() for v in half[-2:0:-1]])
    def alias(j):
        ratio=(R(j+256)/(j+128))**14/4**128
        need(ratio<1,"ratio")
        return 2*R(j+128)**14/4**128/(1-ratio)
    e=alias(1)
    need(e<R(".5") and not f[1].contains(0),"denominator")
    b=[0,1]
    for j in range(2,50):
        r=4**(j-1)*f[j]/f[1]
        err=2*(alias(j)+2*j**14*e)
        need(r.imag.contains(0) and err<R("1e-18"),"alias")
        b.append(integer(r.real+R(0,err.upper())))
    return b


def solve(k,L,packet):
    b=coefficients(k,L,packet)
    x=b[:]
    P=1
    square=1
    for p in (2,3,5,7):
        t=p**(k-1)
        u,v=b[p],b[p*p]
        possible=u*u<=4*t and u*u-v in [-t,0,t]
        if not possible:
            square*=p
        if possible and (p!=2 or b[8]==2*u*v-u**3):
            continue
        P*=p
        if u==0:
            chi=1 if v>0 else -1
        else:
            chi=1
        a,left=divmod(u,1-chi*p)
        need(not left and a*a<=4*t and v==u*a+chi*(p*p-1)*t,"reversal")
        for n in range(p,50,p):
            x[n]+=chi*p*a*x[n//p]
            if n%(p*p)==0:
                x[n]-=chi*p*p*t*x[n//(p*p)]
    need(L%(P*P)==0 and gcd(L//(P*P),P)==1,"level")
    return dict(k=k,L=L,P=P,square=square,dual=[b[2],b[4],b[8]],prefix=x[1:])


if __name__=="__main__":
    if sys.argv[1]=="ask":
        guard(["slopes"],"requests")
        save("requests",[ask(row) for row in load("slopes")])
    else:
        guard(["requests","relative"],"inferred")
        save("inferred",[solve(k,L,x) for (k,L),x in zip(load("requests"),load("relative"),strict=True)])
