"""Recover by formal division of two views. No degree, trace, determinant or loss bound.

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


def arc(w,k=0,L=1):
    half=[]
    for j,pair in enumerate(w):
        z=C(R(j)/128,R(4).log()/(2*R.pi()))
        v=C(*(R(a)/2**160+R(0,R(2)**-160) for a in pair))
        half.append(v/(C(0,-R(L).sqrt())*z)**k if k else v)
    need(len(half)==65 and all(half[j].imag.contains(0) for j in [0,-1]),"half")
    d=C.dft(half+[x.conjugate() for x in half[-2:0:-1]])
    def bound(j):
        return 4*R(j+128)**14/4**128
    need(bound(1)<R(".5") and (R(2)**14)/4**128<R(".5") and not d[1].contains(0),"tail")
    a=[0,1]
    for j in range(2,50):
        y=d[j]*4**(j-1)/d[1]
        err=2*(bound(j)+2*j**14*bound(1))
        need(y.imag.contains(0),"phase")
        u=(y.real+R(0,err.upper())).unique_fmpz()
        need(u is not None,"coefficient")
        a.append(int(u))
    return a


def reconcile(b,h):
    a=[0]+[1]*(len(b)-1)
    defects=[]
    for p in range(2,len(b)):
        if any(p%j==0 for j in range(2,isqrt(p)+1)):
            continue
        r,e,f=[1],[1],[1]
        j=1
        while p**j<len(b):
            r.append(b[p**j]-sum(h[p**i]*r[j-i] for i in range(1,j+1)))
            v=sum(r[i]*p**(j-i)*e[j-i] for i in range(1,j+1))
            q,rem=divmod(v,1-p**j)
            need(not rem,"nonintegral correction")
            e.append(q)
            f.append(sum(h[p**i]*e[j-i] for i in range(j+1)))
            j+=1
        if any(r[1:]):
            defects.append([p,next(i for i in range(1,j) if r[i])])
            need(not any(h[p**i] for i in range(1,j)),"partial mask")
        for n in range(p,len(a),p):
            m=n
            i=0
            while m%p==0:
                m//=p
                i+=1
            a[n]*=f[i]
    return dict(visible=defects,parent=a[1:],direct=h[1:])


if __name__=="__main__":
    guard(["requests","relative","high"],"paired")
    rows=zip(load("requests"),load("relative"),load("high"),strict=True)
    save("paired",[reconcile(arc(b,k,L),arc(h)) for (k,L),b,h in rows])
