"""Scale and arithmetic reader. No source table, eta functions or forward coefficients.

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


def unit(x,label):
    y=x.unique_fmpz()
    need(y is not None,label)
    return int(y)


def locate(packet):
    # 2 n^14 bound on the normalized dual. Logs are reliable at all three points.
    q=(-2*R.pi()*400000/40000).exp()
    rem=2*2**14*q/(1-q*(R(3)/2)**14)
    need(2*rem<R("1e-19"),"cusp")
    x=[R(r[1])/10**9+R(0,"1.000000001e-9") for r in packet]
    a,b=x[1]-x[0],x[2]-x[1]
    k=unit((2*a-b)/R(2).log(),"weight")
    L=unit(800000*R.pi()/(a-b),"scale")
    need(1<=k<=12 and 0<L<=40000,"range")
    P=unit((k*(400000/R(L).sqrt()).log()-800000*R.pi()/L-x[0]).exp(),"magnitude")
    need(P>0 and not L%(P*P),"integrality")
    N=L//(P*P)
    need(gcd(N,P)==1 and all(P%(j*j) for j in range(2,isqrt(P)+1)),"prime promise")
    s=packet[0][0]
    need(abs(s)==1 and all(r[0]==s for r in packet),"sign")
    return dict(weight=k,scale=L,leading=s,loss=P,parent=N,request=L)


def recover(t,packet):
    k,L,P=t["weight"],t["scale"],t["loss"]
    def unscale(j,b):
        z=C(R(j)/128,R(4).log()/(2*R.pi()))
        raw=C(*(R(a)/2**148+R(0,R(2)**-148) for a in b))
        return raw*P*t["leading"]/(C(0,-R(L).sqrt())*z)**k
    arc=[unscale(j,b) for j,b in enumerate(packet)]
    need(len(arc)==65 and arc[0].imag.contains(0) and arc[-1].imag.contains(0),"symmetry")
    wave=C.dft(arc+[x.conjugate() for x in arc[-2:0:-1]])
    coeff=[0]
    for j in range(1,50):
        u=wave[j]*4**j/128
        ratio=(R(j+256)/(j+128))**14/4**128
        tail=2*R(j+128)**14/4**128/(1-ratio)
        need(u.imag.contains(0) and tail<R("1e-39"),"alias")
        coeff.append(unit(u.real+R(0,tail.upper()),"dual"))
    need(coeff[1]==1,"normalization")
    factors=[]
    x=coeff[:]
    for p in range(2,P+1):
        if P%p or any(p%d==0 for d in range(2,isqrt(p)+1)):
            continue
        need(p*p<len(x),"missing square")
        choices=[]
        for chi in [-1,1]:
            r=1-chi*p
            a,rem=divmod(coeff[p],r)
            if rem or a*a>4*p**(k-1):
                continue
            if r*a*a+chi*(p*p-1)*p**(k-1)==coeff[p*p]:
                choices.append((chi,a))
        need(len(choices)==1,"local ambiguity")
        chi,a=choices[0]
        factors.append([p,chi,a])
        for n in range(p,len(x),p):
            x[n]+=chi*p*a*x[n//p]
            if n%(p*p)==0:
                x[n]-=chi*p**(k+1)*x[n//(p*p)]
    need(all(x[p]==a and x[p*p]==a*a-chi*p**(k-1) for p,chi,a in factors),"inversion")
    return dict(local=factors,epsilon=t["leading"]*prod(s for p,s,a in factors),dual=coeff[1:],parent=x[1:])


if __name__=="__main__":
    if sys.argv[1]=="scale":
        guard(["logs"],"centers")
        save("centers",[locate(p) for p in load("logs")])
    else:
        guard(["centers","arc"],"coefficients")
        save("coefficients",[recover(t,p) for t,p in zip(load("centers"),load("arc"),strict=True)])
