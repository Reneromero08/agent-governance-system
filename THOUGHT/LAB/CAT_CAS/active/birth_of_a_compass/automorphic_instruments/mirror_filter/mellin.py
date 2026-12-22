"""Direct log-height quadrature with the opposite symbol presentation.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import *
from paths import Space
from winding import Plus
from flint import acb as C
from math import prod
ctx.prec=410
ctx.threads=1
R=arb
def unpack(z):
    return C(*map(R,z))


def errors(c):
    # Both transforms, including a factor u for the central derivative.
    a=c*R(".8").cos()
    B=2*6*2/(1-(-a).exp())**2*(-a).exp()*(1/a+1/a**2)
    alias=2*B/((2*R.pi()*16*R(".8")).exp()-1)
    x=(R(81)/16).exp()
    # Dominating positive sequence 24 y^2 exp(-cy), y=exp(k/16).
    ratio=(R(2)/16-c*x*((R(1)/16).exp()-1)).exp()
    need(ratio<1 and 1/(1-(-c*x).exp())**2<2,"mesh")
    mesh=24*x*x*(-c*x).exp()/(16*(1-ratio))
    q=(-c).exp()
    tail=2*6*6*2*145*q**145/(1-q*146/145)
    e=(alias+mesh+tail).upper()
    need(e<R("1e-19"),"tail budget")
    return R(0,e)


def evaluate(b,target):
    N=target["N"]
    need(N==b["level"],"level")
    s=Plus(N)
    d=len(s.basis)-1
    K=Mat([r for r,x in zip(eye(d+1).tolist(),s.bound.entries()) if not x])
    coeff=[K*s.action(n)*K.transpose() for n in range(1,145)]
    H=sum((a*coeff[p-1] for p,a in b["word"]),Mat(d,d))
    f=H.charpoly()
    roots=sorted((x.real for x,m in f.complex_roots() if m==1 and x.imag.contains(0)),key=float)
    need(len(roots)==d and all(x<y for x,y in zip(roots,roots[1:])),"labels")
    for x in roots:
        need(f(x.lower().fmpq())*f(x.upper().fmpq())<=0,"root")
    # Independent path value for the central sign.
    s0=Space(N)
    H0=sum((a*s0.op(p) for p,a in b["word"]),Mat(d,d))
    need(H0.charpoly()==f,"pair")
    M=-s0.fricke()
    tau=Mat([[trace(H**j*t) for t in coeff]+[trace(H0**j*M)] for j in range(d)])
    V=arb_mat([[prod([x]*j) for x in roots] for j in range(d)])
    rows=V.solve(arb_mat(tau)).tolist()
    t=C(1,"1.25")
    c=2*R.pi()/R(N).sqrt()
    scale=(c.log()*t).exp()/t.gamma()
    err=errors(c)
    mesh=[R(i)/16 for i in range(81)]
    def kernel(u):
        y=u.exp()
        q=(-c*y).exp()
        return [y*q**n for n in range(1,145)]
    A=arb_mat([r[:-1] for r in rows])*arb_mat([kernel(u) for u in mesh]).transpose()
    linear=list(map(unpack,target["linear"]))
    simple=0
    gap=R(10)
    worst=R(0)
    slope_min=R(10)
    for a,wave,result in zip(rows,A.tolist(),target["rows"],strict=True):
        eps=int(a[-1].unique_fmpz())
        need(abs(eps)==1,"sign")
        z=sum(v*((t-1)*u).exp()/(16 if j else 32) for j,(u,v) in enumerate(zip(mesh,wave)))
        ell=scale*(z+eps*z.conjugate()+C(err,err))
        reconstruct=sum(x*y for x,y in zip(a[:2*d:2],linear,strict=True))
        for other in (unpack(result["value"]),reconstruct):
            need(other.overlaps(ell),"disjoint values")
            worst=max(worst,abs(other-ell).upper())
        gap=min(gap,abs(ell-unpack(result["omit"])).lower())
        if eps==-1:
            deriv=c*(sum(v*u/8 for u,v in zip(mesh,wave))+err)
            pred=R(result["slope"])
            need(pred.overlaps(deriv),"derivative")
            worst=max(worst,abs(deriv-pred).upper())
            slope_min=min(slope_min,abs(deriv).lower())
            simple+=int(not deriv.contains(0))
    return dict(N=N,rows=d,simple=simple,smallest_slope=float(slope_min),
                maxdiff=float(worst),mincontrol=float(gap),Mellin_error=float(err.rad()))


if __name__=="__main__":
    need(Path("analytic.sha256").is_file(),"forecast missing")
    results=[]
    for x,y in zip(load("signals"),load("critical"),strict=True):
        results.append(evaluate(x,y))
        print(results[-1],flush=True)
    save("mellin",results)
    need(all(a["maxdiff"]<1e-8<a["mincontrol"] for a in results),"critical result")
