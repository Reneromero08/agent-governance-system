"""Use independent plus-sector eigenprojectors and gamma kernels on brackets.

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
from winding import Plus
from paths import Space
from flint import acb as C
from math import prod
R=arb
ctx.prec=315
ctx.threads=1


def verify(b,cuts,trial):
    N=b["level"]
    s=Plus(N)
    d=len(s.basis)-1
    K=Mat([r for r,x in zip(eye(d+1).tolist(),s.bound.entries()) if not x])
    T=[K*s.action(n)*K.transpose() for n in range(1,145)]
    H=sum((a*T[p-1] for p,a in b["word"]),Mat(d,d))
    f=H.charpoly()
    s0=Space(N)
    H0=sum((a*s0.op(p) for p,a in b["word"]),Mat(d,d))
    M=-s0.fricke()
    need(H0.charpoly()==f,"sign pairing")
    roots=sorted((z.real for z,k in f.complex_roots() if k==1 and z.imag.contains(0)),key=float)
    need(len(roots)==d and all(x<y for x,y in zip(roots,roots[1:])),"root order")
    c=2*R.pi()/R(N).sqrt()
    q=(-c).exp()
    tail=4*q**145/(1-q)/c
    def project(h,x):
        # f(Z)/(Z-x), normalized by f'(x).
        a=arb_mat(d,d)
        I=arb_mat(eye(d))
        factor=R(0)
        for j in range(d,0,-1):
            factor=factor*x+R(f[j])
            a=a*arb_mat(h)+factor*I
        return a/trace(a)
    def kernel(t):
        s=C(1,t)
        return [C(c*n).gamma_upper(s)*(-s*(c*n).log()).exp() for n in range(1,145)]
    end=kernel(R("1.25"))
    out=[]
    for i,(x,r,ctrl) in enumerate(zip(roots,cuts,trial["rows"],strict=True)):
        need(f(x.lower().fmpq())*f(x.upper().fmpq())<=0,"isolation")
        sign=int(trace(project(H0,x)*arb_mat(M)).unique_fmpz())
        need(abs(sign)==1,"sign")
        P=project(H,x)
        a=[trace(P*arb_mat(t)) for t in T]
        def value(terms,step=1):
            z=sum(t*v for t,v in zip(terms[::step],a[::step]))
            return 2*(z.real if sign==1 else z.imag)+R(0,tail.upper())
        need(value(end)*r["end"]>0,"endpoint")
        omit=value(end,2)
        need(not omit.contains(0),"decoy")
        gap=[]
        for lo,hi,sense in r["brackets"]:
            lower,upper=Q(lo),Q(hi)
            v=value(kernel(R(lower)))*sense
            w=-value(kernel(R(upper)))*sense
            need(0<lower<upper<Q(5,4) and upper-lower<Q(1,10**8) and v>0 and w>0,"missed bracket")
            gap.append(dict(lo=lo,hi=hi,margin=min(float(v.lower()),float(w.lower()))))
        out.append(dict(index=i,brackets=gap,flip=bool(omit*r["end"]<0),sign=sign))
    return dict(N=N,rows=out)


records=[verify(b,c,t) for b,c,t in zip(load("signals"),load("brackets"),load("critical"),strict=True)]
for b in records:
    print(b["N"],sum(r["flip"] for r in b["rows"]),
          [float(Q(v["lo"])) for r in b["rows"] for v in r["brackets"]])
save("confirmed",records)
