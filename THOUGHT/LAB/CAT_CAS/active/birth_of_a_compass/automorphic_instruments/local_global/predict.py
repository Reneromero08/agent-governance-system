"""Use the chosen leaf to predict prime shells and two infinite Dirichlet values.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs
"""
from base import *


def series(a,b,c):
    d=4*a*c-b*b
    need(b<a<c and 5*a*a<d<10*a*a,"analytic bound")
    rho=2*R.pi()/R(d).sqrt()
    m=max(10,isqrt(8192//a))
    coeff=Counter()
    radial=Counter()
    for x in range(-m,m+1):
        for y in range(-m,m+1):
            n=a*x*x+b*x*y+c*y*y
            if n:
                coeff[n]+=1
                if max(abs(x),abs(y))<=10:
                    radial[n]+=1
    need(R.pi()/R(10).sqrt()>R(".99"),"decay")
    ans=[]
    for s in (C(6,2),C(".5","1.25")):
        h=1/(s-1)-1/s
        for n,u in radial.items():
            t=C(n*rho)
            if t.real>120:
                continue
            h+=u*(t.gamma_upper(s)*t**(-s)+t.gamma_upper(1-s)*t**(s-1))
        h+=C(R(0,"1e-25"),R(0,"1e-25"))
        value=h*R.pi()**s/s.gamma()
        ans.append([v.str(44,more=True) for v in (value.real,value.imag)])
    return dict(form=[a,b,c],prime=[coeff[n] for n in shells],values=ans)


def choose(p,bits):
    t=p["tree"]
    for v in bits:
        t=t["yes" if v else "no"]
    return series(*t["form"])


if __name__=="__main__":
    guard(["policy","bits"],"sealed")
    result=[choose(p,b) for p,b in zip(load("policy"),load("bits"),strict=True)]
    save("sealed",result)
    print("predicted",len(result),flush=True)
