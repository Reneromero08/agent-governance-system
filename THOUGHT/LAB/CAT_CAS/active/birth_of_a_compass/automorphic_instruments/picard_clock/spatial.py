"""A continued real value from the fourth spatial line, without a right-side gas input.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *

from math import factorial
ctx.prec=512
pi=arb.pi()
step=80

def quadrature(n):
    # j starts at 1. Keep exp(-4 Y) or exp(-5 Y) outside the shell sum.
    width=arb(3)/5
    need(2*pi*width.cos()>arb("4.8") and 2*pi>6,"strip")
    def constant(a):
        start=80
        total=sum((j+1)**(n+3)*(-a*j).exp() for j in range(1,start))
        ratio=(arb(start+2)/(start+1))**(n+3)*(-a).exp()
        need(ratio<1,"ratio")
        total+=(start+1)**(n+3)*(-a*start).exp()/(1-ratio)
        return 1200*10**46*total
    integral=2*constant(arb("0.8"))*factorial(n+6)/arb(4)**(n+7)
    strip=2*integral/((2*pi*width*step).exp()-1)
    need((arb(9)/2).exp()>90 and n+6<90,"truncation")
    edge=2*constant(arb(1))*90**(n+6)*arb(-450).exp()/4
    need(strip+edge<arb("1e-21"),"integration price")
    return arb("1e-21")

def calculate(data,n):
    r=arb(data["center"])
    need(n>0 and n%4==0 and r>64 and r<65,"parameters")
    scale=(pi*r/2).exp()
    need(scale<10**46,"kernel scale")
    groups={}
    for a,b,l,h in data["rows"]:
        m=a*a+b*b
        c=arb(l).union(arb(h))/data["scale"]
        copies=1 if not b or a==b else 2
        groups[m]=groups.get(m,arb(0))+copies*c*int((acb(a,b)**n).real.unique_fmpz())
    need(groups[1]==1 and len(groups)==172,"normalization")
    coeff={m:2*pi*arb(m).sqrt() for m in groups}
    angles=[(arb(j)/100,(arb(j)/100).sin()) for j in (2,6,16,38,70,110,140)]
    def K(x):
        if x>160:
            return arb(0,(arb(10**46)*(-x).exp()).upper())
        f=acb(x).bessel_k(acb(0,r))
        need(f.imag.contains(0),"K")
        derivative=[]
        for a,s in angles:
            t=x*s
            derivative.append(((66*a-t).exp()*(a*(pi/(2*t)).sqrt()+1/t)).upper())
        return scale*f.real+arb(0,(min(derivative)*arb("1e-10")).upper())
    def harmonic(u):
        y=u.exp()
        t=2*pi*y*angles[5][1]
        first=1200*23**(n+3)*(66*angles[5][0]-22*t).exp()*(pi/(44*t)).sqrt()
        ratio=(arb(24)/23)**(n+3)*(-t).exp()
        need(ratio<1,"shells")
        wave=sum(groups[m]*K(coeff[m]*y) for m in groups)
        return y**(n+1)*(wave+arb(0,(first/(1-ratio)).upper()))
    integral=harmonic(arb(0))
    for j in range(1,9*step//2+1):
        u=arb(j)/step
        integral+=2*(6*u).cosh()*harmonic(u)
    integrated=integral/step+arb(0,quadrature(n).upper())
    R=r+arb(0,arb("1e-10").upper())
    prod=acb(n-5,R)/2
    M=(pi*R/2).exp()*abs(prod.gamma())**2/(4*pi**(n-5))
    return integrated/M

if __name__=="__main__":
    protect(["fourth","../picard_raw/secret"],"left")
    result=calculate(get("fourth"),get("../picard_raw/secret")["n"])
    need(result>0,"real value")
    lo=int(result.lower().floor().unique_fmpz())
    hi=int(result.upper().ceil().unique_fmpz())
    print("continued",lo,hi)
    record("left",[lo,hi])
