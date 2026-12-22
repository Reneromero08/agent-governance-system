"""Retrospective continuous handedness and arithmetic check conditional on the scale.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection geometry from unpaired field values and transfer to new arithmetic
OFF-FRAME: Gaussian parent, unit-invariant quadratic twists, calibrated coordinates and spatial values
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *
ctx.prec=320
pi=arb.pi()

def bounds():
    # Uniform in 3.74 <= H <= 3.76. Use only the crude Fourier bound.
    amp=der=arb(0)
    for i in range(1,9):
        for j in range(9):
            m=i*i+j*j
            if m>=81:
                continue
            b=2*pi*arb(m).sqrt()
            def cap(a):
                t=b*arb("3.74")*a.sin()
                need(t>1,"shift")
                return ((66*a-t).exp()*(pi/(2*(t-1))).sqrt()).upper()
            f=2*m*min(cap(arb(t)/100) for t in [6,38,70,110])
            amp+=4*f
            der+=f*(1+4*b*(1+arb(1)/10))
    a=arb(7)/5
    alias=2*amp*(2*pi*9*arb("0.376")*a.sinh()+8*a).exp()/((64*a).exp()-1)
    y=arb("3.74")
    tail=3*4*10**4*10**46*(-54*y).exp()/(1-(arb(11)/10)**4*(-6*y).exp())
    return der,alias+2*tail

def harmonics(v,shift,rad):
    def freq(m):
        e=arb(0,rad.upper())
        return sum(unpack(x)/10**34*acb(0,-2*pi*m*(i+shift)/64).exp()
                   for i,x in enumerate(v))/16+acb(e,e)
    z,w=freq(4),freq(8)
    return z,(w*z.conjugate()**2).imag

def read(n,y,hi,lo):
    der,err=bounds()
    diff=abs(100/(101*n*arb(str(y)))-arb(15)/4)
    need(diff<arb("0.01"),"registration range")
    z,a=harmonics(hi,0,err)
    w,b=harmonics(lo,arb(1)/3,err+diff*der)
    decided=not a.contains(0) and not b.contains(0)
    reverse=(a*b<0) if decided else None
    phase=(w/z.conjugate()).conjugate() if reverse else w/z
    options=[]
    for i in range(1,isqrt(n)+1):
        j=isqrt(n-i*i)
        if i*i+j*j==n and decided and phase.overlaps(acb(i,-j)**8/n**4):
            options.append([i,j])
    return dict(high=box(a),low=box(b),opposite=reverse,sum_zero=(a+b).contains(0),
                phase=rect(phase),options=options,fee=up(err+diff*der))

if __name__=="__main__":
    ns=["fit","held","boxes_fresh","boxes_test"]
    protect(ns,"invariant")
    out=[read(r["map"][3],h["y"],hi,lo) for r,h,hi,lo in zip(*map(get,ns),strict=True)]
    print("opposite",sum(bool(r["opposite"]) for r in out),"sum",sum(r["sum_zero"] for r in out),
          "unique",sum(len(r["options"])==1 for r in out),"fee",max(r["fee"] for r in out)/Z)
    record("invariant",out)
