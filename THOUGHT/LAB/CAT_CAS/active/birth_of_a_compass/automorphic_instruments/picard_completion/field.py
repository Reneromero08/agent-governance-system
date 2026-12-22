"""Compute spatial grids only. The sender knows the harmonic, without reflection folding.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the completion shift from independent gas and unfolded spatial measurements
OFF-FRAME: full Gaussian inputs, fixed pure harmonic, certified cusp windows
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *
from secrets import SystemRandom
import source
ctx.prec=576
pi=arb.pi()
N=64
source.files=[("../picard_clock/odd","../picard_clock/fourth",2+1j),("odd","even",2+1j)]
angles=[(arb(j)/100,(arb(j)/100).sin()) for j in (2,6,16,38,70,110,140)]

def kernel(r):
    scale=(pi*r/2).exp()
    need(r>64 and r<65 and scale<10**46,"range")
    def K(x):
        if x>205:
            return arb(0,(arb(10**46)*(-x).exp()).upper())
        f=acb(x).bessel_k(acb(0,r))
        need(f.imag.contains(0),"K")
        d=[]
        for a,s in angles:
            t=x*s
            d.append(((66*a-t).exp()*(a*(pi/(2*t)).sqrt()+1/t)).upper())
        return scale*f.real+arb(0,(min(d)*arb("1e-10")).upper())
    return K

def reflect_error(y,h):
    # Shell [j,j+1), two copies per octant point, |c| <= sqrt(2) rho^2.
    a=arb(11)/10
    t=2*pi*y*a.sin()
    base=3*y**(h+1)*23**(h+4)*(66*a-22*t).exp()*(pi/(44*t)).sqrt()
    ratio=(arb(24)/23)**(h+4)*(-t).exp()
    need(ratio<1,"shells")
    return (base/(1-ratio)).upper()

def build(i,h,sign):
    raw=get(source.files[i][0])
    K=kernel(arb(raw["center"]))
    val,c2=source.energy(i)
    coef={}
    for m in range(1,485):
        z=acb(0)
        for w in source.reps(m):
            c,d=val(w)
            z+=(c+sign*d)*(acb(w.conjugate())**h)
        if m==2:
            z=acb(z.real.intersection(c2*(-1)**(h//4)*2**(h//2)))
        if not z.is_zero():
            coef[m]=z
    need(len(coef)==172 and coef[1]==1,"coefficients")
    freq={m:2*pi*arb(m).sqrt() for m in coef}
    small=[m for m in coef if m<=100]
    nodes=[]
    pair=[]
    for j in range(-3*N,9*N//2+1):
        y=(arb(j)/N).exp()
        factor=y**(h+1)
        z=sum(coef[m]*K(freq[m]*y) for m in small)
        nodes.append(rect(factor*z))
        if abs(j)==(4 if i==0 else 8):
            z+=sum(coef[m]*K(freq[m]*y) for m in coef if m>100)
            e=arb(0,reflect_error(y,h))
            pair.append(rect(factor*z+acb(e,e)))
    need(len(pair)==2,"reflection")
    print("grid",i,len(nodes),len(small),flush=True)
    return dict(nodes=nodes,pair=pair)

if __name__=="__main__":
    if "--check" in sys.argv:
        key=get("setting")
    else:
        rng=SystemRandom()
        key=dict(h=rng.choice([4,8,12,16]),sign=[rng.choice([-1,1]) for _ in range(2)])
    need(key["h"] in (4,8,12,16) and len(key["sign"])==2 and all(abs(v)==1 for v in key["sign"]),"draw")
    record("setting",key)
    for i,v in enumerate(key["sign"]):
        record("grid"+str(i),build(i,key["h"],v))
