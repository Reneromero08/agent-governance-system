"""Whole-line log-height quadrature of the fourth spatial harmonic.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error mellin.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, spatial Mellin integral and critical axis
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
import hashlib
import json
from math import factorial
from pathlib import Path
import sys
from flint import acb, arb, ctx

from rebuild import require, restrict

STEP = 56
Q = 10**18
WAVE = Path("wave.json").resolve()


def floor(z):
    return int((z*Q).lower().floor().unique_fmpz())


def box(z):
    return [floor(z),-floor(-z)]


def rect(z):
    return [box(z.real),box(z.imag)]


def inflate(z,error):
    return z+arb(0,error.upper())


def weights():
    raw = WAVE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() ==
            "d4d47dd9cf7e43db01a4be9048853bac33246dc65da5189cd3d75141387aac1a","wave drift")
    data = json.loads(raw)
    require(data["sup"] <= 2000 and data["half_width_power"]==10,"sup bound")
    W = {(a,b):arb(lo).union(arb(hi))/data["scale"] for a,b,lo,hi in data["modes"]}
    require(W[2,1]==1 and len(W)==171,"normalization")
    # a^2 = 3+4i and a^3 = 2+11i both reverse octant orientation.
    d2 = 2-W[11,2]-3*(W[4,3]/2)**2
    require(d2>0,"scale")
    groups = {}
    for a in range(2,23):
        for b in range(1,a):
            n = a*a+b*b
            if n<=484:
                groups[n] = groups.get(n,arb(0))+4*a*b*(a*a-b*b)*W[a,b]
    return arb(data["center"]),d2.sqrt(),groups


def harmonic(r,groups):
    pi = arb.pi()
    scale = (pi*r/2).exp()
    q = {n:2*pi*arb(n).sqrt() for n in groups}
    shifts = [(arb(j)/100,(arb(j)/100).sin()) for j in (2,6,16,38,70,110,140)]
    require(scale < 10**46 and r>64 and r<65, "range")

    def kernel(x):
        if x>160:
            return arb(0,(arb(10**46)*(-x).exp()).upper())
        f = acb(x).bessel_k(acb(0,r))
        require(f.imag.contains(0),"real K")
        # Real derivative bounds at fixed x via shifted contour (Study 301).
        costs = []
        for a,sine in shifts:
            v = x*sine
            costs.append((66*a-v).exp()*(a*(pi/(2*v)).sqrt()+1/v))
        return inflate(scale*f.real,min(c.upper() for c in costs)/10**10)

    def F(t):
        y = t.exp()
        require(y>arb(9)/10, "outside high-side evaluation")
        v = 2*pi*y*shifts[5][1]
        require(22*v>2 and (10*shifts[5][0]).contains(11), "shell domain")
        # Shell j >= 22, possibly counting the cutoff twice.
        first = 1000*23**7*(66*shifts[5][0]-22*v).exp()*(pi/(44*v)).sqrt()
        ratio = (arb(24)/23)**7*(-v).exp()
        require(ratio<1,"shell convergence")
        value = sum(groups[n]*kernel(q[n]*y) for n in groups)
        return y**5*inflate(value,first/(1-ratio))
    return F


def quadrature_error():
    pi = arb.pi()
    width = arb(3)/5
    require(width.cos()>arb(4)/5 and pi>3,"strip")
    # Both contour norms include |z| for the central derivative.
    coeff = 2*1000*3**7*arb(10**46)
    require((arb(4)/3)**7*(-arb("4.8")).exp()<arb(1)/2,"strip shells")
    norm = 2*coeff*(12*width).exp()*factorial(14)/arb("9.6")**15
    alias = 2*norm/((2*pi*width*STEP).exp()-1)
    # Real samples beyond log-height 3. Bound the decreasing sum by
    # its integral from y=20, with log derivative of y^14 exp(-12y).
    require(arb(3).exp()>20,"grid endpoint")
    tail = 2*coeff*20**14*arb(-240).exp()/11
    require(alias+tail < arb("1e-24"), "quadrature")
    return arb("1e-24")


def multiplier(s,r):
    r = inflate(r,arb("1e-10"))
    k = s+4
    gamma = ((k+acb(0,r))/2).gamma()*((k-acb(0,r))/2).gamma()
    return (arb.pi()*r/2).exp()*gamma/(4*acb(arb.pi())**k)


def run():
    ctx.prec,ctx.threads = 512,1
    restrict({WAVE})
    r,d,groups = weights()
    err = quadrature_error()
    F = harmonic(r,groups)
    samples = [(arb(j)/STEP,F(arb(j)/STEP)) for j in range(1,3*STEP+1)]
    upper = samples[3][1]
    lower = F(-samples[3][0])
    equator = F(arb(0))
    require((lower+upper).contains(0) and equator.contains(0),"inversion failure")
    require(not (upper-lower).contains(0),"reflection sign unresolved")
    s = acb(10,1)
    def half(u):
        return sum((u*t).exp()*f for t,f in samples)/STEP
    high,reflected = half(s-1),half(1-s)
    integral = high-reflected+acb(arb(0,err.upper()),arb(0,err.upper()))
    M = multiplier(s,r)
    derivative = inflate(2*sum(t*f for t,f in samples)/STEP,err)
    axis = []
    for j in range(1,13):
        im = inflate(2*sum((j*t).sin()*f for t,f in samples)/STEP,err)
        axis.append(dict(t=j,completed_im=box(im),sign=int(im>0)-int(im<0),
                         gas=rect(2*d*acb(0,im)/multiplier(acb(1,j),r))))
    brackets = [[a["t"],b["t"]] for a,b in zip(axis,axis[1:]) if a["sign"]*b["sign"]<0]
    return dict(scale=Q,step=STEP,groups=len(groups),d=box(d),plus=box(upper),
                minus=box(lower),equator=box(equator),integral=rect(integral),
                unscaled=rect(integral/M),gas=rect(2*d*integral/M),
                upper_sum_only=rect(2*d*high/M),derivative=box(derivative),
                gas_derivative=rect(2*d*derivative/multiplier(acb(1),r)),
                axis=axis,brackets=brackets)


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    old = json.loads(Path("spatial.json").read_bytes()) if sys.argv[1:] else None
    data = run()
    if sys.argv[1:]:
        require(data==old,"Mellin drift")
        print("Mellin enclosures reproduced")
    else:
        print(json.dumps(data,indent=1))
