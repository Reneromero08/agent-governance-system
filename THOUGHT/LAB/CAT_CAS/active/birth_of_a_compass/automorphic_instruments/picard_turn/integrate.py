"""Uniform whole-line quadrature bounds. Bessel kernels without gamma completion.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise
"""
from shared import *
sys.path.insert(0,str(Path("../picard_translates").resolve()))
import radial
ctx.prec=416
step=80
end=4*step
def quad():
    w=R(3)/5
    need(2*pi*w.cos()>R("4.8") and (R(4)/3)**12*R("-4.8").exp()<R("0.3"),"strip")
    need(R(4).exp()>54 and all(abs(t)<66 for t in freq),"range")
    B=2*R(10)**46*(2**12+2*3**12)
    norm=(2*B*factorial(12)/R("4.8")**13+R(10)**46)*(66*w).exp()
    alias=2*norm/((2*pi*w*step).exp()-1)
    cutoff=2*B*54**12*R(-324).exp()/5
    need(alias+cutoff<R("1e-50"),"quadrature")
    return (alias+cutoff).upper()
def shell(y,h):
    # Shell j <= length < j+1, unseen coefficients bounded by sqrt(2) length^2.
    need(y>R(".90"),"low")
    a=R("1.1")
    v=2*pi*y*a.sin()
    ratio=(R(24)/23)**(h+4)*(-v).exp()
    need(ratio<1,"shell")
    return (2*y**(h+1)*23**(h+4)*(66*a-22*v).exp()*(pi/(44*v)).sqrt()/(1-ratio)).upper()
def kernel():
    bulk=radial.kernel(center)
    a=R("0.02")
    scale=(pi*center/2).exp()
    def K(x):
        if x>4:
            return bulk(x,False)
        z=C(x).bessel_k(C(0,center))
        need(z.imag.contains(0),"K real")
        u=x*a.sin()
        der=(66*a-u).exp()*(a*(pi/(2*u)).sqrt()+1/u)
        return scale*z.real+ball(der*radius)
    return K
def turns(j):
    u=R(j)/step
    return [C(0,u*t).exp() for t in freq]
