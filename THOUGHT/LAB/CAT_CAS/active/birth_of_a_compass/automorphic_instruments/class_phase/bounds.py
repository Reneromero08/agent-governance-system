"""Independent upper envelopes for all mesh and validation tails.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
"""
from common import *
def run():
    a=2*pi/(23*arb(71).sqrt())
    b=a*(arb(3)/5).cos()
    strip=2*500*(arb("2.22")).exp()*120/(b**6*(1-(-b).exp())**2)
    trap=2*strip/((2*pi*32*3/5).exp()-1)
    n=3073
    trunc=17*500*n*(-a*n).exp()/(1-(-a).exp())**2
    def ends(alpha,c):
        z=alpha*arb(8).exp()
        return 2*500*(8*c-z).exp()/((1-(-z).exp())**2*(z-c))
    tail=ends(a,arb(1)/2)+ends(23*a,arb(6))
    need(trap+trunc+tail<arb("1e-27"),"spatial budget")
    n=161
    t=23*a
    f=2*n*(-n*t).exp()/((1-(-t).exp())**2*(n*t-6))
    m=[]
    for s in (acb(".5","3.7"),acb(6,3)):
        gain=abs((s*(2*pi).log()).exp()/s.gamma())
        need(f*gain<arb("1e-30"),"prediction tail")
        m.append(ceil(f*gain*10**55))
    return dict(scale=55,mesh=[ceil(x*10**55) for x in [trap,trunc,tail]],prediction=m)
if __name__=="__main__":
    a=run()
    print(a)
    record("bounds",a)
