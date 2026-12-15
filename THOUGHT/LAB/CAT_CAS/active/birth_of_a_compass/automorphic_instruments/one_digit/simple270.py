"""Separate the spectral windows internally by an orthogonality contradiction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify270.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a nonempty wave family and recover an invariant after erasure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four existing odd Picard seed windows, no spectral search
OFF-FRAME: mathematical calibration of partial measurements on a Dirichlet billiard
"""
from fractions import Fraction as F
from flint import arb,acb,ctx
from field270 import LOW,M,up,down,ball,D,TICK
from grade254 import load
from peel227 import need,save,encoded,mode


def drift():
    # Additional change of the basis, from a true parameter to the center,
    # on the whole fundamental domain. The upper envelope decreases in y.
    y=1/arb(2).sqrt()
    total=0
    for i in LOW:
        m=arb(M[i]).sqrt()
        candidates=[]
        for j in (6,10,20,30,50,70,90,100,120,140):
            a=arb(j)/100
            v=2*arb.pi()*y*m*a.sin()
            need(v>arb(1)/2,"Decreasing Gaussian bound")
            bound=m*y*(31*a-v).exp()*(a*(arb.pi()/(2*v)).sqrt()+1/v)
            candidates.append(up(bound*TICK))
        total+=min(candidates)
    return (total+D-1)//D


def energy(seed):
    # Each of modes 5 and 13 alone contributes its coefficient squared
    # times this lower bound, since the whole vertical torus is present.
    r=ball(F(seed))
    need(r-4>2*arb.pi()*arb(13).sqrt() and r-4>24,"Slabs above one")
    a=arb(1)/10
    v=24*a.sin()
    dx=(31*a-v).exp()*(arb.pi()/(2*(v-1))).sqrt()
    dr=(31*a-v).exp()*(a*(arb.pi()/(2*v)).sqrt()+1/v)
    need(v>1,"Bound on shifted cosh")
    error=dx/200+dr/D
    scale=(arb.pi()*r/2).exp()
    order=acb(0,r)
    s=arb(0)
    for j in range(800):
        x=r-4+arb(2*j+1)/200
        z=acb(x).bessel_k(order).real*scale
        lo=(abs(z)-error).max(arb(0))
        s+=lo**2/(x+arb(1)/200)
    return s/1600


def run():
    ctx.prec,ctx.threads=240,1
    f=load("field270.json")
    w=load("wall270.json")
    need(f["unit"]==TICK,"Units")
    fee=drift()
    out=[]
    for t,b in zip(f["rows"],w["rows"],strict=True):
        need(t["seed"]==b["seed"] and b["inside"],"Existence")
        a,h=t["mode13"]
        u=max(a,-h,0)
        lower=energy(t["seed"])*(1+(arb(u)/TICK)**2)
        norm=down(lower.sqrt()*TICK)
        allowance=t["ratio"]*(t["feedback"]+fee)
        # Two orthogonal waves at anchor one differ by at least sqrt(2)
        # times the lower norm. Their sup distance is at most twice the
        # allowance. Volume <= 1/8 gives the strict test 2*norm > allowance.
        out.append(dict(seed=t["seed"],norm=norm,drift=fee,allowance=allowance,
                        separation=2*norm-allowance,simple=2*norm>allowance))
    need(len(out)==4,"Coverage")
    return dict(unit=TICK,rows=out)


if __name__=="__main__":
    x=run()
    print(x)
    save("simple270.json",encoded(x),mode())
