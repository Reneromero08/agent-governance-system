"""Compute a uniform nonlinear transport price for opposite perturbations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from flint import arb
from angle264 import objective
from double261 import bounds,ball,E
from prices264 import Family,C,TARGET,UNIT
from fan262 import circle
from wall264 import GRID
from peel227 import need


def antipodes(k,d,B):
    # Directional first variation on a common rounded path.
    # All odd terms in M(v)-M(-v) have coefficient -1/n.
    # Even terms vanish. No measurement assumption enters the
    # uniform prior caps except for c.v itself.
    m = Family()
    f = m.f
    r = arb(1)/5
    _,proof = circle(f.a,f.f,f.u,r,f.a2,f.a3,arb(0),arb(0))
    rho = m.mass*UNIT/proof["margin"]
    need(0<rho<arb(1)/10,"No common two-zero disk")
    err = sum(abs(w-arb(i)/GRID) for w,i in zip(objective(f,k),d[:-1],strict=True))
    need(d[-1]==0 and err<arb(139)/GRID,"Free gain or direction")
    full = m.prior
    p = full
    odd = []
    for n in range(2,6):
        p = [sum(p[j]*full[i-j] for j in range(i+1)) for i in range(12)]
        if n%2:
            odd.append(p[2*n-1]/n)
    tail = r*rho**7/(7*(1-rho**2))
    margin = sum(odd)+tail
    leading = 2*C*ball(E)*(ball(B)-err)
    gate = (arb(TARGET)/UNIT+margin)/(2*C*ball(E))+err
    lower = bounds(leading-margin,UNIT)[0]
    need(lower>TARGET,"Not enough displacement")
    return dict(grid=GRID,price=str(B),unit=UNIT,lower=lower,
                margin=bounds(margin,UNIT)[1],first=bounds(leading,UNIT)[0],
                odd=[bounds(t,UNIT)[1] for t in odd],tail=bounds(tail,UNIT)[1],
                ratio=bounds(rho,UNIT)[1],objective_error=bounds(err,UNIT)[1],
                minimum_sufficient=bounds(gate,UNIT)[1])
