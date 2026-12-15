"""Untrusted finite trial. Only the rational output enters the wall check.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify270.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a nonempty wave family and recover an invariant after erasure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four existing odd Picard seed windows, no spectral search
OFF-FRAME: mathematical calibration of partial measurements on a Dirichlet billiard
"""
from levels240 import solve
from sample242 import seeds
from peel227 import mode,save,encoded,need


def propose():
    rows=[]
    for s in seeds()[:4]:
        w,err=solve(s,23,56,288)
        need(max(err)<1e-8,"Unstable start")
        coeff=w.coef[w.u**2+w.v**2<=18**2]
        rows.append(dict(seed=s,r=format(w.k.r,".16f"),
                         coefficients=[format(v,".18f") for v in coeff]))
    return dict(radius=18,rows=rows)


if __name__=="__main__":
    save("trial270.json",encoded(propose()),mode())
