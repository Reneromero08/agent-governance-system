"""Build the actual depleted gas from the primitive Mellin integral.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar
"""
from emit import *
@lru_cache(None)
def truegas(i,p):
    h=2*pi/arb(levels[i]).sqrt()
    a=table(i)
    answers=[]
    for t in times:
        s=timed(t)
        upper=sum(a[n]*acb(h*n)**(-s)*acb(h*n).gamma_upper(s)
                  for n in range(1,161))
        L=(upper+a[levels[i]]*upper.conjugate()+delta("1e-48"))*h**s/s.gamma()
        x=acb(p)**(-s)
        answers.append(writeball(L*(1-a[p]*x+p*x*x)))
    return answers
if __name__=="__main__":
    record("actual",[truegas(i,p) for i,p,*_ in get("key")])
