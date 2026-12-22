"""Selective Fourier projection. No key access or returned modes above 512.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions
"""
from shared import *
def projection(row):
    q=(-2*pi/128).exp()
    h=tail(q,1025)
    # Compare the transmitted grid with any permitted lifted wave.
    lift=max(r*tail(q**r,1) for r in sizes)
    total=arb(1)/tick+2*(h+lift)
    need(total/q**512<arb(1)/500,"fraction separation")
    roots=[acb(0,-2*pi*j/grid).exp() for j in range(grid)]
    samples=[acb(x,y)/tick for x,y in row]
    need(len(samples)==grid,"grid")
    out=[]
    for n in range(1,513):
        z=sum((t*roots[n*j%grid] for j,t in enumerate(samples)),acb(0))/grid
        need(abs(z.imag)<total,"real coefficient")
        a=(z.real+err(total))/q**n
        hits=set()
        for d in range(1,17):
            t=(a*d).unique_fmpz()
            if t is not None:
                hits.add(str(Q(t,d)))
        need(len(hits)==1,"rounding")
        out.append(hits.pop())
    return out
if __name__=="__main__":
    guard(["samples"],"prefix")
    save("prefix",[projection(row) for row in load("samples")])
