"""Emit one anonymous horizontal wave, no pair or triple inputs.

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
from paths import Space,family
from secrets import SystemRandom

def circle(n):
    s=Space(n)
    T=family(s)
    q=(-2*pi/128).exp()
    a=[acb(0) for _ in range(grid)]
    for j in range(1,grid+1):
        a[j%grid]=arb(trace(T(j))/s.d)*q**j
    # inverse Fourier convention synthesizes the positive exponents
    return [[rnd(z.real*grid),rnd(z.imag*grid)] for z in acb.dft(a,inverse=True)]

if __name__=="__main__":
    levels=[107,109,113,127,131,137,139,149]
    if "--check" in sys.argv:
        key=load("key")
        need(sorted(key)==levels,"panel")
    else:
        key=levels[:]
        SystemRandom().shuffle(key)
    save("key",key)
    out=[]
    for n in key:
        out.append(circle(n))
        print("wave",len(out),flush=True)
    save("samples",out)
