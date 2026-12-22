"""Anonymous exact moments and a single low spatial measurement.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail
"""
from paths import *
from secrets import SystemRandom
def packet(N):
    s=Space(N)
    T=family(s)
    def moment(word):
        h=eye(s.d)
        for j in word:
            h*=T(j)
        return str(trace(h)/s.d)
    need(s.op(1)==eye(s.d),"identity")
    return dict(pair=[moment(g) for g in combinations_with_replacement(U,2)],
                triple=[moment(g) for g in combinations_with_replacement(U,3)],
                single=[[moment((j,p)) for j in U] for p in P],
                low=waves(T,s.d,60))
if __name__=="__main__":
    levels=[37,43,53,61,67,79,89,97,101]
    if "--check" in sys.argv:
        key=load("key")
        need(sorted(key)==levels,"coverage")
    else:
        key=levels[:]
        SystemRandom().shuffle(key)
    save("key",key)
    save("packet",[packet(n) for n in key])
