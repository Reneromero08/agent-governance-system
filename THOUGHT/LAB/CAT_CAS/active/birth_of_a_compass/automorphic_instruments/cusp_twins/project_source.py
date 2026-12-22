"""Spatial translation reader with no absolute calibration in the released packet.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate a changed reflection scale from genuine local loss and predict an intact critical value
OFF-FRAME: normalized real modular waves, integer dual expansions, good prime erasures and a separate balanced product model
"""
from source import *


def population():
    for r in roster():
        yield dict(N=r["N"],parts=r["parts"],m=r["m"] if r["twist"] else 1,
                   P=1 if r["twist"] else r["m"],kind="repeat")
    for N,parts in bases:
        if N%2:
            q=next(p for p in (5,3,7) if N%p)
            for m in (1,q):
                for P in (1,2):
                    yield dict(N=N,parts=parts,m=m,P=P,kind="control" if P==1 else "two")


def value(z,r):
    def base(x):
        return spatial(x,dict(parts=r["parts"],m=r["m"],twist=True))
    return sum(w*base(z+R(j)/r["P"]) for j,w in enumerate(projector(r["P"],False)) if not w.is_zero())


def differences(r):
    a=[]
    for T in (400000,800000,1600000):
        y=value(C(0,R(1)/T),r)
        need(y.imag.contains(0) and not y.real.contains(0),"leading")
        a.append(abs(y.real).log())
    return [nearest((v-u)*10**9) for u,v in zip(a,a[1:])]


def packet(r,L):
    v=[value(-1/(L*C(R(j)/128,R(4).log()/(2*R.pi()))),r) for j in range(65)]
    pivot=max((x for w in v for x in (w.real,w.imag)),key=lambda a:float(abs(a)))
    need(not pivot.contains(0),"normalization")
    return [[nearest(x/pivot*2**160) for x in (w.real,w.imag)] for w in v]


if __name__=="__main__":
    if sys.argv[1]=="slopes":
        key=list(population())
        if "--check" in sys.argv:
            old=load("roster")
            need(sorted(map(str,key))==sorted(map(str,old)),"panel")
            key=old
        else:
            SystemRandom().shuffle(key)
        save("roster",key)
        save("slopes",[differences(r) for r in key])
    else:
        save("relative",[packet(r,L) for r,[k,L] in zip(load("roster"),load("requests"),strict=True)])
