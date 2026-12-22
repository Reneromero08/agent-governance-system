"""Remove calibration labels and bound rounding at every critical point.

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
from secrets import SystemRandom
def blocks():
    if "--check" in sys.argv:
        return load("shuffle")
    rng=SystemRandom()
    mapping=[]
    for i,row in enumerate(load("model")):
        for r in sizes:
            ids=[j for j,c in enumerate(row["options"]) if c["r"]==r]
            rng.shuffle(ids)
            mapping.append([i,ids])
    rng.shuffle(mapping)
    return mapping
def point(c):
    pair=[]
    for l,h in c["check"]:
        t=(l+h+100000)//200000
        need(max(h-t*100000,t*100000-l)<=100000,"rounding")
        pair.append(t)
    return pair
if __name__=="__main__":
    a=blocks()
    save("shuffle",a)
    data=load("critical")
    need(sorted((i,j) for i,ids in a for j in ids)==
         [(i,j) for i,r in enumerate(data) for j in range(len(r["cases"]))],"coverage")
    save("clouds",[[point(data[i]["cases"][j]) for j in ids] for i,ids in a])
