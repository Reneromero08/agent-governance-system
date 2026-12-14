"""Simulate signed odd spatial measurements. Keep the unit arm free of lift gain.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sample242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""
import numpy as np
from levels240 import solve
from bound235 import load,pins
from peel227 import need,save,mode,encoded,lock

PLAN = "SPATIAL_PLAN242.md"
SRC = (PLAN,"sample242.py","levels242.py","levels240.py","picard230.py","scan239.json",
       "levels240.json","levels241.json","levels242.json","bound235.py","peel227.py")
POINTS = np.array([115+343j,197+421j,51+237j,267+379j])/1000
HEIGHTS = (1,24,20,17,14)


def seeds():
    values = load("scan239.json")["levels"]
    for k in (240,241,242):
        values += load(f"levels{k}.json")["test"]
    out = [r["seed"] for r in values]
    need(len(out)==len(set(out))==76 and list(map(float,out))==sorted(map(float,out)),"Levels")
    return out


def gain(w,q):
    # Two translated coefficients calibrate the simulator as in 230.
    # Select the turning point of each translated mode.
    def recover(a,b):
        f = 2*np.pi*np.hypot(a,b)
        h = w.k.r/f
        return w.recover(q,h)[a-1,b-1]/(h*w.k(np.array([h*f]))[0])
    sq = 1-recover(10,5)+recover(3,4)**2/4
    need(sq>1e-8,"Calibration")
    return np.sqrt(sq)


def physical(w,q):
    h = np.array([1 if d==1 else w.k.r/d for d in HEIGHTS])
    values = w.at(np.tile(POINTS,len(h)),np.repeat(h,len(POINTS))).reshape(len(h),-1)
    norm = np.linalg.norm(values,axis=1)
    need(norm.min()>1e-10,"Degenerate sample")
    unit = values/norm[:,None]
    amplitude = values*gain(w,q)/(w.k.r**(2/3))
    return unit,amplitude


def pack(v):
    unit,a = v
    def ints(x,n):
        return np.rint(x*n).astype(int).tolist()
    return dict(unit=ints(unit,100000),amp=ints(a,100000),one=ints(a[:,:1],1000))


def sample(seed):
    w,d = solve(seed,26,62,256)
    alt,e = solve(seed,23,56,224)
    v,b = physical(w,70),physical(alt,64)
    err = max(np.max(abs(x-y)) for x,y in zip(v,b,strict=True))
    need(max(*d,*e,err)<1e-8,"Spatial stability at "+seed)
    need(pack(v)==pack(b),"Packet rounding at "+seed)
    return dict(seed=seed,values=pack(v),error=format(err,".3e"))


def run(write):
    lock(PLAN)
    rows = []
    for i,r in enumerate(seeds()):
        rows.append(sample(r))
        if i%5==0:
            print(i,r,rows[-1]["error"],flush=True)
    save("sample242.json",encoded(dict(inputs=pins(*SRC),rows=rows,heights=HEIGHTS)),write)


if __name__=="__main__":
    run(mode())
