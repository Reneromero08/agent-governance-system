"""Find the middle observation without labels, angular dictionary or spectral data.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *

import read
from itertools import permutations

def shell5(packet):
    win=read.window()
    read.targets=[5]
    return [read.extract(v,arb(packet["radius"])/Z,win)[0] for v in packet["values"]]

def det(a,b):
    return a.real*b.imag-a.imag*b.real

def inspect(points):
    out=[]
    for i,b in enumerate(points):
        a,d=[p for j,p in enumerate(points) if i!=j]
        e,f=det(a,b),det(b,d)
        if e.contains(0) or f.contains(0) or not e.overlaps(f):
            continue
        t=arb(0,2)
        for u,v in [(a.real+d.real,b.real),(a.imag+d.imag,b.imag)]:
            if not v.contains(0):
                if not t.overlaps(u/v):
                    t=None
                    break
                t=t.intersection(u/v)
        if t is not None:
            out.append(dict(middle=i,area=box(e.intersection(f)),trace=box(t),
                            phase=box(t*t/4),next=[rect(t*z-b) for z in (a,d)]))
    return out

if __name__=="__main__":
    protect(["opening"],"phase")
    a=shell5(get("opening"))
    need(len(a)==3,"triple")
    rows=inspect(a)
    stripped=inspect([acb(z.real) for z in a])
    need(not stripped,"area without second coordinate")
    counts=[0]*3
    for order in permutations(range(3)):
        hits=inspect([a[j] for j in order])
        need(sorted(order[x["middle"]] for x in hits)==sorted(x["middle"] for x in rows),"permutation")
        for x in hits:
            counts[x["middle"]]+=1
    result=dict(points=list(map(rect,a)),matches=rows,real_only=stripped,permutation=counts)
    record("phase",result)
    print(result)
