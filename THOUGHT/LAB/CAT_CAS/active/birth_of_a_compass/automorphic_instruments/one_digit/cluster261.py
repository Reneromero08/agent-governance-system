"""Blindly process the common tape through the unmodified localization rule and wider group retry.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cluster261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from itertools import combinations
from math import ceil
from pathlib import Path
import os
import numpy as np
from flint import ctx

from grade254 import load
from posterior260 import proposal,charges,lift,Z,E,U,N
from prices261 import EFFECTIVE,GAMMA,Budget,direct
from contour260 import series,PRICE
from locate261 import packet
from search261 import Reader,separate,gap
from peel227 import need,lock,digest,mode,save,encoded

SRC = ("CLUSTERPLAN261.md","cluster261.py","posterior260.py","thin258.json",
       "budget261.json","search261.py","locate261.py","prices261.py","contour260.py")
EXTRA = (65536,131072,262144)


def enlarge(reader,trial):
    # Preserve earlier single and group certificates. Change only
    # the cluster radius ceiling for the unaccounted multiplicity.
    left = trial["unlocated"]
    extension = []
    if left<2:
        return dict(extended=extension,left=left,queries=0)
    certified = trial["arms"]["packed"]+trial["groups"]
    active = [tuple(t["center"]) for t in trial["trials"]
              if all(separate(dict(center=t["center"],radius=0),p) for p in certified)]
    centers = set(active)
    for (x,y),(u,v) in combinations(active,2):
        if (x-u)**2+(y-v)**2<=(2*max(EXTRA))**2:
            centers.add(((x+u)//2,(y+v)//2))
    for z in sorted(centers):
        for r in EXTRA:
            if left<2 or r>=gap(z):
                break
            if not all(separate(dict(center=z,radius=r),p) for p in certified+extension):
                continue
            for k in range(2,left+1):
                slack = reader.disk(z,r,k)[2]
                if slack>0:
                    extension.append(dict(center=list(z),radius=r,count=k,slack=slack))
                    left -= k
                    break
    return dict(extended=extension,left=left,queries=len(reader.queries),
                expansions=len(reader.expansions),candidates=len(centers))


def run():
    # No input from the witness generator except a signed-integer column.
    path = Path(os.environ["TMPDIR"])/"common261.i8"
    need(path.is_file() and not path.is_symlink(),"Missing chargeable tape")
    x = np.fromfile(path,dtype="<i8").reshape(N,1)
    tape = digest(x.tobytes())
    d = load("thin258.json")["design"]
    p = load("budget261.json")
    rate = p["rate"]
    grid = proposal(d,x)
    ctx.prec,ctx.threads = 192,1
    raw,residual = charges(x,[lift(grid[0])],Z,d)[0]
    need(digest(x.tobytes())==tape,"Restoration")
    t = F(ceil(residual*U),U)
    gamma = EFFECTIVE+t/(1-F(d["rate"]))
    noise = ceil(rate["projection"]*EFFECTIVE/E)
    joint = noise+ceil(PRICE*gamma*F(rate["dynamics"]))+ceil(PRICE*t*F(rate["residual"]))
    summary = dict(input=tape,sites=N,restored=True,joint=joint,raw=str(raw),
                   projected=str(t),uniform=joint+direct(0),gamma=str(gamma),vector=grid[0])
    budget = Budget(p["axis"])
    if gamma>GAMMA or joint>budget.sums[-1]:
        return dict(**summary,reason="outside_cap")
    poly = series([dict(x=grid[0])])[0]
    result = packet(dict(input=tape,joint=joint),poly,budget)
    summary["first"] = result
    print("Total",result["total"],"corners",result["outer"]["coarse"],flush=True)
    if "moments" in result:
        trial = result["moments"]
        summary["second"] = enlarge(Reader(poly,budget,joint),trial)
        print("Singles",len(trial["arms"]["packed"]),"initial",trial["groups"],
              trial["unlocated"],"after",summary["second"],flush=True)
    return summary


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("cluster261.json",encoded(dict(inputs=src,**run())),write)
