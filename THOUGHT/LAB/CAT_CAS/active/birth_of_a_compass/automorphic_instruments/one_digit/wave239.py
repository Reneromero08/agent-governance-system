"""Produce two angular probes on a precommitted block of Picard candidates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wave239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

import argparse
from itertools import combinations
import numpy as np
from flint import ctx

from bound235 import load,pins
from panel234 import hide
from panel235 import points
from picard230 import solve,extend,sum_rows
from pilot238 import sites
from produce230 import logs,RADIUS
from peel227 import digest,save,need,lock,encoded

PLAN = "TRANSFER_PLAN239.md"
PAID = (0,5)
SRC = (PLAN,"scan239.json","wave239.py","picard230.py","produce230.py","angular229.py",
       "panel234.py","panel235.py","pilot238.py","bound235.py","bound235.json",
       "bound236.json","peel227.py")


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group",choices=("low","high"))
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--write",action="store_true")
    q.add_argument("--check",action="store_true")
    return p.parse_args()


def seeds(group):
    rows = [v["seed"] for v in load("scan239.json")["levels"]]
    need(len(rows)==16 and group in ("low","high"),"Two blocks")
    return rows[:8] if group=="low" else rows[8:]


def raw(seed,n,channels):
    w,d = solve(seed,20,50)
    need(max(d)<1e-8,"Sine calibration")
    tab = extend(w,RADIUS)
    _,even,odd,z = sum_rows(tab,RADIUS,(0,))
    angular,t = np.array([(k,float(t)) for k,t in channels]).T
    A = np.exp(-1j*np.outer(angular,np.angle(z))-np.outer(6+1j*t,np.log(abs(z))))
    return [logs(A@(even+s*odd),(n-3)*np.log(2.)) for s in (1,-1)]


def triples():
    return combinations(range(16),3)


def packet(rows,seed,tag):
    def take(label,start,end):
        return hide(seed,tag+"."+label,[u[start:end] for u in rows])
    return [take("a",0,8),take("x",8,10),take("y",10,16),
            [take("z0",16,18),take("z5",18,20)]]


def run(group,write):
    ctx.threads,ctx.prec = 1,192
    source = {s:digest(lock(s)) for s in SRC}
    channels = points()+sites(load("bound236.json")["options"],PAID)
    levels = seeds(group)
    lifts = []
    for n,r in enumerate(levels):
        lifts.extend(raw(r,n,channels))
        print(group,r,flush=True)
    need(len(lifts)==16 and all(len(u)==20 for u in lifts),"Layout")
    save(group+"_wave239.json",encoded(dict(inputs=source,seeds=levels,lifts=lifts)),write)


if __name__=="__main__":
    a = args()
    run(a.group,a.write)
