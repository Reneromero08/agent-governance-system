"""Replay the old instrument and test fresh channels before grading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rerender251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

from functools import cache
import json
from math import log
import numpy as np

from curiosity251 import SCALE,budget,choice
from levels240 import solve
from observe251 import compact
from peel227 import digest,encoded,lock,mode,need,save
from picard230 import extend
from quiet251 import compete,designs,estimate,quiet
from sample242 import seeds
from waves251 import kernel


@cache
def half(n,sigma):
    a,b,_,_,_ = kernel(n,sigma)
    return np.exp(-.5*np.outer(sigma+1j*(np.arange(budget()-1)+.5),
                               np.log(np.unique(a*a+b*b))))


def pack(tab,n,sigma,gain):
    a,b,ang,index,M = kernel(n,sigma)
    c = np.bincount(index,weights=ang*tab[a,b])
    z = np.empty(2*budget()-1,dtype=complex)
    z[::2],z[1::2] = M@c,half(n,sigma)@c
    need(abs(z).min()>1e-13,"Small magnitude")
    row = np.rint(SCALE*(np.log(abs(z))+gain)).astype(np.int64)
    return row-row[0]


def observe(seed,j,old):
    w,err = solve(seed,26,62,256)
    need(max(err)<1e-8,"Sine calibration")
    tab = extend(w,31,q=228)
    gain = ((j*37)%83-41)*log(2)
    results = {}
    for n,sigma in designs():
        full = pack(tab,n,sigma,gain)
        if n==choice():
            need(full[::2].tolist()==old[str(sigma)],"Reference render")
        before = digest(full.tobytes())
        full += 13*SCALE
        for fine in (0,1):
            sample = full if fine else full[::2]
            key = f"{n}.{sigma}.{fine}"
            result = {name:estimate(sample,sigma,n,fine,stress)
                      for name,stress in (("clean",0),("plus",1),("minus",-1))}
            results[key] = dict(digest=before,**compact(result))
        full -= 13*SCALE
        need(before==digest(full.tobytes()),"Tape restoration")
    return results


def run(write):
    src = {p:digest(lock(p)) for p in ("QUIET_PLAN251.md","quiet251.py","rerender251.py",
           "waves251.json","grade251.json","curiosity251.py","observe251.py","waves251.py",
           "levels240.py","picard230.py","sample242.py","peel227.py")}
    old = json.loads(lock("waves251.json"))["rows"]
    results = []
    for j,seed in enumerate(seeds()):
        results.append(observe(seed,j,old[j]))
        if j%10==0:
            print("Matched",j+1,flush=True)
    raw = encoded(dict(inputs=src,menu=compact(compete()),n=quiet(),rows=results))
    save("rerender251.json",raw,write)
    print("Paired forecasts",digest(raw))


if __name__=="__main__":
    run(mode())
