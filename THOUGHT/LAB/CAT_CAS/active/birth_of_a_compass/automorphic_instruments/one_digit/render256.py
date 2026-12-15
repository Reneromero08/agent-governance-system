"""Render unlabeled pilot grids and later provide only paid settings at norm 61.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh render256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from math import log
from pathlib import Path
import numpy as np

from levels240 import solve
from picard230 import extend
from sample242 import seeds
from rerender251 import pack
from waves251 import kernel
from thin256 import STEPS, N, U
from peel227 import encoded,digest,lock,save,need,mode



def render(sigma,requested):
    a,b,ang,index,_ = kernel(64,4)
    L = np.log(np.unique(a*a+b*b))
    bank = {k:np.exp(-.5*np.outer(sigma+1j*np.arange(N)*step,L)) for k,step in STEPS.items()}
    old = [list(map(int,s.split())) for s in lock("dense251.txt").splitlines()]
    levels = seeds()
    need(len(levels)==len(old)==76,"Frozen count")
    grids = {k:{} for k in bank}
    for i in sorted(set.union(*requested.values())):
        w,err = solve(levels[i],26,62,256)
        need(max(err)<1e-8,"Sine calibration")
        tab = extend(w,31,q=228)
        gain = ((i*37)%83-41)*log(2)
        need(pack(tab,64,4,gain).tolist()==old[i],"Changed original model")
        c = np.bincount(index,weights=ang*tab[a,b])
        for k,M in bank.items():
            if i in requested[k]:
                z = M@c
                need(abs(z).min()>1e-13,"Unresolved magnitude")
                q = np.rint(U*(np.log(abs(z))+gain)).astype(np.int64)
                grids[k][str(i)] = (q-q[0]).tolist()
    return grids


if __name__=="__main__":
    write = mode()
    sources = ("PLAN256.md","thin256.py","thin256.json","observer256.py",
               "rerender251.py","dense251.txt","waves251.py","sample242.py",
               "levels240.py","picard230.py","scan239.json","levels240.json",
               "levels241.json","levels242.json")
    pins = {f:digest(lock(f)) for f in sources}
    pins["render256.py"] = digest(Path(__file__).read_bytes())
    data = render(4,{k:set(range(76)) for k in STEPS})
    for k,rows in data.items():
        save(k+"256.txt","".join(" ".join(map(str,rows[str(i)]))+"\n"
                                 for i in range(76)).encode(),write)
    save("render256.json",encoded(dict(inputs=pins,counts={k:len(v)*N for k,v in data.items()})),write)
    print("Original disk reproduced for 76 levels")
