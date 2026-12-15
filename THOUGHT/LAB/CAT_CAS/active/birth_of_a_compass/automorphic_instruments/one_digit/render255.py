"""Render two new time grids on the frozen odd disk without constructing a branch.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh render255.py --check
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
from selector255 import selection, N, U
from peel227 import encoded,digest,lock,save,need,mode


def render():
    # Observer never imports this module. No price decisions here.
    spec,_ = selection()
    a,b,ang,index,_ = kernel(64,4)
    L = np.log(np.unique(a*a+b*b))
    bank = {k:np.exp(-.5*np.outer(4+1j*np.arange(N)*float(spec[key]["step"]),L))
            for k,key in (("selected","chosen"),("edge","edge"))}
    old = [list(map(int,s.split())) for s in lock("dense251.txt").splitlines()]
    need(len(old)==76,"Archive count")
    grids = {k:[] for k in bank}
    for i,seed in enumerate(seeds()):
        w,err = solve(seed,26,62,256)
        need(max(err)<1e-8,"Sine calibration")
        tab = extend(w,31,q=228)
        gain = ((i*37)%83-41)*log(2)
        need(pack(tab,64,4,gain).tolist()==old[i],"Changed original model")
        c = np.bincount(index,weights=ang*tab[a,b])
        for k,M in bank.items():
            z = M@c
            need(abs(z).min()>1e-13,"Unresolved magnitude")
            q = np.rint(U*(np.log(abs(z))+gain)).astype(np.int64)
            grids[k].append((q-q[0]).tolist())
        # The two grids share 768 sites. Matrix products need not
        # round identically when evaluated using different batches.
        diff = np.subtract(grids["selected"][-1][::2],grids["edge"][-1][:768])
        need(max(abs(diff))<=2,"Locked-site mismatch")
        if i%10==0:
            print("Rendered",i+1,flush=True)
    return grids


if __name__=="__main__":
    write = mode()
    files = ("design255.json","spacing255.py","selector255.py","PLAN255.md",
             "rerender251.py","dense251.txt","waves251.py","sample242.py",
             "levels240.py","picard230.py","scan239.json","levels240.json",
             "levels241.json","levels242.json")
    pins = {k:digest(lock(k)) for k in files}
    pins["render255.py"] = digest(Path(__file__).read_bytes())
    data = render()
    for k,rows in data.items():
        save(k+"255.txt","".join(" ".join(map(str,r))+"\n" for r in rows).encode(),write)
    save("render255.json",encoded(dict(inputs=pins,counts={k:len(v)*N for k,v in data.items()})),write)
