"""Simulate and record only the redirected packets before grading the new setting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cool255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from contextlib import contextmanager
from math import log
from pathlib import Path
import json
import numpy as np

import observer255 as observer
from collect255 import signs,disturb,borrow
from emit253 import PATTERNS
from peel227 import lock,digest,save,encoded,mode,need
from render255 import selection,seeds,solve,extend,kernel,N,U,pack
from route255 import cooler,issue,EXTRAS


@contextmanager
def instrument():
    original = observer.rows
    weights = cooler()
    def get(p,m):
        need(p==53 and m=="cool","Wrong instrument")
        return weights
    try:
        observer.rows = get
        yield
    finally:
        observer.rows = original


def acquire(indices):
    a,b,angular,index,_ = kernel(64,4)
    t = np.arange(N)*float(selection()[0]["chosen"]["step"])
    M = np.exp(-.5*np.outer(5+1j*t,np.log(np.unique(a*a+b*b))))
    prior = [list(map(int,s.split())) for s in lock("dense251.txt").splitlines()]
    levels = seeds()
    out = {}
    for i in indices:
        w,error = solve(levels[i],26,62,256)
        need(max(error)<1e-8,"Sine calibration")
        tab = extend(w,31,q=228)
        gain = ((i*37)%83-41)*log(2)
        need(pack(tab,64,4,gain).tolist()==prior[i],"Level mismatch")
        f = M@np.bincount(index,weights=angular*tab[a,b])
        need(min(abs(f))>1e-13,"Log floor")
        q = np.rint(U*(np.log(abs(f))+gain)).astype(np.int64)
        out[i] = (q-q[0]).tolist()
    return out


def run():
    data = json.loads(lock("tickets255.json"))
    for k,v in issue().items():
        need(encoded(v)==encoded(data[k]),"Different tickets")
    old = json.loads(lock("sealed255.json"))["rows"][:380]
    indices = sorted({j//5 for j,ticket in enumerate(data["tickets"])
                      if any(p and p[0]==5 for p in ticket["routes"].values())})
    waves = acquire(indices)
    outputs = []
    with instrument():
        for j,(o,r) in enumerate(zip(old,data["tickets"],strict=True)):
            i,pat = j//5,PATTERNS[j%5]
            need(o["pilot"]==r["tape"] and i==o["id"] and pat==o["pattern"],"Binding")
            result = {}
            for extra,entry in r["routes"].items():
                if not entry:
                    result[extra] = None
                    continue
                s,d = entry
                if s==4:
                    result[extra] = o["trial"][str(d)]
                else:
                    y = disturb(waves[i],signs("final/"+str(i)+"/"+pat),d)
                    result[extra] = dict(readings=2*N,extra=d*N,**borrow(y,"cool"))
            outputs.append(dict(id=i,pattern=pat,trial=result))
    return dict(clean=waves,rows=outputs)


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in ("COOL_PLAN255.md","tickets255.json","route255.py",
            "render255.py","observer255.py","collect255.py","sealed255.json","prices255.json")}
    pins["cool255.py"] = digest(Path(__file__).read_bytes())
    data = run()
    print("Redirected",sorted(data["clean"]))
    save("cool255.json",encoded(dict(inputs=pins,**data)),write)
