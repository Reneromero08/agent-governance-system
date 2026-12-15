"""Transfer the learned site priorities to six-line designs with two controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh map265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from random import Random
import numpy as np
from angle264 import Family,objective,verify,fit,TARGET,ANGLES,SRC as BASE
from grade254 import load,check
from peel227 import need,digest,encoded,save,mode,lock

SRC = BASE+("angle264.json","pack265.json","check265.json","map265.py","MAP265.md",
            "audit265.json")
PRIORITY = (5,1,5,1,1,96)
K = 3


class Design:
    def __init__(self):
        self.m = Family()
        self.c = list(self.m.obj)+[np.asarray([float(x) for x in objective(self.m.f,K)])]
        self.calls = self.reuse = 0
        self.fallbacks = []

    def refit(self,ids,old=None):
        self.m.extend(ids)
        X = np.stack([self.m.mat[j] for j in ids])
        rows = []
        for k,c in enumerate(self.c):
            if old is not None and old[k] is not None:
                self.reuse += 1
                w = old[k]
            else:
                w,issues = fit(X,c)
                self.calls += 1
                if issues:
                    self.fallbacks.append(dict(ids=ids,k=k,issues=issues))
            rows.append(w)
        return rows

    def price(self,ids,rows):
        book,lines = verify(self.m,ids,rows[:5],[[K,rows[5]]])
        return dict(book,lines=lines,sites=len(ids),passed=book["upper"]<=TARGET,
                    proof=digest(encoded([ids,rows])))


def remove(ids,rows,priority,count):
    rate = [F(p,sum(map(abs,w)) or 1) for p,w in zip(priority,rows,strict=True)]
    def cost(i):
        return sum(p*abs(w[i]) for p,w in zip(rate,rows,strict=True)),-ids[i]
    drop = sorted(range(len(ids)),key=cost)[:count]
    keep = [i for i in range(len(ids)) if i not in drop]
    old = [None if any(w[i] for i in drop) else [w[i] for i in keep] for w in rows]
    return [ids[j] for j in drop],[ids[i] for i in keep],old


def optimize(m,a,times,priority=PRIORITY):
    ids,old,dropped = times,None,[]
    trace,streak,best = [],0,None
    while True:
        rows = m.refit(ids,old)
        bill = m.price(ids,rows)
        trace.append(dict(dropped=dropped,**bill))
        if bill["passed"]:
            best = dict(ids=ids,rows=rows,bill=bill)
            streak = 0
        elif len(ids)<=103:
            streak += 1
        if len(ids)<=72 or streak>=4:
            break
        dropped,ids,old = remove(ids,rows,priority,2 if len(ids)>120 else 1)
    print(a,len(times),trace[0]["upper"],len(best["ids"]) if best else None,streak,flush=True)
    return dict(name=a,initial=times,trace=trace,best=best)


def run():
    choice = load("angle264.json")["selected"]
    p,t = load("pack265.json"),load("check265.json")
    check(p["inputs"])
    check(t["inputs"])
    need(not t["invalid"],"Cover includes invalid witnesses")
    prior = choice["ids"]
    cover = sorted(dict(p["arms"]["active"]["final"]["x"]))
    extra = sorted(set(cover)-set(prior))
    need(len(cover)==94 and len(extra)==73 and choice["extra"][0][0]==K,"Design")
    blank = Random(265059).sample([j for j in range(10240) if j not in prior],len(extra))
    m = Design()
    source = choice["rows"]+[choice["extra"][0][1]]
    first = m.price(prior,source)
    need(first["upper"]==62025141,"Previous")
    rows = m.refit(cover)
    alone = m.price(cover,rows)
    paths = [optimize(m,name,sorted(prior+tail)) for name,tail in (
             ("prune",[]),("guided",extra),("uniform",blank))]
    valid = [dict(ids=prior,rows=source,bill=first)]
    valid += [p["best"] for p in paths if p["best"]]
    if alone["passed"]:
        valid.append(dict(ids=cover,rows=rows,bill=alone))
    best = min(valid,key=lambda z:(len(z["ids"]),z["bill"]["upper"],z["ids"]))
    sizes = [len(p["best"]["ids"]) if p["best"] else None for p in paths]
    s = dict(sizes=sizes,old=first["upper"],alone=alone["upper"],alone_pass=alone["passed"],
             sites=len(best["ids"]),upper=best["bill"]["upper"],fits=m.calls,reuse=m.reuse,
             fallback=len(m.fallbacks),guided_sub100=(sizes[1] or 1000)<100,
             beats_both=(sizes[1] or 1000)<min(sizes[0] or 1000,sizes[2] or 1000))
    print("Map",s,flush=True)
    return dict(summary=s,selected=best,priority=priority,extra=K,arms=paths,
                alone=dict(ids=cover,rows=rows,bill=alone),failures=m.fallbacks)


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in SRC}
    save("map265.json",encoded(dict(inputs=pins,**run())),write)
