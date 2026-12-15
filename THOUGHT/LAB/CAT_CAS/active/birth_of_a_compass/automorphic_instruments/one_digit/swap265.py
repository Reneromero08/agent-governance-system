"""Test additions and deletions at the current limiting complex normal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swap265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import numpy as np
from angle264 import line,objective,verify,fit,TARGET
from map265 import Design,remove,K,PRIORITY,SRC as BASE
from grade254 import load,check
from peel227 import need,digest,encoded,save,mode,lock

SRC = BASE+("map265.json","SWAP265.md","swap265.py")


class Search(Design):
    def __init__(self):
        super().__init__()
        self.cache = {}

    def project(self,ids,k):
        key = (tuple(ids),k)
        if key in self.cache:
            self.reuse += 1
            return self.cache[key]
        self.m.extend(ids)
        X = np.stack([self.m.mat[j] for j in ids])
        c = self.c[5] if k==K else np.asarray([float(x) for x in objective(self.m.f,k)])
        w,issues = fit(X,c)
        self.calls += 1
        if issues:
            self.fallbacks.append(dict(ids=ids,angle=k,issues=issues))
        self.cache[key] = line(self.m,ids,w,k),w
        return self.cache[key]

    def trial(self,ids,choices,add=False,rows=None):
        sets = {j:sorted(ids+[j]) if add else [i for i in ids if i!=j] for j in choices}
        prices = sorted((self.project(h,K)[0],j) for j,h in sets.items())
        short = [j for t,j in prices[:4]]
        if not add:
            for j in remove(ids,rows,PRIORITY,4)[0]:
                if j not in short:
                    short.append(j)
        bids,final = [],[]
        for j in short:
            h = sets[j]
            w = self.project(h,K)[1]
            weights = self.refit(h,[None]*5+[w])
            t = self.price(h,weights)
            bids.append((t["upper"],h,j,weights,t))
            final.append(dict(j=j,**t))
        _,h,j,weights,bill = min(bids)
        return h,weights,bill,dict(prices=prices,final=final,j=j,sites=len(h))

    def complete(self,h,w,bill):
        ex = [[K,w[5]]]
        trace = [bill]
        for _ in range(2):
            k = bill["next"]
            if bill["upper"]<=TARGET or k in bill["lines"]:
                break
            ex.append([k,self.project(h,k)[1]])
            b,lines = verify(self.m,h,w[:5],ex)
            bill = dict(b,lines=lines,proof=digest(encoded([h,w[:5],ex])))
            trace.append(bill)
        return dict(ids=h,rows=w[:5],extra=ex,trace=trace,upper=bill["upper"],
                    passed=bill["upper"]<=TARGET)


def key(t):
    return len(t["ids"]),t["upper"],t["ids"]


def walk(m,arm,prior,rows):
    name = arm["name"]
    h,w = prior,rows
    moves = []
    if name=="prune":
        bill = m.price(h,w)
        r = dict(sites=len(h))
    else:
        h,w,bill,r = m.trial(h,sorted(set(arm["initial"])-set(prior)),True)
    best = None
    streak = 0
    while True:
        t = m.complete(h,w,bill)
        moves.append(dict(**r,trace=t["trace"],extra=[k for k,v in t["extra"]]))
        print(name,len(h),bill["upper"],t["upper"],m.calls,flush=True)
        if t["passed"]:
            streak = 0
            if best is None or key(t)<key(best):
                best = t
        elif len(h)<103:
            streak += 1
        if streak>=2 or len(h)<=94:
            break
        h,w,bill,r = m.trial(h,h,False,w)
    return dict(name=name,moves=moves,best=best)


def run():
    a = load("angle264.json")["selected"]
    p = load("map265.json")
    check(p["inputs"])
    m = Search()
    prior = a["ids"]
    w = a["rows"]+[a["extra"][0][1]]
    start = p["selected"]
    old = m.complete(start["ids"],start["rows"],m.price(start["ids"],start["rows"]))
    arms = [walk(m,z,prior,w) for z in p["arms"]]
    best = min([old]+[s["best"] for s in arms if s["best"]],key=key)
    costs = [s["moves"][0]["trace"][0]["upper"] for s in arms]
    counts = [len(s["best"]["ids"]) if s["best"] else None for s in arms]
    s = dict(initial=costs,counts=counts,better=[v<costs[0] for v in costs[1:]],
             reduced=len(best["ids"])<103,sites=len(best["ids"]),upper=best["upper"],
             calls=m.calls,reuse=m.reuse,projections=len(m.cache),issues=len(m.fallbacks))
    print(s,flush=True)
    return dict(summary=s,selected=best,arms=arms,failures=m.fallbacks)


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in SRC}
    save("swap265.json",encoded(dict(inputs=pins,**run())),write)
