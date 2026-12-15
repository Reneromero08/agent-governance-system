"""Audit every single additional midpoint projection on two sealed schedules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh ablation264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import numpy as np
from angle264 import Family,ANGLES,AXES,objective,fit,line,price,TARGET,SRC as MODEL
from grade254 import load,check
from peel227 import lock,need,encoded,digest,mode,save

SRC = MODEL+("angle264.json","ablation264.py","ABLATION264.md")


def test(m,t):
    ids = t["times"]
    rows = m.propose(ids)
    caps,_ = m.strips(ids,rows)
    base = {32*k:caps[k] for k in AXES[:3]}
    original = price(m,base,caps)["upper"]
    need(original==t["trace"][0]["upper"],"Original failed price")
    mat = np.stack([m.mat[j] for j in ids])
    charges,nominal,witnesses = [],[],{}
    for k in range(ANGLES):
        if k in base:
            charges.append(original)
            nominal.append(base[k])
            continue
        c = np.array([float(x) for x in objective(m.f,k)])
        w,fail = fit(mat,c)
        if fail:
            m.failures.append(dict(sites=len(ids),angle=k,problems=fail))
        a = line(m,ids,w,k)
        bill = price(m,base|{k:a},caps)["upper"]
        nominal.append(a)
        charges.append(bill)
        if bill<=TARGET or k==0:
            witnesses[k] = w
    k = t["trace"][0]["next"]
    need(charges[k]==t["trace"][1]["upper"],"Original added line")
    passed = [i for i,v in enumerate(charges) if v<=TARGET]
    best = int(np.argmin(charges))
    summary = dict(sites=len(ids),best=best,ceiling=charges[best],horizontal=charges[0],
                   horizontal_pass=charges[0]<=TARGET,count=len(passed),
                   outside=sum(1 for i in passed if min(i,ANGLES-i)>8),passes=passed)
    print("Single line",summary,flush=True)
    return dict(summary=summary,original=original,ids=ids,prices=nominal,
                upper=charges,rows=rows,witnesses=witnesses)


def run():
    data = load("angle264.json")
    check(data["inputs"])
    m = Family()
    trials = [test(m,x) for x in data["record"] if x["sites"] in (102,103)]
    need(len(trials)==2,"Arms")
    return dict(trials=trials,target=TARGET,lines=ANGLES,solver_fallbacks=m.failures)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("ablation264.json",encoded(dict(inputs=src,**run())),write)
