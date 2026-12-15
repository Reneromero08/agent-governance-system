"""Thin time positions across the whole schedule with explicit joint prices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh refit264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
import numpy as np
from prices264 import Family,incumbent,fit,SRC,D,SCALE_PRICE,TARGET,UNIT,AXES
from grade254 import load
from peel227 import lock,need,digest,encoded,mode,save

FILES = SRC+("refit264.py","REFIT264.md","gain263.json","opt263.json","pool264.json")


def visit(model,base,weights,log,save_best,scale):
    ids = base
    rows = weights
    streak = solves = reuse = 0
    best = (len(ids),61192095)
    while len(ids)>120 and streak<4:
        rates = [F(a,sum(abs(t) for t in r) or 1) for a,r in zip(scale,rows,strict=True)]
        def cost(k):
            return sum(a*abs(r[k]) for a,r in zip(rates,rows,strict=True)),-ids[k]
        drop = sorted(range(len(ids)),key=cost)[:2 if len(ids)>220 else 1]
        keep = [j for j in range(len(ids)) if j not in drop]
        lost = [ids[k] for k in drop]
        ids = [ids[k] for k in keep]
        x = np.stack([model.mat[j] for j in ids])
        used = []
        for i,r in enumerate(rows):
            if any(r[k] for k in drop):
                rows[i],problems = fit(x,model.obj[i])
                if problems:
                    model.failures.append(dict(ids=ids,axis=AXES[i],problems=problems))
                used.append(AXES[i])
                solves += 1
            else:
                # A dual with zero mass on a removed site survives unchanged.
                rows[i] = [r[k] for k in keep]
                reuse += 1
        bill = model.evaluate(ids,rows)
        log.append(dict(scale=scale,dropped=lost,refitted=used,price_hash=digest(encoded(rows)),**bill))
        if bill["passed"]:
            best = (len(ids),bill["upper"])
            save_best(ids,rows,bill,len(log)-1)
            streak = 0
        else:
            streak += 1
        if len(ids)%25==0 or streak:
            print("Costs",scale,len(ids),bill.get("upper"),flush=True)
    return dict(scale=scale,solves=solves,reuse=reuse,best=best,stopped=len(ids),failures=streak)


def run():
    model = Family()
    base,weights = incumbent()
    first = load("pool264.json")
    empty = "prefix" not in first["summary"]["best"]
    need(first["ids"]==base and first["summary"]["beats_prefix"] and empty,"Initial miss")
    original = model.evaluate(base,weights)
    opt = None
    def save_best(ids,rows,bill,index):
        nonlocal opt
        key = (len(ids),bill["upper"],ids)
        if opt is None or key<opt[0]:
            opt = (key,dict(ids=ids,rows=[row[:] for row in rows],bill=bill,index=index))
    save_best(base,weights,original,-1)
    record = []
    arms = [visit(model,base,weights[:],record,save_best,s) for s in ([1]*5,[8,2,8,1,1])]
    (n,upper,ids),best = opt
    s = dict(original=len(base),sites=n,upper=upper,sub220=n<=220,late=sum(j>=128 for j in ids),
             late_dropped=sum(j>=128 and j not in ids for j in base),prefix_result="both failed",
             inspected=len(record),rechecked=sum(t["sites"] for t in record))
    need(model.evaluate(ids,best["rows"])==best["bill"],"Price or row changed")
    print("Refit",s,arms,flush=True)
    return dict(summary=s,selected=best,arms=arms,trace=record,solver_fallbacks=model.failures,
                grid=D,residual_unit=SCALE_PRICE,unit=UNIT,axes=AXES,target=TARGET)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in FILES}
    save("refit264.json",encoded(dict(inputs=src,**run())),write)
