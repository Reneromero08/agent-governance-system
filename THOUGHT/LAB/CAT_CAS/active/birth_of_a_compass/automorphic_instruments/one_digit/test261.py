"""Check every wrong binding, replicated center, control cost and frozen forecast.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh test261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from collections import Counter
from unittest.mock import patch
import numpy as np
from grade261 import UNIT,RADIUS,disjoint
from contour260 import Q,series,proposals
from grade254 import load,check
from search261 import select
from peel227 import need,lock,save,encoded,digest,mode

SRC = ("test261.py","PLAN261.md","CLUSTERPLAN261.md","posterior260.json","contour260.py",
       "grade261.py","grade261.json","locate261.json","worlds261.json","cluster261.json",
       "resolution261.json","search261.py","grade254.py")


def grid_bill(polys,rows):
    # Count even final scalar residual checks omitted by the old
    # Newton-loop counter. Keep the exact original control.
    calls = Counter()
    pp = np.polynomial.polynomial
    fn = pp.polyval
    def counted(z,a,*args,**kw):
        kind = "scalar" if np.ndim(z)==0 else "array"
        calls[kind+"_"+("value" if len(a)==degree else "slope")] += int(np.size(z))
        return fn(z,a,*args,**kw)
    with patch.object(pp,"polyval",counted):
        for p,r in zip(polys,rows,strict=True):
            degree = len(p.coeffs())
            centers,cost = proposals(p)
            need(cost==r["grid"]["pairs"] and sorted(centers)==
                 [tuple(t["center"]) for t in r["grid"]["trials"]],"Changed baseline")
    need(calls["array_value"]==calls["array_slope"]==sum(r["grid"]["pairs"] for r in rows)
         and calls["scalar_value"]>=calls["scalar_slope"],"Accounting")
    return dict(calls)


def assignment(rows,truth):
    # Bound ALL wrong pairings by the enclosure of each reference root.
    # No further argument integrations or phase probes are used here.
    grid = []
    for j,r in enumerate(rows):
        t = truth[j]
        disks = r["moments"]["arms"]["packed"]
        need(disjoint(disks) and select(disks*2)==disks and not t["mistakes"] and
             len(t["points"])==len(disks)==r["total"]==t["rectangle"]["count"],"Inventory")
        trial = []
        for wave in truth:
            found = []
            for d in disks:
                x,y = [m*(UNIT//Q) for m in d["center"]]
                a = d["radius"]*(UNIT//Q)
                distances = [(p["reference"][0]-x)**2+(p["reference"][1]-y)**2
                             for p in wave["points"]]
                need(all(q<(a-RADIUS)**2 or q>(a+RADIUS)**2 for q in distances),"Straddle")
                found.append(sum(q<a*a for q in distances))
            trial.append(sum(k==1 for k in found))
        need(trial[j]==len(disks),"Diagonal")
        grid.append(trial)
    counts = [sum(r[(j+k)%76] for j,r in enumerate(grid)) for k in range(76)]
    return dict(correct=counts[0],other_hits=sum(counts[1:]),tests=75*counts[0],
                wrong_full=[[j,l] for j,r in enumerate(grid) for l,v in enumerate(r)
                            if j!=l and v==r[j]],cyclic=counts)


def run():
    for name in SRC:
        if name.endswith(".json"):
            check(load(name).get("inputs",{}))
    guesses = load("locate261.json")
    rows = guesses["rows"]
    ref = load("grade261.json")
    s = ref["summary"]
    tables = load("posterior260.json")["rows"]
    witness = load("cluster261.json")
    data = load("worlds261.json")["summary"]
    t = guesses["summary"]
    m = t["moments"]
    bill = grid_bill(series(tables),rows)
    extra = grid_bill(series([dict(x=witness["vector"])]),[witness["first"]])
    costs = sum((Counter(r["moments"]["cost"]) for r in rows),Counter())
    pairs = assignment(rows,ref["rows"])
    need(pairs["cyclic"][1]==s["shifted"] and costs["pairs"]==m["all_pairs"],"Control")
    forecasts = dict(primary=m["primary"]>=400 and m["all_before_fallback"]>=70,
                     complete=m["packed"]["issued"]==417 and m["packed"]["max"]<=30000,
                     tight=m["packed"]["at_three"]>=330,clean=not s["problems"],
                     cheaper=m["all_pairs"]<bill["array_value"]+bill["scalar_slope"],
                     cluster=data["forecasts"] and data["left"]==0)
    recap = dict(forecasts=forecasts,baseline=bill,search=dict(costs),
                 duplicate_checks=76,fallback=[i for i,r in enumerate(rows) if r["moments"]["used"]],
                 witness_baseline=extra,paired=pairs)
    print(forecasts,bill,dict(costs),pairs["other_hits"],"wrong full",pairs["wrong_full"])
    return recap


if __name__=="__main__":
    write = mode()
    src = {n:digest(lock(n)) for n in SRC}
    save("test261.json",encoded(dict(inputs=src,**run())),write)
