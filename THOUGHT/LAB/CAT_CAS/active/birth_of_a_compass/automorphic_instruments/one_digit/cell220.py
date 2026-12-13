"""Compare restoring the offending observations alone with a joint constrained refit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cell220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import nextafter
from unittest.mock import patch

import numpy as np

from band220 import check, committed, finish, options, pins, preflight, require, translated
from choose188 import blind_map
from digitbase import micro
import reach218
import shift212 as shift
import sparse214 as sparse

SRC = ("cell220.py","CELL220.md","extension.json",*reach218.SRC,*sparse.SRC)


def fixes(packet,weights):
    correction = {}
    for j,m in enumerate(packet):
        z = weights[j]
        if micro(z)!=m:
            bound = Q(2*m+(1 if Q(z)>Q(m,10**6) else -1),2*10**6)
            x = nextafter(float(bound),m/10**6)
            require(micro(x)==m,"Outside exact cell")
            correction[j] = x
    return correction


def fit(packet,original,fix,method,weights,h,dk,tail):
    start = np.r_[weights,0.]
    x = start.copy()
    n = len(x)
    active = sorted(fix)
    free = [j for j in range(n) if j not in fix]
    fixed = [fix[j] for j in active]
    prior = np.r_[np.full(11,np.sqrt(3)*2e6),np.zeros(tail-11),np.ones(n-tail-1),0.]
    trace = []
    if method=="clip":
        x[:-1] = original["weights"]
        x[-1] = original["trace"][-1]["dr"]
        x[active] = fixed
        trace = original["trace"]
        size = n
    else:
        require(method=="refit","Unknown method")
        size = len(free)
        for _ in range(3):
            j,b,s = shift.system(x,start,h,dk,prior)
            remaining = b-j[:,active]@(fixed-x[active])
            delta,_,rank,_ = np.linalg.lstsq(j[:,free]/s[free],remaining,rcond=None)
            prev = x.copy()
            x[active] = fixed
            x[free] += delta/s[free]
            require(np.isfinite(x).all(),"Nonfinite constrained fit")
            trace.append(dict(rank=int(rank),dr=float(x[-1]),step=float(max(abs(x-prev))),
                              residual=float(max(abs(j@(x-prev)-b)))))
    missed = [shift.P[j] for j in fixes(packet,x)]
    faults = []
    if missed:
        faults.append("cell")
    if any(v["rank"]!=size for v in trace):
        faults.append("rank")
    if any(abs(v["dr"])>=1e-6 for v in trace):
        faults.append("dr")
    return dict(weights=x[:-1].tolist(),trace=trace,faults=faults,missed=missed)


def measure(job,contour):
    i,packet,ext,initial = job
    f = initial["fit"]
    fix = fixes(packet,f["weights"])
    require(fix and "cell" in f["faults"],"Not a rounding failure")
    out = dict(packet=i,fixed={str(shift.P[j]):z for j,z in fix.items()})
    for method in ("clip","refit"):
        def solve(*args):
            return fit(packet,f,fix,method,*args)
        with patch.object(shift,"solve",solve):
            row = sparse.predict((i,packet,ext),contour)
        require(row["receipt"]==initial["receipt"],"Tape changed")
        if method=="clip":
            require(row["r"]==initial["r"] and row["fit"]["weights"][11:]==f["weights"][11:],"Clip drift")
        out[method] = row
    return out


def run(args):
    preflight(args.write)
    committed(*reach218.DATA,"eleven","extension")
    src = pins(*SRC)
    packets = check("eleven.json")["packets"]
    ext = check("extension.json")["rows"]
    for stage in (check("queue.json"),check("strategy.json")["arms"]["midpoint"]):
        for row in stage["additions"]:
            ext[row["packet"]] = row["extension"]
    with translated(reach218):
        bank = reach218.read()
    jobs = [(i,packets[i],ext[i],s) for i,(s,_) in enumerate(bank)
            if not s["abstained"] and "cell" in s["fit"]["faults"]]
    contour = sparse.BoundedContour.build(1.50,1216)
    args.workers = 1
    with patch.object(shift,"ARMS",{"108":shift.ARMS["108"]}), patch.object(shift.design,"LAST",shift.LAST), \
            patch.multiple(shift.joint,LAST=shift.LAST,P=shift.P):
        rows = blind_map(lambda job:measure(job,contour),jobs,args)
    for r in rows:
        print(r["packet"],list(r["fixed"]),[(k,r[k]["fit"]["faults"]) for k in ("clip","refit")])
    finish("cell.json",src,args.write,rows=rows,
           scope="Separate forecasts triggered by original cell failures. No original decisions changed.")


if __name__=="__main__":
    run(options(__doc__))
