"""Recover comparison coefficients by a modular solve and two independent Fourier projections.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh weights214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from band214 import check, committed, finish, options, pins, require, FROZEN
from compare_shift212 import grid, SOLVE
from gas_gap208 import align
from shift212 import P
import grids206

EARLY = tuple(p for p in P if 37<=p<=47)
LATE = tuple(p for p in P if 53<=p<=163)
PROJECTIONS = {"first":((.202,.205,.208),163,480,.43,1.528,320),
               "second":((.203,.206,.209),163,496,.61,1.534,304)}
SRC = ("weights214.py","compare_shift212.py","grid204.py","grids206.py","score198.py","shift212.py",
       "gas_gap208.py","../spectral_60_70/accurate_wave.py","../hardening/collocation.py",
       "catalogue.json","eleven.json","selection.json","sparse.json")


def project(grids,r,coeff):
    # The same reduced wave yields all sine projections at a given height.
    # Choose by the denominator magnitude only, without using a predicted weight.
    require(len(coeff)==47,"Wrong input width")
    js = np.asarray(LATE)-1
    numerators,denominators = [],[]
    for g,c in grids:
        y = (g.reduced_sine[:,:47]*c.scaled_k(g.reduced_y[:,:47],r))@coeff
        u = g.raw_sine[:,js]
        numerators.append(u.T@y)
        denominators.append((u*u).sum(axis=0)*c.scaled_k(g.raw_y[0,js],r))
    best = np.argmax(abs(np.array(denominators)),axis=0)
    output = {}
    for j,(p,k) in enumerate(zip(LATE,best,strict=True)):
        a,b = numerators[k][j],denominators[k][j]
        require(b!=0 and np.isfinite(a/b),"Projection degeneracy")
        output[str(p)] = dict(height_index=int(k),denominator=float(b),value=float(a/b))
    return output


def measure(f,system,grids):
    fit = grids206.solve(system,f,"second")
    failed = []
    if (fit["rank"]!=231 or fit["terms"]!=232 or fit["residual"]>1e-6 or fit["through47"]>1e-5):
        failed.append("system")
    proj = {s:project(v,f["r" if s=="first" else "second_r"],f[s]) for s,v in grids.items()}
    values = {str(p):[f[s][p-1] for s in PROJECTIONS] for p in EARLY}
    for p in map(str,LATE):
        values[p] = [fit["primes"][p],*(proj[s][p]["value"] for s in PROJECTIONS)]
        if max(values[p])-min(values[p])>1e-6:
            failed.append(p)
    return dict(index=f["index"],system=fit,projections=proj,values=values,faults=failed)


def run(args):
    committed(*FROZEN,"selection")
    src = pins(*SRC)
    forms = align(check("catalogue.json")["forms"],check("eleven.json")["packets"],11)
    require(1<=args.workers<=4 and len(EARLY+LATE)==27,"Panel")
    system = grid(*SOLVE)
    grids = {s:[grid((h,),*cfg) for h in hs] for s,(hs,*cfg) in PROJECTIONS.items()}
    rows = []
    with patch.object(grids206,"PRIMES",tuple(map(str,LATE))),ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(lambda f:measure(f,system,grids),forms if args.write else forms[::-1]):
            rows.append(r)
            if len(rows)%5==0:
                print("Cross-checks",len(rows),flush=True)
    if not args.write:
        rows.reverse()
    bad = [v["index"] for v in rows if v["faults"]]
    print("Weight comparison faults",bad)
    finish("weights.json",src,args.write,system=SOLVE,projection=PROJECTIONS,rows=rows,faults=bad,
           scope="Two earlier 47-term vectors through 47. Above 47 one 232-mode solve and two sine projections.")


if __name__=="__main__":
    run(options(__doc__))
