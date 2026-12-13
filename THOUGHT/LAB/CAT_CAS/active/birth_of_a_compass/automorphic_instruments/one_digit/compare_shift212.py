"""Generate six new reference weights without using the predicted values.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh compare_shift212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
from band212 import check, committed, finish, options, pins, require
from gas_gap208 import align
from grid204 import build
from shift212 import NEW
import grids206
import reach212
from accurate_wave import Contour

NAMES = tuple(map(str,NEW))
SOLVE = ((.202,.244),232,480,.29,1.534,320)
PROJ = {"first": ((.242,.239,.222,.219,.210,.203),480,.43,1.528,320),
        "second": ((.245,.242,.225,.222,.213,.206),496,.61,1.534,304)}
SRC = ("compare_shift212.py","SHIFT212.md","shift212.py","reach212.py","grid204.py","grids206.py",
       "score198.py","gas_gap208.py","../spectral_60_70/accurate_wave.py","../hardening/collocation.py",
       "../spectral_160_170/panel160.py","catalogue.json","eleven.json","shift.json")


class SmallContour(Contour):
    """Keep all quadrature nodes and bound memory per worker."""
    def scaled_k(self,args,r):
        x,ids = np.unique(args.ravel(),return_inverse=True)
        v = np.concatenate([Contour.scaled_k(self,x[i:i+256],r) for i in range(0,len(x),256)])
        return v[ids].reshape(args.shape)


def grid(*rule):
    g,c = build(*rule)
    return g,SmallContour(c.angle,c.t,c.cosh,c.sinh,c.weights)


def run(args):
    committed("shift")
    src = pins(*SRC)
    forms = align(check("catalogue.json")["forms"],check("eleven.json")["packets"],11)
    require(len(forms)==35 and 1<=args.workers<=4 and len(set(NAMES))==6,"Reference panel")
    system = grid(*SOLVE)
    grids = {s:{p:grid((h,),int(p),*cfg) for p,h in zip(NAMES,hs,strict=True)}
             for s,(hs,*cfg) in PROJ.items()}

    def compare(i):
        f = forms[i]
        return dict(index=f["index"],packet=i,reference=reach212.references(f,system,grids))

    order = list(range(len(forms)))
    rows = []
    with patch.multiple(reach212,NEW=NAMES,SOLVE=SOLVE,PROJ=PROJ),patch.object(grids206,"PRIMES",NAMES), \
            ThreadPoolExecutor(max_workers=min(3,args.workers)) as pool:
        for row in pool.map(compare,order if args.write else order[::-1]):
            rows.append(row)
            if len(rows)%5==0:
                print(len(rows),"reference states",flush=True)
    if not args.write:
        rows.reverse()
    faults = [x["index"] for x in rows if x["reference"]["faults"]]
    gaps = {p:max(x["reference"]["gaps"][p] for x in rows) for p in NAMES}
    print("Faults",faults,"spread",gaps)
    finish("shift_refs.json",src,args.write,rows=rows,system=SOLVE,projections=PROJ,primes=NAMES,
           faults=faults,gaps=gaps,
           scope="Numerical cross-checks using the two reference spectral estimates on the same 35 states.")


if __name__=="__main__":
    run(options(__doc__))
