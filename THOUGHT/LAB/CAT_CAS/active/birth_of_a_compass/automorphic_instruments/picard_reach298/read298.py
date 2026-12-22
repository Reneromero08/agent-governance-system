"""Estimate every coefficient unconditionally. This process has no forecasts.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh guard298.py read --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast which omitted Gaussian prime coordinates will transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: prospective numerical stability test under supplied automorphy
"""

import json
from pathlib import Path
from math import sqrt
from geometry298 import PARITIES,FITS,NORMS,kernel,fresh,dual,reverse,check,np


def read(fit,addresses,design):
    k = kernel(fit["r"])
    out = {}
    for p,rows in design.items():
        check([tuple(a) for a in addresses[p]]==rows[0].free,"order")
        x = np.asarray(fit[p]["coef"])
        check(len(x)==len(rows[0].free) and x[0]==1,"support")
        if p=="even":
            known = dict(zip(rows[0].free,x.tolist(),strict=True))
            da = sqrt(known[4,3]+1-known[2,1]**2)
            check(da>0,"anchor")
        D,g = dual(rows,k)
        b = np.concatenate([u.A(k)@x for u in rows])
        out[p] = dict(full=(D@b).tolist(),sham=(D@reverse(b)).tolist(),geometry=g)
    for key in ("full","sham"):
        out[key] = [[m+da*w,m-da*w] for m,w in zip(out["even"][key],out["odd"][key],strict=True)]
    out["anchor_gap"] = da
    return out


def run():
    data = json.loads(Path("waves298.json").read_bytes())
    check(data["ok"],"masked fit")
    designs = [{p:fresh(m,q,p) for p in PARITIES} for m,q in FITS]
    rows = []
    for row in data["rows"]:
        fits = [read(f,a,d) for f,a,d in zip(row["fits"],data["addresses"],designs,strict=True)]
        rows.append(dict(seed=row["seed"],fits=fits))
        print(row["seed"],"all primes",len(fits[0]["full"]),flush=True)
    return dict(norms=NORMS,rows=rows)
