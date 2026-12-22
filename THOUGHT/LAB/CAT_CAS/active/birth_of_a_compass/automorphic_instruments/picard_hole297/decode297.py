"""Project fresh coprime residuals onto three contrast vectors.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh guard297.py decode --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict both weights of an interior omitted prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 58.25 <= r < 60.25
OFF-FRAME: numerical transfer under supplied global and paired symmetries
"""

import json
from pathlib import Path
from math import sqrt
import numpy as np
from geometry297 import FITS,check,kernel,fresh,dual,reverse


def predict(t,ma,da):
    w,u,v = (float(x) for x in t)
    m,d = (u-v)/2,w*da
    return dict(odd=[w,u,v],values=[m+d,m-d,m,m*ma+d*da,m*ma-d*da],mixed=abs((u+v)/2-w*ma))


def decode(fit,addresses,panels):
    k = kernel(fit["r"])
    check([tuple(a) for a in addresses]==panels[0].free,"support")
    c = np.array(fit["coef"])
    low = dict(zip(panels[0].free,c,strict=True))
    check(low[2,1]==1,"unit")
    ma = -float(low[4,3])/2
    da = sqrt(-float(low[11,2])+2-3*ma*ma)
    check(da>0,"anchor")
    D,diagnostic = dual(panels,k)
    residual = np.concatenate([b.A(k)@c for b in panels])
    full = predict(D@residual,ma,da)
    sham = predict(D@reverse(residual),ma,da)
    moved = max(abs(x-y) for x,y in zip(full["values"][:2],sham["values"][:2],strict=True))
    return dict(anchor=[ma,da],dual=diagnostic,full=full,sham=sham,moved=moved)


def run():
    data = json.loads(Path("wave297.json").read_bytes())
    check(data["ok"],"reconstruction")
    designs = [fresh(m,q) for m,q in FITS]
    rows = []
    for row in data["rows"]:
        rec = dict(seed=row["seed"])
        try:
            fits = [decode(f,t,p) for f,t,p in zip(row["fits"],data["addresses"],designs,strict=True)]
            rec.update(fits=fits,ok=all(f["moved"]>1e-4 and f["full"]["mixed"]<1e-5 for f in fits))
            print(row["seed"],rec["ok"],fits[0]["moved"],fits[0]["full"]["mixed"],flush=True)
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            rec.update(ok=False,error=str(error))
        rows.append(rec)
    return dict(rows=rows,ok=all(x["ok"] for x in rows))
