"""Even parity inversion of fresh spectral locations, with no odd amplitudes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh cosine294.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict even Hecke structure and local Euler factors from fresh odd Picard modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 51.1 <= r < 54.1
OFF-FRAME: finite numerical spectral fits and three split primes
"""
from math import pi
from pathlib import Path
import json
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from measure290 import Grid,Kernel,ctx,targets
from design282 import check,pin,save


def solve_even(r,grids):
    ctx.threads,ctx.prec = 1,448
    k = Kernel(r)
    h = r/(36*pi)
    solves = []
    for grid,heights in zip(grids,[(h,1.11*h,.63),(.97*h,1.07*h,.66)],strict=True):
        c,res = grid.solve(k,heights)
        solves.append(dict(coeff=[float(c[i]) for i in grid.index],residual=float(res)))
    spread = max(abs(a-b) for a,b in zip(*(t["coeff"] for t in solves)))
    return dict(fits=solves,spread=spread,kernel=k.error,passed=bool(
        max(k.error,spread,*[s["residual"] for s in solves])<1e-6))


def run():
    files = ["cosine294.py","../one_digit/measure290.py","locations294.json"]
    inputs = {f:pin(f) for f in files}
    grids = Grid(26,49),Grid(28,55)
    rows = []
    for r in json.loads(Path("locations294.json").read_bytes()):
        check(51.1<=r<54.1,"range")
        try:
            row = solve_even(r,grids)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:
            row = dict(passed=False,failure=str(e))
        print(r,row["passed"],row.get("spread",row.get("failure")),flush=True)
        rows.append(dict(r=r,**row))
    save("even294.json",dict(inputs=inputs,modes=targets(),rows=rows))


if __name__=="__main__":
    run()
