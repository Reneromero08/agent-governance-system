"""Independent cosine grade from a list of spectral locations only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh even296.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover an omitted Gaussian prime from global automorphy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 56.20 <= r < 58.20
OFF-FRAME: cross-parity numerical diagnostic under supplied Hecke symmetry
"""

import json
import sys
from math import pi, sqrt
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"picard_powers295"))
from cosine295 import Grid, Kernel, ctx, address, project, save, pin, check

P,A = 30+11j,2+1j


def read(r,grids):
    ctx.prec,ctx.threads = 448,1
    k = Kernel(r)
    h = r/(36*pi)
    fits = []
    for g,heights,density in zip(grids,[(h,1.11*h,.63),(.97*h,1.07*h,.66)],
                                 [1.75,2.],strict=True):
        c,res = g.solve(k,heights)
        native = dict(zip(g.modes,c,strict=True))
        ma = float(native[address(A)])
        da = sqrt(float(native[address(A*A)])+1-ma*ma)
        check(da>0,"anchor")
        modes = [P,P*A,P*A.conjugate()]
        check(all(address(z) not in native for z in modes),"outside")
        m,u,v = [project(g,k,c,z,density) for z in modes]
        d = (u-v)/(2*da)
        fits.append(dict(values=[m+d,m-d,m,u,v],anchor=[ma,da],residual=float(res),
                         mixed=abs((u+v)/2-m*ma)))
    return dict(kernel=float(k.error),fits=fits)


def run():
    paths = ["centers296.json","even296.py","../picard_powers295/cosine295.py",
             "../one_digit/measure290.py","../one_digit/design282.py"]
    grids = [Grid(27,51),Grid(30,57)]
    rows = []
    for r in json.loads(Path(paths[0]).read_bytes()):
        check(56.20<=r<58.20,"band")
        try:
            row = read(r,grids)
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
            row = dict(failure=str(e))
        rows.append(dict(r=r,**row))
        print(r,row.get("failure","read"),flush=True)
    save("even296.json",dict(inputs={p:pin(p) for p in paths},rows=rows))


if __name__=="__main__":
    run()
