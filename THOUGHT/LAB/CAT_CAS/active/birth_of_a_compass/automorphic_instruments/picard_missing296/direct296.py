"""Post-seal comparator using direct folded odd Fourier projections.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh direct296.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover an omitted Gaussian prime from global automorphy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 56.20 <= r < 58.20
OFF-FRAME: cross-parity numerical diagnostic under supplied Hecke symmetry
"""

import json
from math import pi, ceil, sqrt
from pathlib import Path
from forecast296 import solve, FITS, P, A, pin, check, save
import numpy as np


def project(w,z):
    i,j = int(z.real),int(z.imag)
    sign = 1 if i*j*(abs(i)-abs(j))>0 else -1
    a,b = sorted((abs(i),abs(j)),reverse=True)
    check(a>b>0,"orbit")
    q = ceil(2*abs(z))+3
    h = w.k.r/(2*pi*abs(z))
    return sign*float(w.recover(q,h)[a-1,b-1]/(h*w.k(np.array([w.k.r]))[0]))


def direct(seed):
    w,_ = solve(seed,*FITS[1][:3])
    low = {(int(i),int(j)):float(t) for i,j,t in zip(w.u,w.v,w.coef,strict=True)}
    ma = -low[4,3]/2
    da = sqrt(-low[11,2]+2-3*ma**2)
    t,u,v = [project(w,z) for z in [P,P*A,P*A.conjugate()]]
    m,d = (u-v)/2,t*da
    return dict(seed=seed,projected=[t,u,v],values=[m+d,m-d,m,m*ma+d*da,m*ma-d*da])


if __name__=="__main__":
    paths = ["forecast296.json","forecast296.py","direct296.py"]
    rows = [direct(x["seed"]) for x in json.loads(Path(paths[0]).read_bytes())["rows"] if "fits" in x]
    save("direct296.json",dict(inputs={p:pin(p) for p in paths},rows=rows))
