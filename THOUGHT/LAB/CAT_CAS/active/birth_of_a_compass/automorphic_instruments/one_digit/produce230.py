"""Generate anonymous eight-site readings using only the odd sector and the published spectrum.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh produce230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""

import numpy as np
from picard230 import solve,extend,sum_rows,SEEDS
from peel227 import digest,encoded,lock,mode,need,save
from angular229 import DESIGNS,TICKS

RADIUS = 68
SITES = DESIGNS["eight"][0]
INPUTS = ("PICARD_PLAN230.md","picard230.py","produce230.py","angular229.py",
          "even230.py","predict230.py","peel227.py")


def logs(row,g):
    need(np.min(abs(row))>1e-12,"Zero angular reading")
    return np.rint((np.log(abs(row))+g)*TICKS).astype(np.int64).tolist()


def produce(seed,j):
    w,errors = solve(seed)
    need(np.all(errors<[1e-8,1e-8,1e-11]),"Odd diagnostic")
    vals,_,_,_ = sum_rows(extend(w,RADIUS),RADIUS,SITES)
    gain = (j-3)*np.log(2.)
    return [logs(x,gain) for x in vals]


def run(write):
    src = {f:digest(lock(f)) for f in INPUTS}
    rows = []
    for j,r in enumerate(SEEDS[1:],1):
        rows.append(produce(r,j))
        print("Completed odd seed",r,flush=True)
    data = encoded(dict(inputs=src,scale=TICKS,sites=SITES,rows=rows))
    save("picard230.json",data,write)
    print("Angular inputs",digest(data))


if __name__=="__main__":
    run(mode())
