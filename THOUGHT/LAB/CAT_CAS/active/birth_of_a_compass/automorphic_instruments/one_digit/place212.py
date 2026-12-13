"""Separate the number of reflection pairs from how far the heights reach.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh place212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np

from band212 import check, committed, finish, options, pins, require
from choose188 import blind_map, loan
import reflect212 as joint

# Keep the first 35 pairs in every arm. Add nine interleaved readings
# inside the original reach, or respace the original 17 over a wider range.
DENSE = (*joint.SCHEDULE,*range(40,57,2))
SPREAD = (21,24,28,31,35,38,41,45,48,51,55,58,62,65,68,72,75)
ARMS = {"dense": DENSE, "spread": SPREAD}
SRC = ("place212.py","reflect212.py","REFLECTION212.md","choose188.py","../hidden_41/design.py",
       "eleven.json","extension.json","reflection.json")


def solve(job):
    packet,ext = job
    x,receipt = loan([v/1e6 for v in packet])
    fit = ext["fits"]["11"]["values"]
    r = fit["r"]
    start = np.r_[x,[fit[str(p)] if p<=89 else 0. for p in joint.P[11:]],0.]
    pre = joint.sites(r)[:35]
    shift = np.log(2*np.pi*53/r)
    # Share kernels only at identical heights. Each solve gets its own
    # rows. Zero rows are unused padding for the common array format.
    both = sorted(set(DENSE+SPREAD))
    union = np.r_[pre,shift+np.array(both)/100]
    k,dk = joint.design.kernel(union,r)
    result = {}
    for name,seq in ARMS.items():
        loc = [*range(35),*(35+both.index(s) for s in seq)]
        require(len(set(union[loc]))==len(loc) and len(loc) in (52,61),"Duplicate site")
        def choose(matrix):
            a,b = np.split(matrix,2)
            return np.vstack([np.pad(q[loc],((0,61-len(loc)),(0,0))) for q in (a,b)])
        result[name] = joint.estimate(start,choose(k),choose(dk),len(loc))
    return dict(receipt=receipt,answers=result)


def run(args):
    committed("reflection")
    src = pins(*SRC)
    jobs = list(zip(check("eleven.json")["packets"],check("extension.json")["rows"],strict=True))
    require(max(DENSE)==57 and max(SPREAD)==75 and len(DENSE)==26 and len(SPREAD)==17,"Design")
    args.workers = 1
    with patch.object(joint.design,"LAST",joint.LAST):
        rows = blind_map(solve,jobs,args)
    for name in ARMS:
        z = [r["answers"][name] for r in rows]
        print(name,"max cell",max(v["cell_fraction"] for v in z),
              "max condition",max(t["condition"] for v in z for t in v["trace"]))
    finish("placements.json",src,args.write,rows=rows,arms=ARMS,
           prediction="Wider 52 beats denser 61 in maximum absolute error at 107 on every grid. "
                      "The wider 52 will be within .03 for all, the denser 61 will miss at least one.",
           scope="Secondary control after seeing the errors through 97. No 107 references read at design time. "
                 "Common anchor uses a 46-pair precursor at its original center, charged separately.")


if __name__ == "__main__":
    run(options(__doc__))
