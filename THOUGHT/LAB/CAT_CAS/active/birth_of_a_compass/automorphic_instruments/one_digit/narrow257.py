"""Repeat wide even intervals on a lower grid selected solely by reference widths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh narrow257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import argparse
import json
from math import ceil,pi
from pathlib import Path

from cosine257 import GROUPS,MODES,PRIMES,grid,solve,check_modes
from peel227 import lock,need,digest,save,encoded

WIDTH = 3000000000


def select(r):
    return any(hi-lo>WIDTH for p in PRIMES for lo,hi in r["primes"][str(p)]["weights"])


def lower(seed):
    h = max(335,grid(seed)[2][0]-47)
    m = ceil((pi*float(seed)/2+44)/(2*pi*h/1000))
    return m,m+1,(h,674)


def run(g,write):
    check_modes()
    old = f"cosine257_{g}.json"
    names = (old,"cosine257.py","lower256.py","refine252.py","even230.py","grade230.py")
    src = {f:digest(lock(f)) for f in names}
    src["narrow257.py"] = digest(Path(__file__).read_bytes())
    prior = json.loads(lock(old))
    rows = []
    for u in prior["rows"]:
        if not select(u):
            continue
        z = u["seed"]
        r = solve(z,lower(z))
        rows.append(dict(id=u["id"],**r))
        widths = [max(b-a for a,b in v["weights"]) for v in r["primes"].values()]
        print(u["id"],z,r["grid"],widths,flush=True)
    save(f"narrow257_{g}.json",encoded(dict(inputs=src,rows=rows,trigger=WIDTH,
                                             modes=MODES,precision=192)),write)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    arg = ap.add_mutually_exclusive_group(required=True)
    arg.add_argument("--write",action="store_true")
    arg.add_argument("--check",action="store_true")
    ap.add_argument("--group",type=int,choices=range(GROUPS))
    args = ap.parse_args()
    for g in (range(GROUPS) if args.group is None else [args.group]):
        run(g,args.write)
