"""Enclose the ordered norm-61 pair with both independent mixed Gaussian products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cosine256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import argparse
from pathlib import Path
from math import ceil,pi

from cosine254 import solve,BASE
from sample242 import seeds
from peel227 import digest,lock,encoded,save,need

# (2+i)(6+5i)=7+16i and (2+i)(6-5i)=17-4i.
MODES = ((2,1),(4,3),(6,5),(16,7),(17,4))


def grid(seed):
    r = float(seed)
    # Keep y/(y^2+x^2+z^2)<2. Retain both mixed modes of norm 305.
    h = max(505,min(580,int(1000*r/86)))
    m = ceil((pi*r/2+(51 if r<28 else 46))/(2*pi*h/1000))
    need(m>=18,"Product radius")
    need(h>500 and 674**2 + 500000<10**6,"Inversion range")
    return m,m+1,(h,674)


def run(group,write):
    # Check that the sealed predictions exist in the current revision.
    # Never decode them or pass them to a numerical fit.
    seals = {k:digest(lock(k)) for k in ("prices256.json","sealed256.json")}
    src = {k:digest(lock(k)) for k in BASE+('cosine254.py',)}
    src["cosine256.py"] = digest(Path(__file__).read_bytes())
    levels = seeds()
    # Interleave expensive high levels for a balanced two-worker replay.
    rows = []
    for i in range(group,76,2):
        r = solve(levels[i],shape=grid(levels[i]),modes=MODES)
        rows.append(dict(id=i,**r))
        print(i,"widths",[b-a for a,b in r["weights"]],flush=True)
    save("cosine256_"+str(group)+".json",
         encoded(dict(inputs=src,seals=seals,modes=MODES,precision=192,rows=rows)),write)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--write",action="store_true")
    action.add_argument("--check",action="store_true")
    cli.add_argument("--group",type=int,choices=(0,1))
    args = cli.parse_args()
    for part in ((0,1) if args.group is None else (args.group,)):
        run(part,args.write)
