"""Enclose the ordered norm-53 pair with both independent mixed Gaussian products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cosine255.py --check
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

# (2+i)(7+2i)=12+11i and (2+i)(7-2i)=16+3i.
MODES = ((2,1),(4,3),(7,2),(12,11),(16,3))


def grid(seed):
    r = float(seed)
    # Initial height .480 violated y/(y^2+x^2+z^2)<2 in both groups
    # before the first coefficient. Keep the Study 254 safe floor.
    h = max(505,min(598,int(1000*r/81)))
    m = ceil((pi*r/2+(44 if r<28 else 40))/(2*pi*h/1000))
    need(m>=17,"Product radius")
    need(h>500 and 674**2 + 500000<10**6,"Inversion range")
    return m,m+1,(h,674)


def run(group,write):
    # Check that the sealed predictions exist in the current revision.
    # Never decode them or pass them to a numerical fit.
    seals = {k:digest(lock(k)) for k in ("prices255.json","sealed255.json")}
    src = {k:digest(lock(k)) for k in BASE+('cosine254.py',)}
    src["cosine255.py"] = digest(Path(__file__).read_bytes())
    levels = seeds()
    # Interleave expensive high levels for a balanced two-worker replay.
    rows = []
    for i in range(group,76,2):
        r = solve(levels[i],shape=grid(levels[i]),modes=MODES)
        rows.append(dict(id=i,**r))
        print(i,"widths",[b-a for a,b in r["weights"]],flush=True)
    save("cosine255_"+str(group)+".json",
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
