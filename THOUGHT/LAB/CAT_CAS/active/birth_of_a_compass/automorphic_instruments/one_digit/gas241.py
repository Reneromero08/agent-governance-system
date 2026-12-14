"""Generate only the frozen base and probe 7, then a separately sealed follow-up at 6.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gas241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

import argparse
import numpy as np
from flint import ctx
from gas240 import measure,points,sites
from companion241 import PLAN
from bound235 import load
from peel227 import lock,save,digest,encoded,need

SRC = (PLAN,"gas241.py","forecast241.json","forecast241.py","levels241.json","levels240.py",
       "gas240.py","picard230.py","panel235.py","pilot238.py","produce230.py","bound235.py",
       "bound235.json","bound236.json","peel227.py")


def run(second,write):
    ctx.threads,ctx.prec = 1,192
    inputs = {k:digest(lock(k)) for k in SRC}
    if second:
        for k in ("first241.json","screen241.json","screen241.py"):
            inputs[k] = digest(lock(k))
    menu = (6,) if second else (7,)
    angles = ([] if second else points())+sites(load("bound236.json")["options"],menu)
    a,t = np.array([(k,float(z)) for k,z in angles]).T
    rows = []
    for n,h in enumerate(load("levels241.json")["test"]):
        rows.extend(measure(h["seed"],n,a,t))
        print(n,h["seed"],flush=True)
    need(len(rows)==22 and all(len(r)==(2 if second else 18) for r in rows),"Angular layout")
    save(("second" if second else "first")+"241.json",
         encoded(dict(inputs=inputs,menu=menu,lifts=rows)),write)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--second",action="store_true")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check",action="store_true")
    g.add_argument("--write",action="store_true")
    a = p.parse_args()
    run(a.second,a.write)
