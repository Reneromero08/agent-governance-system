"""Sample base and pilot only after all spatial forecasts have been sealed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gas242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""
import numpy as np
from flint import ctx
from bound235 import load
from gas240 import measure,points,sites
from forecast242 import PLAN
from peel227 import need,lock,mode,save,encoded,digest

SRC = (PLAN,"gas242.py","forecast242.json","forecast242.py","sample242.json",
       "levels242.json","levels240.py","gas240.py","picard230.py","panel235.py",
       "pilot238.py","produce230.py","bound235.py","bound235.json","bound236.json","peel227.py")


def run(write):
    ctx.threads,ctx.prec = 1,192
    inputs = {k:digest(lock(k)) for k in SRC}
    angles = points()+sites(load("bound236.json")["options"],(7,))
    a,t = np.array([(k,float(z)) for k,z in angles]).T
    rows = []
    for n,h in enumerate(load("levels242.json")["test"]):
        rows.extend(measure(h["seed"],n,a,t))
        if n%4==0:
            print(n,h["seed"],flush=True)
    need(len(rows)==66 and all(len(row)==18 for row in rows),"Angular layout")
    save("gas242.json",encoded(dict(inputs=inputs,menu=[7],lifts=rows)),write)


if __name__=="__main__":
    run(mode())
