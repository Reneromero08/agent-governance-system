"""Measure even companion rectangles without using the angular gas.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh companion241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

from flint import ctx
from bound235 import load
from cosine239 import read,TARGET
from peel227 import lock,mode,save,digest,encoded,need

PLAN = "BUY_PLAN241.md"
SRC = (PLAN,"companion241.py","levels241.json","levels241.py","cosine239.py",
       "grade230.py","even230.py","bound235.py","peel227.py")


def run(write):
    inputs = {k:digest(lock(k)) for k in SRC}
    ctx.threads,ctx.prec = 1,224
    rows = [read(row["seed"]) for row in load("levels241.json")["test"]]
    need(len(rows)==11,"All levels required")
    save("companion241.json",encoded(dict(inputs=inputs,rows=rows,targets=TARGET,
         precision=224,cutoff=25,q=26,heights=(607,677))),write)


if __name__=="__main__":
    run(mode())
