"""Enclose the independent cosine contrasts before gas sampling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh companion240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from flint import ctx
from bound235 import load
from cosine239 import read,TARGET
from peel227 import lock,mode,save,digest,encoded,need

PLAN = "HORIZON_PLAN240.md"
SRC = (PLAN,"companion240.py","levels240.json","levels240.py","cosine239.py",
       "grade230.py","even230.py","bound235.py","peel227.py")


def run(write):
    inputs = {k:digest(lock(k)) for k in SRC}
    ctx.threads,ctx.prec = 1,224
    rows = [read(row["seed"]) for row in load("levels240.json")["test"]]
    need(len(rows)==16,"All levels required")
    save("companion240.json",encoded(dict(inputs=inputs,rows=rows,targets=TARGET,
         precision=224,cutoff=25,q=26,heights=(607,677))),write)


if __name__=="__main__":
    run(mode())
