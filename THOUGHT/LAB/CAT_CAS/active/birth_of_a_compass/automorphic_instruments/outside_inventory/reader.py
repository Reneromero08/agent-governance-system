"""Use the known reference and a binary sign model. No source input.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family
"""
from core import *


def infer(q,replies):
    B=Basis()
    count=len(q["chosen"])
    differences=0
    for j,((p,row),(a,b)) in enumerate(zip(q["chosen"],replies["asked"],strict=True)):
        need(a!=5 and b in (a,10-a),"sign")
        need(B.add(row,1<<j)[0],"dependence")
        differences|=int(a!=b)<<j
    bits=sum(dot(B.solve(1<<i),differences)<<i for i in range(count))
    out=[10-a if dot(bits,row) else a for (p,row),a in zip(q["held"],replies["baseline"],strict=True)]
    return dict(bits=bits,answers=out)


if __name__=="__main__":
    guard(["questions","replies"],"forecast")
    save("forecast",infer(load("questions"),load("replies")))
