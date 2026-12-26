"""Compare raw readings. A pass at a point is never reported as proof.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test level descent and separate committed dilation rivals with spatial measurements
OFF-FRAME: holomorphic weight-one congruence cusp forms, common prefix and spatial access
"""
from shared import *


def defects(row,t):
    x,y,*a=map(value,row)
    out=[abs(y/C(0,t)-x)]
    if a:
        out.append(abs(a[0]/C(2,t)+x))
    # If the observations each err by E, a null has discrepancy <= 2E.
    # For guaranteed rejection for every such observation require > 4E.
    d=max(out,key=float)
    return dict(gap=[float(z) for z in out],reject=bool(d>4*E))


if __name__=="__main__":
    guard(["raw","coin"],"verdict")
    data=load("raw")
    t=height(load("coin")["seed"])
    reports=[]
    for i,row in enumerate(data["announced"]):
        seq=[defects(test[i],t) for test in data["fresh"]]
        first=next((k for k,r in enumerate(seq) if r["reject"]),None)
        reports.append(dict(announced=defects(row,R(39)/20),fresh=seq,first=first))
    save("verdict",reports)
