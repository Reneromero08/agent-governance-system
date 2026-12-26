"""Audit the stricter circumscribed input disk requirement separately.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the predicted four Picard phase faces by spatial projection
OFF-FRAME: one occupied odd window and joint branch, full spatial chart, modular translation and scalar Mellin return
"""
from score import *


if __name__=="__main__":
    out=[]
    rows=get("spatial")
    for shift,cases in enumerate(get("checked")):
        audit=[]
        for c in cases:
            v=rows[c["row"]][shift*16:shift*16+16]
            inputs=[unrect(x) for j,x in enumerate(v) if (j>>c["axis"])&1==c["side"]]
            unsafe=sum(not abs(z.mid())>z.rad() for z in inputs)
            status=c["status"] if not unsafe else "unresolved"
            audit.append(dict(**c,unsafe=unsafe,final=status))
        for flag in (True,False):
            print(shift,flag,Counter((r["final"],r["unsafe"]) for r in audit if r["active"]==flag))
        out.append(audit)
    record("audit",out)
