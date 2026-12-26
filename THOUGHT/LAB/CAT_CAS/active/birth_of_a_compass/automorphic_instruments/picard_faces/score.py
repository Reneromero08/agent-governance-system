"""Compare both faces using only the observed signal boxes and the prior predictions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the predicted four Picard phase faces by spatial projection
OFF-FRAME: one occupied odd window and joint branch, full spatial chart, modular translation and scalar Mellin return
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import get,unrect,acb,arb,ctx,record,need
from collections import Counter
ctx.prec=336


def extract(samples,axis,side):
    # Unit ratio of the angular completion to the reflected opposite order.
    rows=[(j,z) for j,z in enumerate(samples) if (j>>axis)&1==side]
    if any(z.contains(0) for j,z in rows):
        return None
    z=acb(1)
    for j,w in rows:
        parity=(j.bit_count()-side)%2
        z*=w.conjugate() if parity else w
    if z.contains(0):
        return None
    return z/z.conjugate()


def test(rows,shift,forecast):
    cases=[]
    for i,row in enumerate(rows):
        vs=list(map(unrect,row[16*shift:16*shift+16]))
        active=(i-1)//2 if i else -1
        for j,ref in enumerate(forecast["rows"]):
            expected=1+(i-1)%2 if active==j else 0
            options=[acb(*map(arb,z)) for z in ref["values"]]
            both=[]
            for side in (0,1):
                z=extract(vs,j,side)
                both.append(z)
                case=dict(row=i,axis=j,side=side,target=expected,active=active==j)
                if z is None:
                    case.update(status="unresolved")
                else:
                    fits=[l for l,t in enumerate(options) if t.overlaps(z)]
                    state=("miss" if expected not in fits else "unique" if len(fits)==1 else "multiple")
                    case.update(status=state,possible=fits,radius=float(z.rad().upper()))
                cases.append(case)
            if all(z is not None for z in both):
                need(both[0].overlaps(both[1]),"opposite faces")
    return cases


if __name__=="__main__":
    need(Path("sensor.sha256").exists(),"unsealed")
    rows=get("spatial")
    forecast=get("../blind_period/window")
    out=[]
    for shift in range(2):
        cases=test(rows,shift,forecast[shift])
        for active in (True,False):
            print(shift,active,Counter(x["status"] for x in cases if x["active"]==active))
        for i in range(4):
            print(i,[(r["status"],r.get("possible",[])) for r in cases if r["axis"]==i and r["active"]])
        out.append(cases)
    record("checked",out)
