"""Evaluate the blinded clock and external targets after predictions are sealed.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *

import emit
from reader import shell5

def score(packets):
    return dict(digest=sha256(json.dumps(packets,separators=(",",":")).encode()).hexdigest(),
                radius=packets["radius"],boxes=list(map(rect,shell5(packets))))

def ratio_check(z,y):
    # Matched access to the target itself at three times its angular order.
    candidates=[]
    for b,d,k in [(z.real,y.real,3),(z.imag,y.imag,1)]:
        if not b.contains(0):
            candidates.append((d/b+k)/4)
    if not candidates:
        return None
    ans=candidates[0]
    for a in candidates[1:]:
        ans=ans.intersection(a)
    return box(ans)

if __name__=="__main__":
    key=get("key")
    phase=get("phase")
    predictions=get("forecast")
    holdout=[score(emit.calibration(key,j)) for j in (3,4)]
    targets=[score(emit.target(k)) for k in (3,2)]
    n=emit.instrument()
    truth=(acb(2,-1)**n/5**(n//2)).real**2
    grades=[]
    actual=get("../picard_raw/results")["rows"]
    for match,preds in zip(phase["matches"],predictions,strict=True):
        continuation=[[unrect(p).overlaps(unrect(h["boxes"][0])) for p in match["next"]] for h in holdout]
        hits=[[unrect(p["triple"]).overlaps(unrect(x)) for p,x in zip(preds,t["boxes"],strict=True)]
              for t in targets]
        ratios=[ratio_check(unrect(p["first"]),unrect(z)) for p,z in zip(preds,targets[0]["boxes"],strict=True)]
        grades.append(dict(middle=key["order"][match["middle"]]==1,phase=unpack(match["phase"]).contains(truth),
                           continuation=continuation,hits=hits,matched=ratios,
                           rank_sound=all(p["floor"]<=g["actual"] for p,g in zip(preds,actual,strict=True)),
                           fours=[i for i,p in enumerate(preds) if p["floor"]==4]))
    out=dict(holdout=holdout,targets=targets,grades=grades,physical=box(truth))
    record("grade",out)
    print(grades)
