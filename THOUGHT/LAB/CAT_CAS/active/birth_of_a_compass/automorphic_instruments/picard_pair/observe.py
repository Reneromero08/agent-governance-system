"""Resolve equality, intensity-only ties and zeros as separate events.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired Hecke span over one certified Picard window
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
from fractions import Fraction as F
from pathlib import Path
import json
import sys

from segment import need, read, SCALE, certificate, D


def observe(data,record):
    need(record["complete"] and not record["unresolved"],"incomplete coverage")
    # pi > 3.14, 64 < r < 65, t <= 12. See PAIR.md.
    upper = (F(65**2+1,4)*F(65**2+9,4))/(2*F(314,100)**4)
    cap = 5800
    need(upper<cap and 12**2+2*9<64**2,"completion envelope")
    minimum = record["quadrature_lower"]*1000//(SCALE*cap)
    out = []
    cuts = 0
    for key,events in record["roots"].items():
        for p in events:
            event = dict(kind=key,lo=p["lo"],hi=p["hi"],direction=p["direction"])
            if key=="odd":
                l,r = p["even"]
                need(l>0 or r<0,"possible common zero")
                event["signal_milli_lower"] = max(l,-r)*1000//(SCALE*cap)
                if r<0:
                    cuts -= p["direction"]
            out.append(event)
    out.sort(key=lambda p:p["lo"])
    need(all(a["hi"]<b["lo"] for a,b in zip(out,out[1:])),"intersecting boxes")
    first,last = data["rows"][0],data["rows"][-1]
    eps = data["value_error"]
    need(first["even"][0][0]>eps and last["even"][-1][1]<-eps
         and last["odd"][-1][1]<-eps,"phase endpoints")
    n = {k:len(r) for k,r in record["roots"].items()}
    return dict(divisor=D,signal_milli_lower=minimum,
                amplitude_ties=n["odd"],opposites=n["even"],
                intensity_ties=n["odd"]+n["even"],zeros=[n["plus"],n["minus"]],
                negative_ray_index=cuts,events=out)


if __name__=="__main__":
    current = read()
    primary = certificate(current)
    need(primary==json.loads(Path("segment.json").read_bytes()),"primary drift")
    result = observe(current,primary)
    if sys.argv[1:]==["--check"]:
        need(result==json.loads(Path("events.json").read_bytes()),"event drift")
        print("Observation classes reproduced")
    else:
        need(len(sys.argv)==1,"usage [--check]")
        print(json.dumps(result,indent=1))
