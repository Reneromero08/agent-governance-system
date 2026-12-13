"""Test actual local fits and remove the extrapolation cap as a control.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh center216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import groupby
from unittest.mock import patch

import numpy as np

from band216 import committed, finish, options, pins, require, routed
import anchor200
import curve216
import digitbase
import forecast200 as base
from forecast202 import alarms
import geometry200
import search198
from window import grid

SRC = ("center216.py","CENTER216.md","curve216.py","curve.json","EdgeWindow.lean","JUMP216.md",
       "jump216.py","forecast202.py","forecast200.py","anchor200.py","search198.py","geometry200.py")
ARMS = ("incumbent","vertex","midpoint")


def uncapped(path,ceiling):
    u = [x["fit"]["wide"] for x in path]
    steps = [Q(w["r"])-Q(x["fit"]["global_r"]) for w,x in zip(u,path,strict=True)]
    dx = steps[-1]
    if any(z*dx<=0 or abs(abs(z)-Q(1,100))>Q(1,10**7) for z in steps):
        return None
    a,b,c = [Q(w["defect"]) for w in u]
    d = a-2*b+c
    if not (a>b>c and d>0):
        return None
    h = (b-c)/d-Q(1,2)
    end = Q(u[-1]["r"])
    if h<=0 or not 8<=end+h*dx<=ceiling:
        return None
    low,high = curve216.interval(h,curve216.SCALE)
    return dict(dx=str(dx),h=str(h),D=str(d),low=str(low),high=str(high),endpoint=str(end),
                midpoint=str((low+high)/2),vertex=float(end+h*dx))


def propose(band,records):
    def get(k):
        return digitbase.check("t%d_%s.json"%(band,k))
    edges = get("retry" if band==210 else "edges")
    paths = curve216.paths(get("search")["logs"],edges,get("queue") if band>=214 else None)
    out = []
    for i,key,steps in paths:
        seen = set()
        for j in range(2,len(steps)):
            triple = steps[j-2:j+1]
            if any(x["alarms"]!=["edge"] for x in triple):
                continue
            row = records[(band,i,key,j)]
            p = uncapped(triple,band+2)
            eligible = bool(p and Q(p["h"])<=8)
            require(eligible==row["eligible"],"Eligibility changed")
            if not p:
                continue
            arm = "retained" if eligible else "extra"
            if eligible:
                require(all(p[k]==row[k] for k in p) and row["first"]==(arm not in seen),"Proposal drift")
            out.append(dict(band=band,packet=i,path=key,end=j,arm=arm,first=arm not in seen,**p))
            seen.add(arm)
    return out


def centers(r):
    x,dx,u = [Q(r[k]) for k in ("endpoint","dx","midpoint")]
    return dict(incumbent=float(x),vertex=r["vertex"],midpoint=float(x+dx*u))


def attempt(band,packet,center):
    width = band+32
    line = grid(width,8)[0]
    powers = np.exp(-line[:,None]*np.log(np.arange(1,513)))
    with patch.multiple(base,WIDTH=width,CEILING=band+2,COUNT=4*(band+2-8)+1), \
            patch.object(anchor200,"WIDTH",width),base.band(), \
            patch.object(search198,"locate",return_value=dict(global_r=center)):
        trial = anchor200.anchor(packet,powers,base.kernels(line))
    step = trial["fit"]["wide"]
    flags = alarms(trial)
    if not 8<=step["r"]<=band+2:
        flags.append("outside")
    with patch.object(geometry200,"WIDTH",width):
        cost = geometry200.bill({20},{"20":step},[],1)
    return dict(center=center,fit=trial["fit"],ranks=trial["ranks"],alarms=flags,cost=cost)


def evaluate(r,f):
    refs = [Q(f[k]) for k in ("r","second_r")]
    t = [(v-Q(r["endpoint"]))/Q(r["dx"]) for v in refs]
    l,u = Q(r["low"]),Q(r["high"])
    inside = all(l<=x<=u for x in t)
    r.update(index=f["index"],forward=min(t)>=0,covered=inside,wide=u-l>=2,
             center_errors={k:float(max(abs(Q(x)-v) for v in refs)) for k,x in centers(r).items()})
    if r["first"]:
        for fit in r["fits"].values():
            worst = max(abs(Q(fit["fit"]["wide"]["r"])-v) for v in refs)
            fit.update(error=str(worst),accepted=not fit["alarms"],correct=worst<Q(1,1000))


def report(rows):
    def measure(xs):
        return dict(fits=len(xs),accepted=sum(x["accepted"] for x in xs),
                    correct=sum(x["accepted"] and x["correct"] for x in xs),
                    false=sum(x["accepted"] and not x["correct"] for x in xs),
                    cost=geometry200.add([x["cost"] for x in xs]) if xs else None)
    return dict(windows=len(rows),packets=len({(r["band"],r["packet"]) for r in rows}),
                covered=sum(r["covered"] for r in rows),wide=sum(r["wide"] for r in rows),
                backward=sum(not r["forward"] for r in rows),
                calls={k:measure([r["fits"][k] for r in rows if r["first"]]) for k in ARMS})


def run(args):
    committed("curve")
    src = pins(*SRC)
    archive = digitbase.check("t216_curve.json")
    src.update({k:v for k,v in archive["sources"].items() if k.endswith(".json")})
    records = {(r["band"],r["packet"],r["path"],r["end"]):r for r in archive["rows"]}
    rows = [r for b in curve216.BANDS for r in propose(b,records)]
    packets = {b:digitbase.check("t%d_eleven.json"%b)["packets"] for b in curve216.BANDS}
    with patch("builtins.open",side_effect=ValueError("No files in local fitting")), \
            patch("io.open",side_effect=ValueError("No files in local fitting")):
        for r in rows if args.write else rows[::-1]:
            if r["first"]:
                b = r["band"]
                r["fits"] = {k:attempt(b,packets[b][r["packet"]],x) for k,x in centers(r).items()}
    for b,group in groupby(rows,key=lambda t:t["band"]):
        ordered = curve216.align(digitbase.check("t%d_catalogue.json"%b)["forms"],packets[b],11)
        for r in group:
            evaluate(r,ordered[r["packet"]])
    table = {k:report([r for r in rows if r["arm"]==k]) for k in ("retained","extra")}
    for k,r in table.items():
        print(k,r["windows"],"wide",r["wide"],"covered",r["covered"],
              {a:[v[j] for j in ("fits","accepted","correct","false")] for a,v in r["calls"].items()})
    t = table["retained"]["calls"]
    extra = table["extra"]
    tests = dict(midpoint=t["midpoint"]["correct"]>=10,vertex=t["vertex"]["correct"]>=10,
                 incumbent=t["incumbent"]["correct"]<=4,wide=extra["wide"]>0,
                 miss=extra["covered"]<extra["windows"])
    finish("center.json",src,args.write,rows=rows,summary=table,tests=tests,
           scope="Retrospective local fits on earlier packets and a stress test. No wave or gas credit.")


if __name__=="__main__":
    run(options(__doc__))
