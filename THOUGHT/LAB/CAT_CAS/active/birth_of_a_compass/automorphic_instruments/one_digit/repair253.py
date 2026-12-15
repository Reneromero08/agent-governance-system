"""Replay frozen purchases after changing only the norm-37 sum projection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh repair253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from contextlib import contextmanager
from functools import cache
import json
from pathlib import Path
import numpy as np

import precision252
import predict253
from cube253 import certify,lookup
from emit253 import inputs,disturb,random_mask,ARMS
from grade252 import score
from grade253 import PATTERNS,load,references,summarize
from peel227 import digest,encoded,lock,mode,need,save
from predict253 import point
from transfer252 import line,support,quant,P,U,NOISE,width

SOURCE = ("budgets253.json","forecasts253.json","grades253.json","grade253.py",
          "cube253.py","transfer252.py","precision252.py","emit253.py","predict253.py")


@cache
def projection(p):
    t = np.arange(1535)/2
    x = support()
    need(len(x)==154 and np.count_nonzero(x==p)==1,"Support")
    M = np.cos(np.outer(t,.5*np.log(x)))
    w = np.kaiser(2*len(t)-1,17)[len(t)-1:]
    w[0] *= .5
    j = int(np.flatnonzero(x==p)[0])
    v = np.linalg.pinv(M*np.sqrt(w[:,None]),rcond=1e-10)[j]*np.sqrt(w)
    return quant((v-v.mean())*p**2)


def response(p,w):
    t = np.arange(1535)/2
    x = support()
    z = np.cos(np.outer(.5*np.log(x),t))@(np.asarray(w,dtype=float)/P)/x**2-(x==p)
    return dict(noise_ticks=round(width(w)*U),zero_sum=sum(w),
                leak_ticks=round(float(abs(z).sum())*U),
                nearest=[[float(x[i]),round(float(z[i])*U)] for i in np.argsort(-abs(z))[:8]])


@contextmanager
def replaced(p):
    # Local injection into two consumers only. Simulator masks are kept
    # fixed, including both attacks defined by the old mixed row.
    def new(r,extra=False):
        return projection(p) if r==p and not extra else line(r,extra)
    need(precision252.line is line and predict253.line is line,"Unexpected reader")
    precision252.line = predict253.line = new
    try:
        yield
    finally:
        precision252.line = predict253.line = line


def run(write):
    before = {k:digest(lock(k)) for k in SOURCE}
    budgets = load("budgets253.json")["rows"]
    old = load("forecasts253.json")["rows"]
    refs = references()
    out,points = [],[]
    with replaced(37):
        for j,(i,pattern,x,pilot) in enumerate(inputs()):
            b = budgets[j]
            m = old[j]
            need(b["tape"]==digest(encoded(pilot)),"Pilot changed")
            if pattern=="random":
                clean = point(x)
                bound = certify(x,refs[i])
                orig = m["clean"]
                need(abs((clean[0]-clean[1])-(orig[0]-orig[1]))<=2,"Changed contrast")
                out.append(dict(id=i,reference=refs[i],clean=score(clean,refs[i]),
                                pair=clean,cost=bound,pilots={}))
            row = out[-1]
            info = dict(pilot=score(point(pilot),refs[i]))
            noise = random_mask("final/"+str(i)+"/"+pattern)
            for arm in ARMS:
                ticket = m["arms"][arm]
                n = b[arm]
                y = pilot if n==0 else disturb(x,noise,n)
                pair = point(y)
                observed = score(pair,refs[i])
                status = lookup(row["cost"],n)
                need(status!="pass" or observed["state"]=="pass","Escaped certificate")
                info[arm] = dict(depth=n,robust=status,point=observed,
                                 readings=ticket["readings"],bits=ticket["extra"])
                if arm=="primary" and pattern=="random":
                    points.append(pair)
            row["pilots"][pattern] = info
    for i,r in enumerate(out):
        r["reverse"] = score(points[i][::-1],refs[i])
        r["shifted"] = score(points[(i+1)%76],refs[i])
    sums = summarize(out)
    signals = {name:response(37,w) for name,w in
               (("local",line(37)),("full",projection(37)))}
    need(all(z["zero_sum"]==0 for z in signals.values()),"Gain leak")
    print(signals)
    print(sums["clean"],sums["largest_clean"],sums["unresolved"],sums["minimum"],sums["sufficient"])
    for k,v in sums["trials"]["random"].items():
        if k!="pilot":
            print(k,v["actual"],v["robust"],v["exact"],v["under"])
    need(before=={k:digest(lock(k)) for k in SOURCE},"Frozen inputs")
    before["repair253.py"] = digest(Path(__file__).read_bytes())
    save("repair253.json",encoded(dict(inputs=before,signals=signals,rows=out,summary=sums,
        earlier=summarize(out[:43]),later=summarize(out[43:]))),write)


if __name__=="__main__":
    run(mode())
