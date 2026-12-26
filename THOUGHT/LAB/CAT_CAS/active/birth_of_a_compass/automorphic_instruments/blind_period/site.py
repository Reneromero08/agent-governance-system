"""Separate point check of every original site, including unresolved archive brackets.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from picard import *
from math import comb


def check(t,d):
    n=int(abs(t).floor().unique_fmpz())
    x=abs(t)-n
    row=d["rows"][n]
    def value(key):
        a=[interval(v,d["scale"]) for v in row[key]]
        e=R(0,R(d["value_error"])/d["scale"])
        return e+sum(comb(24,j)*x**j*(1-x)**(24-j)*v for j,v in enumerate(a))
    y,z=value("even"),value("odd")
    lower=min(abs(y+z).lower(),abs(y-z).lower())
    return dict(t=float(t),completed=float(lower))


if __name__=="__main__":
    events=load("../picard_pair/events")
    d=load("../picard_pair/pair")
    need(d["degree"]==24,"degree")
    out=[]
    for s in ("0",".375"):
        t,clearance=geometry(s,events)
        sites=[check(x,d) for x in t]
        m=min(r["completed"] for r in sites)
        print(s,clearance,m,[r for r in sites if r["completed"]<=0])
        out.append(dict(center=s,values=sites,nonzero=m>0))
    save("points",out)
