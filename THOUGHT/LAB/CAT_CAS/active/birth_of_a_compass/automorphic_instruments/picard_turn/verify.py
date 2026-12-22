"""Fail on result drift, including any change to failed controls.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise
"""
from shared import *
from hashlib import sha256
rows=load("grade")["rows"]
need(len(rows)==14 and all(x["angle_ok"] and x["kernel_ok"] and x["matched_possible"] for x in rows),"angle")
need(sum(x["no_zero"] for x in rows)==13 and sum(x["reversed_rejected"] for x in rows)==7,"controls")
for x in rows:
    if x["i"]==4:
        need(x["no_zero"] and x["zero_excluded"] and not x["within_two"],"central miss")
        need(all(abs(R(p)-45)<R(".004") for p in x["radial"]),"kernel turn")
old=load("first_winding")
new=load("winding")
s=Path("winding.py").read_text().replace('need(b1<omega*a,"derivative margin")\n        dev=b1/a',
                                         "dev=(b1-omega*b0)/(a-b0)")
need(sha256(s.encode()).hexdigest()==Path("first_analytic.pin").read_text().split()[0],"first script")
for doc in (old,new):
    for r in doc["orders"].values():
        for k in ("speed_error","speed_min","speed_max"):
            r.pop(k)
need(old==new,"speed correction")
cross=load("cross")["rows"]
need(len(cross)==8 and sum(r["separated"] for r in cross)==6 and
     sum(r["clockwise"] for r in cross)==4,"transfer")
for r in cross:
    if r["separated"]:
        need(2*abs(R(r["lead"]))<pi,"principal")
    if r["center"]==str("64.45547594040859"):
        key=str(r["h"])
        u=new["orders"][key]
        need(R(u["angle_degrees"])*pi/180<R(".23"),"cone")
        need(R(u["gap"]).overlaps(R(r["gap"])) and
             R(u["velocity_margin"]).overlaps(R(r["margin"])),"second sieve")
        a=load("read")["orders"]
        n=a[key]
        need(n==a["-"+key] and n["whole"]==[5] and not n["reverse"],"decode")
        need((len(n["low"]),len(n["high"]))=={4:(94,6),8:(109,7)}[r["h"]],"ablation")
print("14 checks, 2 unresolved precision targets, 6 separated, 4 clockwise, both norms unique")
