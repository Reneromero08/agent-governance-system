"""Kernel-check the conditions for window eviction and the recorded screening counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_window.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 safe acquisition and collision detection for a limited observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration of the Compass on measured Picard data
OFF-FRAME: screen possible parity conflicts on probe 7 under declared scalar bounds
"""
from fractions import Fraction as Q
from math import comb
import subprocess

from bound235 import load
from cover210 import proof as arithmetic
from digitbase import finish,options,pins,require
from forecast241 import T,C,B,Y,E,H
from order212 import engine
from prove210 import le
from theory194 import proof
from verify188 import find_lean_binary

LAWS = tuple(["degree","common","width","touch","last","expire","cutoff"])
SRC = ("verify_window.py","test_window.py","window242.json","CompassWindow.lean",
       "order212.py","cover210.py","theory194.py","verify188.py","prove210.py","digitbase.py",
       "forecast241.py","forecast240.py","screen242.py","sample242.py","panel234.py")


def run(args):
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    w = load("window242.json")
    src = pins(*SRC,*w["inputs"])
    require(all(src[k]==v for k,v in w["inputs"].items()),"Digest drift")
    checks = []
    def check(a,b,strict=False):
        require(0<=a and (a<b if strict else a<=b),"Invalid comparison")
        checks.append(le(Q(a),Q(b),strict))
    def equal(a,b):
        check(a,b)
        check(b,a)
    require(C>0 and T==10**12 and B==T*(E+Y),"Instrument units")
    span = 2*(Q(H,T)+Q(Y+E,C))
    check(Q("0.048000495313"),span,True)
    check(span,Q("0.048000495314"),True)
    for key,r in w["panels"].items():
        n,split = {"240":(64,32),"241":(86,64),"242":(152,86)}[key[:3]]
        if "new" in key:
            n,split = n-split,0
        total = comb(n,3)
        if split:
            total -= comb(split,3)+comb(n-split,3)
        equal(r["triples"],total)
        steps = r["steps"]
        require(set(map(int,r["actions"]))<=set(steps["full"])<=set(steps["window"]),"Lost case")
        a,b,c = (r["read_rows"][p] for p in ("x","packet","paired"))
        require(c<=b<=a==n,"Unaccounted calls")
        equal(r["scalars"],2*a+8*b+8*c)
        equal(r["available"],18*n)
        check(r["alarms"],r["full"])
        check(r["full"],r["window"])
        check(r["window"],r["triples"])
        check(r["scalars"],r["available"])
    for use in w["usage"].values():
        a,b,c = (set(use["accessed"][k]) for k in ("x","packet","paired"))
        require(c<=b<=a==set(range(152)),"Cache accounting")
        equal(use["scalars"],2*len(a)+8*len(b)+8*len(c))
        equal(use["available"],18*len(a))
        check(use["scalars"],use["available"],True)
    for k in ("new","mixed"):
        a,b = [w["panels"]["242_"+k+tag] for tag in ("","_stress")]
        require(a["actions"]==b["actions"] and a["steps"]==b["steps"],"Stress result")
    law = proof("CompassWindow",LAWS)
    audit = arithmetic({"bound"+str(i):checks[i:i+15] for i in range(0,len(checks),15)})
    require(sum(audit["counts"].values())==len(checks) and start==engine(),"Kernel drift")
    print(len(LAWS),"laws",len(checks),"comparisons",len(src),"sources",span)
    finish("verify_window.json",src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           cutoff=str(span),scope="Degree and overlap criteria, sweep and threshold inequalities, "
           "arithmetic on supplied records. Implementation and reader equivalence tested separately.")


if __name__=="__main__":
    run(options(__doc__))
