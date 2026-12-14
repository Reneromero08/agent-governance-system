"""Check the signed spatial laws, frozen scores and the stated decision inequalities.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""
from fractions import Fraction as Q
import subprocess

from bound235 import load
from cover210 import proof as arithmetic
from digitbase import options,finish,pins,require
from order212 import engine
from prove210 import le
from theory194 import proof
from verify188 import find_lean_binary

JOBS = ("levels","sample","forecast","gas","companion","screen","grade","modes","audit")
LAWS = tuple(["cut","projective","tree","triangle","mix","median","shape","sameDirection"])
SRC = ("verify242.py","SpatialSigns.lean","test_242.py","digitbase.py","order212.py",
       "prove210.py","verify188.py","theory194.py","cover210.py","read236.py",
       "panel235.py","instrument233.py","common236.py","panel233.py")


def compare(report,check):
    n = report["positives"]
    def costs(key,b):
        a,h,f,m = report["arms"][key]["prices"][str(b)]
        require((a,h)==(h+f,n-m) and min(a,h,f,m)>=0,"Confusion matrix")
        return a,h
    _,a = costs("unit1+",100)
    _,b = costs("unit1|",100)
    w,p = costs("amp14+",1000)
    v,q = costs("amp14|",1000)
    _,r = costs("unit14+",1000)
    verdict = None
    if n:
        shape = check(n,2*a,False)
        signed = check(b,a)
        amp = check(9*n,10*p,False)
        cost = check(w*q,v*p)
        verdict = dict(shape=shape and signed,amplitude=amp and cost,gain_loss=check(r,p))
    require(report["verdict"]==verdict,"Incorrect verdict")


def certify(d,check):
    old = d["sample"]["rows"]
    new = d["levels"]["test"]
    require(len(new)==33 and len(old)==76 and [k["seed"] for k in old[43:]]==
            [k["seed"] for k in new]==[k["seed"] for k in d["companion"]["rows"]],"Panel")
    require(len(d["gas"]["lifts"])==66 and all(len(v)==18 for v in d["gas"]["lifts"]),"Layout")
    require(check(max(Q(y) for row in new for y in row["errors"]),Q(1,10**8)),"Locator")
    require(check(max(Q(row["error"]) for row in old),Q(1,10**8)),"Packet")
    for tag,table in d["audit"]["profiles"].items():
        require(check(Q(table["median_share"]),1,False),"Modal share")
        require(check(0,Q(table["max_residual"]),False),"Modal error")
    for g,n in (("new",45760),("mixed",425700)):
        alarm = d["forecast"]["panels"][g]
        for k in (g,g+"_stress"):
            screen,report,audit = (d[j]["results"][k] for j in ("screen","grade","audit"))
            require(report["n"]==screen["n"]==n and
                    report["positives"]==len(screen["buys"])==len(set(screen["buys"])) and
                    set(screen["actual"])<=set(screen["buys"])<=set(screen["selected"]) and
                    len(report["arms"])==len(alarm)==audit["verified"]==31,"Panel accounting")
            for s in screen["slack"]:
                require(check(0,s,False),"Lost reference")
            for label,arm in report["arms"].items():
                require(set(map(int,arm["positive"]))==set(screen["buys"]),"Rank coverage")
                for b,budget in alarm[label]["budget"].items():
                    cost,hit,fp,fn = arm["prices"][b]
                    require(cost==budget["warn"] and cost==hit+fp and hit+fn==report["positives"] and
                            hit==sum(v[2]<=cost for v in arm["positive"].values()),"Ranks")
            compare(report,check)


def run(args):
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    data = {k:load(k+"242.json") for k in JOBS}
    src = pins(*SRC,*(k+"242.json" for k in JOBS),
               *sorted({k for d in data.values() for k in d["inputs"]}))
    for d in data.values():
        require(all(src[k]==v for k,v in d["inputs"].items()),"Digest mismatch")
    statements = []
    def check(a,b,strict=True):
        require(min(a,b)>=0,"Natural comparison")
        yes = a<b if strict else a<=b
        statements.append(le(Q(a),Q(b),strict) if yes else le(Q(b),Q(a),not strict))
        return yes
    certify(data,check)
    law = proof("SpatialSigns",LAWS)
    audit = arithmetic({"bound"+str(i):statements[i:i+15] for i in range(0,len(statements),15)})
    require(sum(audit["counts"].values())==len(statements) and start==engine(),"Compiler drift")
    print(len(LAWS),"laws",len(statements),"comparisons",len(src),"sources")
    finish("verify242.json",src,args.write,law=law,arithmetic=audit,engine=start,version=version,
           scope="Integer and Boolean spatial laws and arithmetic on supplied values. Numerical "
                 "solutions, modal decomposition and rankings are separately replayed evidence.")


if __name__=="__main__":
    run(options(__doc__))
