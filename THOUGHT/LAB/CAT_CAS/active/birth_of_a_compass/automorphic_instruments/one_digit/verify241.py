"""Bind the frozen lists, Oracle test and secondary adversaries to checked inequalities.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

from fractions import Fraction as Q
import subprocess

from bound235 import load
from cover210 import proof as arithmetic
from digitbase import HERE,options,finish,pins,require
from forecast241 import A,B,L,C,T,pool
from order212 import engine
from prove210 import le
from theory194 import proof
from verify188 import find_lean_binary

JOBS = ("levels","companion","forecast","first","screen","second","repair","adversary",
        "oracle","feedback")
SRC = ("verify241.py","test_241.py","ParityWindow.lean","order212.py","prove210.py",
       "digitbase.py","verify188.py","cover210.py","theory194.py","TRIGGERS241.md",
       "common236.py","panel233.py","instrument233.py","panel235.py","read236.py")
LAWS = ("cycle","common","span","peak","select","overlap","allSix","third","noBit",
        "ideal","shared","twoSides","sharp")
FIRE = [4000,5574,24269,25533]
SIX = [4000,5574]


def geometry(data,check):
    require([r["seed"] for r in data["levels"]["test"]]==
            [r["seed"] for r in data["companion"]["rows"]] and
            len(data["companion"]["rows"])==11,"Wave alignment")
    check(max(Q(v) for r in data["levels"]["test"] for v in r["errors"]),Q(2,10**12))
    for k,m,n in (("first",7,18),("second",6,2)):
        d = data[k]
        require(d["menu"]==[m] and len(d["lifts"])==22 and
                all(len(r)==n for r in d["lifts"]),"Acquisition")
    f = data["forecast"]
    require(f["limits"]==[A,B,L] and L==A+B,"Instrument")
    check(B,A)
    for g,n,count in (("new",1540,0),("mixed",59136,32)):
        a = f["groups"][g]
        d = data["adversary"]["results"][g]
        alarms = a["alarms"]
        certs = set(map(int,d["witnesses"]))
        off = set(map(int,d["excluded"]))
        require(a["n"]==n and len(alarms["diameter"])==count and not d["open"] and
                not certs&off and certs|off==set(alarms["cycles"]) and
                certs==set(alarms["truth"]) and
                off==({24182,25448} if count else set()) and
                len(certs)==(18 if count else 0),"Potential")
        check(100*count,n)
        rows = pool(g)
        for i,z in a["details"].items():
            x,y,w = sorted(rows[j][0] for j in z["triple"])
            check(x[1]+4*T,y[0]+4*T)
            check(y[1]+4*T,w[0]+4*T)
            lo = max(y[0]-x[1],w[0]-y[1])*C
            hi = max(y[1]-x[0],w[1]-y[0])*C
            if int(i) in alarms["ideal"]:
                check(hi,L)
            else:
                check(L,lo)
            if i in d["witnesses"]:
                check(hi,2*L)
                check((w[1]-x[0])*C,2*(L+B))
                check(0,d["witnesses"][i]["min_scaled_slack"])
            elif lo>2*L:
                check(2*L,lo)
            else:
                check(2*(L+B),(w[0]-x[1])*C)
        for x in d["excluded"].values():
            for bad in x.values():
                for excess in bad["excess"]:
                    check(0,excess)


def grading(data,check):
    for g in ("new","mixed","new_stress","mixed_stress"):
        a = data["forecast"]["groups"][g.removesuffix("_stress")]
        b,r,o,f = (data[k]["results"][g] for k in ("screen","repair","oracle","feedback"))
        fire = FIRE if g.startswith("mixed") else []
        actual = SIX if fire else []
        require(a["n"]==b["n"]==r["n"]==f["n"] and
                fire==a["alarms"]["ideal"]==a["alarms"]["neighbors"]==
                b["buys"]==r["unresolved"] and
                b["actual"]==r["actual"]==sorted(f["asked"])==actual and
                r["probes"]==a["n"]+len(fire) and not b["sign"] and not r["open_sign"],
                "Holdout results")
        check(len(fire)*100,a["n"])
        for t in b["slack"]+r["slack"]:
            check(0,t)
        require(not any(v["missed"] for v in b["errors"].values()),"Missed purchase")
        for i in map(str,fire):
            v = r["details"][i]
            n = 3 if int(i) in SIX else 2
            require(v["largest"]=={"split":n,"plus":1,"full":1} and
                    o[i]["sizes"]==list(range(1,n+1)) and f["details"][i]["worst"]==n,
                    "Reply cost")
            q = v["oracle"]
            require(q["guaranteed"]==q["possible"] and
                    len(q["guaranteed"])==(6 if n==3 else 2),"Physical oracle")
            if n==3:
                for row in q["margins"]:
                    for t in row:
                        check(0,t)
            else:
                check(0,-min(map(min,q["margins"])))
            for p in f["details"][i]["replies"]:
                require(p["size"]==p["lower"]==len(p["targets"]),"Prices")
                check(p["size"],n,False)


def run(args):
    name = "verify241.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    data = {k:load(k+"241.json") for k in JOBS}
    src = pins(*SRC,*(k+"241.json" for k in JOBS),
               *sorted({k for d in data.values() for k in d["inputs"]}))
    for d in data.values():
        require(all(src[k]==v for k,v in d["inputs"].items()),"Digest mismatch")
    clauses = []
    def check(x,y,strict=True):
        require(0<=x and (x<y if strict else x<=y),("Comparison",x,y))
        clauses.append(le(Q(x),Q(y),strict))
    geometry(data,check)
    grading(data,check)
    law = proof("ParityWindow",LAWS)
    audit = arithmetic({"bound"+str(i):clauses[i:i+15] for i in range(0,len(clauses),15)})
    require(sum(audit["counts"].values())==len(clauses) and start==engine(),"Compiler drift")
    print(version,len(LAWS),"laws",len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           scope="Permutation and interval lemmas on integer scales, condition for truthful "
                 "binding in a relaxed scalar model, diameter, common state, and comparisons "
                 "on supplied records. Numerical generation, exhaustive support search and "
                 "the projection to these records are separate computational checks.")


if __name__=="__main__":
    run(options(__doc__))
