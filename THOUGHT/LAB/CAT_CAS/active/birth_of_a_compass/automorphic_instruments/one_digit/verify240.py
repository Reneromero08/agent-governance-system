"""Tie the scalar bounds, interval proofs and six forced histories to the replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
import subprocess

from bound235 import load
from cover210 import proof as arithmetic
from digitbase import HERE,options,finish,pins,require
from forecast240 import T,H,AX,AY,slopes
from order212 import engine
from prove210 import le
from theory194 import proof
from verify188 import find_lean_binary
from witness240 import definitions

JOBS = ("levels","companion","forecast","gas","match","inspect","extend","cost","witness")
SRC = ("verify240.py","test_240.py","LinkWindow.lean","BothSides.lean","order212.py","prove210.py",
       "digitbase.py","verify188.py","cover210.py","theory194.py","ANCHOR_PLAN240.md")
LAWS = {
    "BothSides":("permutations","coordinates","xPairs","yPairs","both"),
    "LinkWindow":("pick","crossing","pair","hexagon","labeled","swap12","otherSwaps","pureWindow",
                  "gap","scale","signedScale","witness","convex")
}


def verify(data,check):
    cases = data["witness"]["cases"]
    source = (HERE/"BothSides.lean").read_text()
    require(len(cases)==6 and sum(len(v["rows"]) for v in cases)==24 and
            definitions(cases) in source and f"let T : Int := {T}" in source,"Integer witness")
    levels = data["levels"]["test"]
    require([r["seed"] for r in levels]==[r["seed"] for r in data["companion"]["rows"]]
            and len(levels)==16 and len(data["gas"]["lifts"])==32,"Population")
    check(max(Q(x) for r in levels for x in r["errors"]),Q(2,10**12))
    for row in data["inspect"]["slack"]+[data["extend"]["slack"]]:
        for v in row:
            check(0,v)
    fore = data["forecast"]
    order = fore["ranking"]
    require(len(order)==28 and order[0][1]==[6,7],"Slope selection")
    for r,p in order[1:]:
        check(Q(order[0][0]),Q(r))
    for k,a in fore["arms"].items():
        r,s = Q(a["radius"]),Q(a["shift"])
        require(not a["border"] and Q(a["diameter"])==2*(H+r),"Radius")
        for c,e in slopes(a["menu"]):
            check(abs(s+Q(c,T))*r,e,False)
        if k!="original":
            check(r,AX,False)
            check(abs(s)*r,AY,False)
            check(4*4960,5*a["safe"])
            require(a["safe"]==4720 and a["exposed"]==240 and a["open"]==0 and
                    len(a["pairs"])==len(a["witnesses"])==8,"Sharp exposure")
    records = dict(data["match"]["records"])
    info = dict(data["inspect"]["info"])
    for kind,d in (("records",records),("info",info)):
        d.update({"mix_"+k:v for k,v in data["extend"][kind].items()})
    expected = {"original":(4,240,2,0),"single":(2,120,0,0),"wide":(2,120,0,0),
                "mix":(6,1126,16,10),"mix_single":(3,686,2,0),"mix_wide":(2,564,0,0)}
    require(set(records)==set(info)==set(data["cost"]["bounds"])==
            set(expected)|{s+"_stress" for s in fore["arms"]},"Design coverage")
    for k,r in records.items():
        a,n = r["scores"],r["n"]
        d = info[k]
        b = data["cost"]["bounds"][k]
        u,y,split,four = expected[k.removesuffix("_stress")]
        require(n==(31744 if k.startswith("mix") else 4960) and r["open_sign"]==0 and
                b["lower"]==b["upper"]==[u,6] and not d["misses"] and
                d["actual_loss"]==d["pair_loss"]==n-a["y"][1]==y and
                a["split"][0]==n-split and a["four"]==[n-four,n] and
                a["joint"]==[n,n],"Panel "+k)
        for side in ("x","y"):
            v = b[side]
            require(len(set(v["clique"]))==v["size"] and
                    2*len(v["witnesses"])==v["size"]*(v["size"]-1),"Lower certificate")
        check(y,d["bob_loss"],False)
        check(u*6,36,False)
        for w,z in a.values():
            check(w,z,False)
            check(z,n,False)
    require(data["cost"]["bounds"]["mix_single"]["relocated"] and
            len(data["cost"]["hexagon"])==501,"Controls")
    check(info["wide"]["actual_loss"],info["original"]["actual_loss"])
    check(info["mix_wide"]["actual_loss"],info["mix_single"]["actual_loss"])
    check(info["mix_single"]["actual_loss"],info["mix"]["actual_loss"])
    for k in ("mix","mix_single"):
        t = records[k]["scores"]
        check(t["split"][0],t["split"][1])
    check(records["mix"]["scores"]["four"][0],records["mix"]["scores"]["four"][1])


def run(args):
    name = "verify240.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    data = {k:load(k+"240.json") for k in JOBS}
    src = pins(*SRC,*(k+"240.json" for k in JOBS),
               *sorted({k for d in data.values() for k in d["inputs"]}))
    for d in data.values():
        require(all(src[k]==v for k,v in d["inputs"].items()),"Digest mismatch")
    clauses = []
    def check(x,y,strict=True):
        require(0<=x and (x<y if strict else x<=y),("Comparison",x,y))
        clauses.append(le(Q(x),Q(y),strict))
    verify(data,check)
    law = {k:proof(k,v) for k,v in LAWS.items()}
    audit = arithmetic({"bound"+str(i):clauses[i:i+15] for i in range(0,len(clauses),15)})
    require(sum(audit["counts"].values())==len(clauses) and start==engine(),"Compiler drift")
    print(version,sum(map(len,LAWS.values())),"laws",len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           scope="Interval matching, rational hexagon, necessary gap and conditional witness, "
                 "six supplied histories forcing both recorders and arithmetic comparisons. "
                 "Numerical spectra, reduction to scalar boxes, exhaustive searches and "
                 "the remaining finite code costs are computational evidence.")


if __name__=="__main__":
    run(options(__doc__))
