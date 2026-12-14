"""Run the conditional and arithmetic Lean checks and bind them to the receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
from math import prod
import re
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE,options,finish,pins,require
from order212 import engine
from prove210 import le
from theory194 import proof
from verify188 import find_lean_binary
from bound235 import load

JOBS = ("repair","pilot","bank","grade","replay","review","capacity","audit","parity","colour")
SRC = ("verify238.py","ThirdProbe.lean","test_238.py","verify188.py","order212.py","cover210.py",
       "theory194.py","prove210.py","digitbase.py","register238.json")
LAWS = ("useless","decideSign","shared","clash","margin","touching","falsePrune",
        "rankWindow","distinguish","cellSpacing","projection","corners","bitBounds",
        "bitFails","threeLetters")


def verify(a,check):
    g = a["grade"]
    v = g["primary"]
    left,right = (g["totals"][k]["nominal"] for k in ("balanced","faint"))
    require(v["fixed"]==[x+y for x,y in zip(left["by_slot"],right["by_slot"],strict=True)]
            and v["chosen"]==left["policy"]["chosen"]+right["policy"]["chosen"] and
            v["ask"]==left["ask"]+right["ask"] and v["available"]==left["any"]+right["any"]
            and v["guaranteed"]==left["guaranteed"]+right["guaranteed"]
            and Q(v["uniform"])==Q(sum(v["fixed"]),6),"Primary counts")
    for n in v["fixed"]:
        check(n,v["chosen"])
    check(3*v["available"],4*v["chosen"],False)
    check(0,v["guaranteed"])
    check(v["guaranteed"],v["chosen"])
    check(v["chosen"],v["available"],False)
    check(v["available"],v["ask"])
    review = a["review"]
    require(review["totals"]["options"]==6*review["totals"]["addressed"]
            and review["totals"]["prefixes"]==796 and all(row[-1] for row in review["real"]),
            "Geometry audit")
    require(sorted((k,i,j) for k,i,j,v in review["real"])==
            sorted((k,i,j) for k in ("balanced","faint")
                   for i,j in g["totals"][k]["nominal"]["zero_hits"]),"Clean counterexamples")
    check(0,len(review["real"]))
    for k,tab in g["totals"].items():
        for t,v in tab.items():
            check(v["guaranteed"],v["policy"]["chosen"],False)
            check(v["policy"]["chosen"],v["any"],False)
            check(v["any"],v["ask"],False)
            check(v["address_guaranteed"],v["address"],False)
            check(v["shared"]+v["guaranteed"],v["ask"],False)
    f = a["replay"]["fresh12"]
    require(f["chosen"]==7 and 6 in f["wins"] and 7 in f["wins"] and
            max(map(Q,f["scores"][:-1]))<0,"History 12")
    check(0,Q(f["scores"][-1]))
    # These concrete graph labels are the input to bitFails and threeLetters.
    source = (HERE/"ThirdProbe.lean").read_text()
    graph = source.split("def graph :")[1].split("def valid")[0]
    edges = [list(map(int,row)) for row in re.findall(r"\(\((\d),(\d)\),\((\d),(\d)\)\)",graph)]
    require(len(edges)==14 and a["colour"]["code"]==[0,1,2,1,2,0],"Graph")
    for d in a["colour"]["stats"].values():
        require([x+y for x,y,index in d["edges"]]==edges and
                len(d["repaired"])==20 and not d["unresolved"],"Edges")
    p = g["totals"]["picard"]["nominal"]
    require(p["shared"]==p["ask"]==p["address_guaranteed"]==p["address"]==
            len(a["parity"]["signs"])==20 and p["any"]==0,"Picard")
    d = a["capacity"]
    require(d["n"]==256 and d["cells"]==[1981941195566,3058972222842]
            and d["widths"]==[59174400098,891120851746]
            and [2*e+1 for e in d["errors"]]==[232631621029,415054117465],"Capacity")
    block = (prod(d["widths"])*prod(2*e+1 for e in d["errors"]))**3
    require(d["cells"]==a["audit"]["cells"] and d["block"]==block
            and sum(a["audit"]["visits"].values())==13184,"Count replay")
    for w,m,e,r in zip(d["widths"],d["limits"],d["errors"],d["steps"],strict=True):
        check((w-1)*d["n"],2*m+1)
        check(2*m+1,w*d["n"],False)
        check(2*e,(r-1)*w+1,False)
    check(2**496,d["cells"][0]*block)
    check(d["cells"][1]*block+1,2**497,False)


def run(args):
    name = "verify238.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    a = {k:load(k+"238.json") for k in JOBS}
    src = pins(*SRC,*(k+"238.json" for k in JOBS),
               *sorted({k for ob in a.values() for k in ob["inputs"]}))
    for ob in a.values():
        require(all(src[k]==v for k,v in ob["inputs"].items()),"Digest mismatch")
    clauses = []
    def check(x,y,strict=True):
        require(0<=x and (x<y if strict else x<=y),("Comparison",x,y))
        clauses.append(le(Q(x),Q(y),strict))
    verify(a,check)
    law = proof("ThirdProbe",LAWS)
    audit = arithmetic({"bound"+str(i):clauses[i:i+18] for i in range(0,len(clauses),18)})
    require(sum(audit["counts"].values())==len(clauses) and start==engine(),"Compiler drift")
    print(law["status"],len(LAWS),"laws",len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           scope="Conditional reply and interval laws, pruning counterexample, projection "
                 "identities, graph at the supplied edges and arithmetic at supplied counts. "
                 "Extraction, geometry enumeration, combinatorics and encoder are separate.")


if __name__=="__main__":
    run(options(__doc__))
