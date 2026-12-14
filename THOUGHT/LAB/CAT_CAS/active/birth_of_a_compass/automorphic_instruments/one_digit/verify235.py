"""Check the communication proof, conditional signs and extracted costs through FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

from fractions import Fraction as Q
import json
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE,options,finish,pins,require
from order212 import engine
from prove210 import le
from theory194 import proof
from verify188 import find_lean_binary

JOBS = ("bound","panel","blind","grade","edge","audit")
FILES = ("verify235.py","Conversation.lean","JOINT_PLAN235.md","read235.py","instrument233.py",
         "instrument233.json","bound234.json","blind234.py","grade233.py","panel233.py",
         "correlate233.json","blind233.py","peel227.py","height231.py","panel234.py",
         "panel234.json","grade234.py","grade234.json","panel231.py","angular229.py",
         "lattice229.py","budget229.py","picard230.py","produce230.py","bound232.py",
         "search232.py","grade230.py","order212.py","prove210.py","cover210.py",
         "theory194.py","verify188.py")
REG = "86ebbe662c138778538973330c52875bf43d69ec"
LAWS = tuple(["cross","separate","lower","evenPath","cycle","requested","loud","sameRank","faint","secondary","binStable","noPartner","interval"])
T,U = 10**12,10**18


def conversations(edge,study,check):
    c,s = edge["cycle"],edge["sparse"]
    require(c["size"]==1601 and c["unit"]==U and c["milli"]==1,"Conflict graph")
    r = Q(1,125)
    log = r*Q(c["milli"],1000)/(1-r)**2
    check(log*U,c["relative"]*(1-log),False)
    check(c["relative"],813*10**10)
    check(813,1000)
    require(s["unit"]==T and s["k"]==24 and s["h"]==8*T//100 and s["checks"]==48,
            "Sparse inputs")
    check(2*(s["ea"]+s["eb"])+s["eb"],s["h"])
    check(48*s["h"],4*T,False)
    check(16,25)
    check(25,32)
    for d,x,n in s["counts"]:
        check(24*x,d*n,False)
        check(d*n,24*x,False)
    require(study["code"]["sums"]==[118]*25,"Prefix")
    check(7*2+18,32,False)
    check(118,5*25)


def instruments(d,check):
    require(d["frequency"]==33 and d["unit"]==T and d["log"]==10**14,"Measurements")
    x,y = d["readers"]
    a,b = [r["x"]["high"]["ceiling"]*10**6 for r in (x,y)]
    require((a,b)==(15550*10**6,14150*10**6),"First band")
    check(2*(a+b)+2*b,877*10**8,False)
    for r in (x,y):
        for p in r["y"]:
            t = p["budget"]
            require(sum(t["costs"])==t["radius"] and min(t["costs"])>=0,"Costs")
            check(10**6*sum(map(abs,p["weights"])),t["norm"],False)
            check(t["norm"],t["costs"][0]*99999,False)
            check(t["radius"]+2*10**6,p["cap"]*10**6)
    for left,right,c in zip(x["y"],y["y"],(556,288,220),strict=True):
        check(left["cap"]+2*right["cap"],c*10**9,False)
    l = Q(949,10**8)+Q(3,10**7)
    check(l,Q(1,100000)*(1-l))
    check(Q(949,10**8),Q(95,10**7)*(1-Q(949,10**8)))


def scores(p,b,g,study,check):
    require(p["seed"]==REG and len(p["triple"])==len(g["references"])==96 and
            len(p["sample"])==24 and len(p["transfer"])==48 and
            b["inputs"]["panel235.json"]==pins("panel235.json")["panel235.json"],"Panel")
    for case,ok,weak,loud in (("clean",89,314,634),("pressure",88,334,654)):
        r = g["results"][case]
        for name in ("joint","weak","loud"):
            require(r["triple"]["counts"][name]==dict(both=ok,neither=96-ok) and
                    r["twins"]["counts"][name]==dict(neither=96) and
                    r["fault"]["counts"][name]==dict(wrong=89,neither=7),"Protocol")
        for name in ("x","y"):
            require(r["triple"]["counts"][name]==dict(neither=96),"Marginal")
        for tag,v in r["triple"]["forced"].items():
            calls = r["triple"]["counts"][tag]
            require(sum(calls.values())==96 and calls.get("wrong",0)==0,"Single bit")
            check(v,calls["both"],False)
        require(r["triple"]["extra"]==dict(weak=weak,loud=loud),"Cost")
        check(48,ok)
        check(weak,loud)
        t = study["cases"][case]
        check(t["optimum"],t["spent_on_success"],False)
        check(t["spent_on_success"],weak)
        require(r["retry"]["counts"]["joint"]==dict(both=1),"Revisit")
        wave = r["wave"]
        require(wave["counts"]==dict(closed=63,both=4032) and
                sorted(i for i,c in wave["bins"])==list(range(6)),"Masks")
        for j,c in wave["bins"]:
            check(1555*10**7,c)
        check(2**6-1,63,False)
        check(4032+63,2**12-1,False)
        q = r["public"]
        require(all(q["counts"][k]==24 for k in ("full","reply","total","promise")),
                "Regular cases")
        for key,v in q["rates"].items():
            check(int(key)*v["base"],24*v["worst"],False)
            check(v["total"],v["possible"],False)
        require(q["rates"]["7"]["perfect"]==24 and min(t["active"])==18,"Coverage")
        check(24-min(t["active"]),7)
    for name,count,label in (("clean",88,"correct"),("robust",81,"correct"),("stale",88,"wrong")):
        c = [x[name] for x in g["transfer"]["counts"]]
        require(sum(x[label] for x in c)==count and sum(x["silent"] for x in c)==96-count and
                sum(sum(x.values()) for x in c)==96,"Transfer")


def run(args):
    name = "verify235.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    src = pins(*FILES,*(k+"235."+f for k in JOBS for f in ("json","py")))
    data = [json.loads((HERE/(k+"235.json")).read_bytes()) for k in JOBS]
    for obj in data:
        require(all(src[k]==v for k,v in obj["inputs"].items()),"Pin")
    d,p,b,g,e,study = data
    clauses = []
    def check(x,y,strict=True):
        require(0<=x and (x<y if strict else x<=y),("Comparison",x,y))
        clauses.append(le(Q(x),Q(y),strict))
    conversations(e,study,check)
    instruments(d,check)
    scores(p,b,g,study,check)
    law = proof("Conversation",LAWS)
    audit = arithmetic({"bound"+str(i):clauses[i:i+18] for i in range(0,len(clauses),18)})
    require(sum(audit["counts"].values())==len(clauses) and start==engine(),"FormalGen change")
    print(law["status"],len(LAWS),"laws",len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           scope="Crossing equal interactive conversations, conditional message lower bound, "
                 "rank and bin inequalities, explicit Boolean obstruction and arithmetic. "
                 "Topology, analytic response, character generation, matching, interval "
                 "extraction and spectral assumptions remain outside Lean.")


if __name__=="__main__":
    run(options(__doc__))
