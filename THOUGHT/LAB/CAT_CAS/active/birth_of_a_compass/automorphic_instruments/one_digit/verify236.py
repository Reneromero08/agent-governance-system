"""Verify compatibility, common witnesses and numerical inequalities via FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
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

JOBS = ("bound","panel","blind","grade","repeat","confirm","witness")
FILES = ("verify236.py","Association.lean","LINK_PLAN236.md","COMMON_PLAN236.md","read236.py",
         "common236.py","order212.py","cover210.py","prove210.py","theory194.py","verify188.py",
         "blind236.py","read235.py","peel227.py","height231.py","instrument233.py","bound235.py")
LAWS = tuple(["prune","contract","strict","survives","decision","commonReport","forecast","eliminate","band","conflict","symmetric","badSlope"])
REG = "8ee56bf5c13bb0b79b8a5114fb3788ce414b2bf5"
NEW = "77595b872b2844f79cc6fb770cc123d5517baa70"
T = 10**12


def verify(data,check):
    d,p,b,g,r,c,w = data
    require(p["seed"]==REG and r["seed"]==NEW and len(d["options"])==8,"Registration")
    for f in d["options"]:
        check(10**6*abs(f["q"]),99999*f["costs"][0],False)
        check(sum(f["costs"])+10**6,10**6*f["cap"],False)
    for tag in ("clean","pressure"):
        stats = g["results"][tag]["summary"]
        for name,n in (("replay",96),("balanced",96),("ordinary",48),("picard",220)):
            s = stats[name]
            require(s["n"]==n==len(b[tag][name]),"Count")
            check(s["adaptive"][3],s["adaptive"][0],False)
            check(max(x[0] for x in s["fixed"]),s["adaptive"][0],False)
            for peak,arm in zip(s["peaks"],d["options"],strict=True):
                check(peak,arm["cap"],False)
        require(stats["replay"]["trust"]==[0,0,89,7] and stats["balanced"]["unlinked"]==0,"Baseline")
        check(60,stats["replay"]["corrected"],False)
        check(stats["balanced"]["fixed"][1][0],stats["balanced"]["adaptive"][0])
        for name,tab in c["stats"].items():
            result = tab[tag]
            calls = r["forecasts"][name][tag]
            n = result["n"]
            require(len(calls)==n and result["counts"]==[sum(not neg[j] for _,(_,neg) in calls)
                    for j in range(5)],"Counts")
            initial,left,right,discrete,continuous = result["counts"]
            for (_, (pos,neg)) in calls:
                require(all(pos) and pos[4]|pos[3]==pos[3] and neg[4]|neg[3]==neg[3],"Contraction")
            check(initial,min(left,right),False)
            check(max(left,right),discrete,False)
            check(discrete,continuous,False)
            check(continuous,n,False)
            require(len(result["continuous_gain"])==continuous-discrete,"Gain")
            if name in ("normal","faint"):
                require(n==96 and continuous-discrete==int(tag=="clean"),"New trials")
                if tag=="clean":
                    check(discrete,continuous)
    require(c["stats"]["replay"]["clean"]["corrected"]==89,"Revisit")
    for k,examples in w["cases"].items():
        require(len(examples)==1 and examples[0]["chosen"]==[1,7],"Settings")
        record, = examples[0]["proof"]
        (l,h),(u,v) = [[Q(t) for t in r] for r in record["spans"]]
        delta = max(l,u)-min(h,v)
        require(delta==Q(record["gap"]),"Separation")
        check(Q(1,2000),delta)
    case = w["cases"]["replay"][0]
    point = case["proof"][0]
    require(case["index"]==38 and point["rect"][1][1]==-3115390037 and
            [(c,l) for c,l,h in point["bands"]]==[(-864501850484,268072105*T),
            (27463985491171,-95698046002*T)],"Premises for Association.conflict")


def run(args):
    name = "verify236.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    data = [json.loads((HERE/(k+"236.json")).read_bytes()) for k in JOBS]
    src = pins(*FILES,*(k+"236."+f for k in JOBS for f in ("json","py")),
               *sorted({k for obj in data for k in obj["inputs"]}))
    for obj in data:
        require(all(src[k]==v for k,v in obj["inputs"].items()),"Pin")
    clauses = []
    def check(x,y,strict=True):
        require(0<=x and (x<y if strict else x<=y),("Comparison",x,y))
        clauses.append(le(Q(x),Q(y),strict))
    verify(data,check)
    law = proof("Association",LAWS)
    audit = arithmetic({"bound"+str(i):clauses[i:i+18] for i in range(0,len(clauses),18)})
    require(sum(audit["counts"].values())==len(clauses) and start==engine(),"FormalGen change")
    print(law["status"],len(LAWS),"laws",len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           scope="Compatibility and projection logic, interval intersection under a given "
                 "relabeling, strip elimination, one numerical contradiction, inequalities. "
                 "Model assumptions, the filters, exhaustive search and grading are external.")


if __name__=="__main__":
    run(options(__doc__))
