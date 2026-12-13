"""Check ordered messages, disjoint failures and the exact finite comparison premises in Lean via FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh order212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import subprocess

from band212 import check, finish, options, pins, require
from cover210 import proof as arithmetic
from lengths212 import LEVELS, analysis
from menu210 import SITES
from prove210 import le
from span212 import MODES,restore,tables
from theory194 import proof
from verify188 import find_lean_binary

LAWS = ("bounds","coverage","packing_bound","construct","minimum","singleton")
SRC = ("order212.py","PrimeCuts.lean","theory194.py","verify188.py","prove210.py","cover210.py","lengths212.py",
       "span212.py","span.json","lengths.json","enclosures.json","decisions.json","menu210.py")


def engine():
    root = Path(__file__).resolve().parents[5]/"FORMALGEN"
    files = [root/"cli.py",*sorted((root/"formalgen").glob("*.py"))]
    require(len(files)>2,"Missing engine")
    return {str(f.relative_to(root)):sha256(f.read_bytes()).hexdigest() for f in files}


def witnesses(matrix,report):
    full = report["full"]
    if full["singletons"]:
        a,b,i = full["singletons"][0]
        require(a==b and all(x[LEVELS.index(a)]<1 for x in matrix[i]),"Spurious singleton")
        return dict(impossible=[a,i])
    cover,pack = full["cuts"],full["packing"]
    require(len(cover)==len(pack) and all(x[1]<=y[0] for x,y in zip(pack,pack[1:])), "Bad packing")
    evidence = []
    for a,b,i in pack:
        group = [k for k,n in enumerate(LEVELS) if a<=n<=b]
        select = [min(group,key=row.__getitem__) for row in matrix[i]]
        require(a<b and all(row[h]<1 for row,h in zip(matrix[i],select,strict=True)), "Missing failure")
        evidence.append(dict(packet=i,interval=[a,b],length_per_site=[LEVELS[k] for k in select]))
    # Independently enumerate every ordered protocol up to the claimed cost.
    rankings = []
    for size in range(len(cover)+1):
        for cuts in combinations(LEVELS[:-1],size):
            lo = LEVELS[0]
            works = True
            for hi in (*cuts,LEVELS[-1]):
                for d in matrix:
                    if not any(min(r[lo-LEVELS[0]:hi-LEVELS[0]+1])>=1 for r in d):
                        works = False
                        break
                if not works:
                    break
                lo = hi+1
            if works:
                rankings.append(list(cuts))
    require(cover in rankings and all(len(c)==len(cover) for c in rankings),"Cheaper ordered code")
    return dict(cuts=cover,packing=evidence,shortest=rankings)


def audit(data,mode):
    rows = data["rows"]
    lo,hi = (tables(rows,mode,key) for key in ("lower","upper"))
    r = data["reports"][mode]
    require(not r["excluded"],"Reference quarantine requires a separate arithmetic report")
    lower,upper = (analysis(x,LEVELS) for x in (lo,hi))
    require(r["lower"]==lower and r["upper"]==upper,"Different cut tables")
    cert = {tag:witnesses(m,v) for tag,m,v in (("sufficient",lo,lower),("necessary",hi,upper))}
    groups = {}
    for i,(x,y) in enumerate(zip(lo,hi,strict=True)):
        clauses = []
        for a,b in zip(x,y,strict=True):
            for v,w in zip(a,b,strict=True):
                require(0<=v<=w,"Invalid bound")
                if v>=1:
                    clauses.append(le(Q(1),v))
                elif w<1:
                    clauses.append(le(w,Q(1),True))
                else:
                    # A gap in the certificate does not imply a fitting weight.
                    clauses.extend((le(v,Q(1),True),le(Q(1),w)))
        for start in range(0,len(clauses),126):
            groups[mode+"_"+str(i)+"_"+str(start)] = clauses[start:start+126]
    n = sum(map(len,groups.values()))
    require(n==len(rows)*len(SITES)*len(LEVELS)+len(r["open"]),"Wrong coverage")
    if not r["open"]:
        require(cert["sufficient"]["shortest"]==cert["necessary"]["shortest"] if
                "shortest" in cert["sufficient"] else cert["sufficient"]==cert["necessary"],"Unmatched counts")
    print(mode,n,"comparisons",cert,flush=True)
    return dict(**cert,comparisons=n,arithmetic=arithmetic(groups))


def run(write):
    src = pins(*SRC)
    before = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Check Lean pin")
    laws = proof("PrimeCuts",LAWS)
    data = restore()
    reports = {mode:audit(data,mode) for mode in MODES}
    require(before==engine(),"Engine changed during verification")
    finish("order.json",src,write,version=version,engine=before,laws=laws,reports=reports,
           scope="The kernel proves the general law and comparisons on supplied rational numbers. "
           "Python links measurements to the incidence tables and checks every protocol up to the minimum. "
           "All bounds on the inverse problem are conditional on the admitted boxes and references.")


if __name__ == "__main__":
    run(options(__doc__).write)
