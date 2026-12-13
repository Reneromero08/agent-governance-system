"""Use FormalGen to check the general inequalities and finite rational witnesses in Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import defaultdict
from fractions import Fraction as Q
import subprocess

from band214 import check, committed, finish, options, pins, require
from budget214 import LIMIT, RHO
from cover210 import proof as arithmetic
from diagnose214 import errors
from disc214 import geometry
from order212 import engine
from prove210 import le
from shift212 import PROBES, P
from theory194 import proof
from verify188 import find_lean_binary
from verify_shift212 import T, relative

LAWS = ("fold","budget","precise","square","disc","minimax","obstruction")
DATA = ("results","diagnostic","disc","fold","budget","sparse","queue","weights","direct","extra_fourths")
SRC = ("verify214.py","FoldBudget.lean","verify_shift212.py","order212.py","cover210.py","prove210.py",
       "theory194.py","verify188.py","disc214.py","diagnose214.py","budget214.py","shift212.py",
       *(k+".json" for k in DATA))


def threshold(x,y,strict=False):
    require(min(x,y)>=0,"Natural cross multiplication requires nonnegative arguments")
    ok = x<y if strict else x<=y
    return (le(x,y,strict) if ok else le(y,x,not strict)),ok


def disk_claims(f,d):
    w = f["forecasts"]["primary"]
    radii = list(map(Q,d["radii"]))
    bank = f["products"]
    choice = d["choice"]
    site = d["site"]
    require(site["menu"]==site["chosen"]!="open","Need decisive certificates on this panel")
    accepted = site["menu"]=="pass"
    for p in ([choice] if accepted else PROBES):
        cells = site["cells"][str(p)]
        indices = range(7) if accepted else [cells.index("outside")]
        for j in indices:
            d2,r2,u2 = geometry(bank[str(p)][j],w[j],radii[j],False)
            lhs,rhs = (d2,r2) if accepted else (r2,d2)
            for x,y in ((lhs+u2,rhs),(4*lhs*u2,(rhs-lhs-u2)**2)):
                c,ok = threshold(x,y,accepted)
                require(ok,"Disk verdict reversed")
                yield c


def witness_claims(f,test):
    w = f["forecasts"]["primary"]
    require(test["opposite"],"Missing opposite answer")
    for k in ("toward","away"):
        target = test[k]["target"]
        for x,y in zip(w,target,strict=True):
            c,ok = threshold(relative(x,y),LIMIT**2)
            require(ok,"Target outside uniform allowance")
            yield c
        for p in PROBES:
            worst = max(relative(x,y) for x,y in zip(f["products"][str(p)],target,strict=True))
            c,ok = threshold(worst,T*T,True)
            require(ok==(p in test[k]["passed"]),"Witness status")
            yield c


def audit(data):
    diag = data["diagnostic"]["report"]["supplemented"]["rows"]
    grade = data["results"]["report"]["supplemented"]["rows"]
    direct = {r["index"]:r for r in data["direct"]["forms"]}
    folded = {v["packet"]:v["fold"] for v in data["fold"]["rows"]}
    q = data["queue"]
    clauses = defaultdict(list)
    exceptions = []
    for i,(r,g,h,z) in enumerate(zip(diag,grade,data["weights"]["rows"],
                                        data["extra_fourths"]["rows"]["fixed"],strict=True)):
        add = i==q["packet"]
        f = q["addition"]["sparse"] if add else data["sparse"]["rows"][i]
        d,b = [data[k]["supplement"] if add else data[k]["rows"][i] for k in ("disc","budget")]
        require(i==r["packet"]==g["packet"]==f["packet"]==d["packet"]==b["packet"] and
                r["index"]==g["index"]==h["index"],"Identity")
        record = direct[r["index"]]
        targets = record["ratios"]
        def compare(name,x,y,strict=False):
            item,ok = threshold(x,y,strict)
            clauses[name].append(item)
            if not ok:
                exceptions.append([i,name])
            return ok
        for m in record["searches"]:
            compare("fourth",abs(Q(str(z["roots"][3]))-Q(m["zeros"][3])),Q(1,1000))
        for p,values in h["values"].items():
            a = Q(f["fit"]["weights"][P.index(int(p))])
            worse = max(abs(a-Q(y)) for y in values)
            tag = "weight" if int(p)<=157 else "boundary"
            require(compare(tag,worse,Q(3,100))==(int(p) not in g["missed"]),"Coefficient discrepancy")
        w = f["forecasts"]["primary"]
        for mesh in targets:
            for x,y,radius in zip(w,mesh,d["radii"],strict=True):
                compare("guide",relative(x,y),LIMIT**2)
                compare("radii",relative(y,x),Q(radius)**2)
        for p in PROBES:
            err = max(relative(x,y) for mesh in targets for x,y in zip(f["products"][str(p)],mesh,strict=True))
            item,ok = threshold(err,T*T,True)
            require(ok==(p in g["passed"]),"Product comparison")
            clauses["products"].append(item)
        for p in (str(b["chosen"]),"157"):
            c = b["candidates"][p]
            term,rest,actual = errors(c,folded[i],targets)
            compare("charge",Q(c["relative"]),LIMIT,True)
            compare("alias",term,Q(data["budget"]["charges"][p]["D"])**2)
            compare("rest",rest,RHO**2)
            compare("corrected",actual,LIMIT**2,True)
        clauses["disk"].extend(disk_claims(f,d))
        if d["witness"]:
            clauses["witness"].extend(witness_claims(f,d["witness"]))
    # Two registered open cases plus one on the separate continuation of packet 24.
    witnesses = [v["packet"] for v in diag if v["witness"]]
    require(len(grade)==len(direct)==len(folded)==34 and witnesses==[8,24,33] and
            len(clauses["witness"])==34*len(witnesses),"Incomplete panel")
    counts = {k:len(v) for k,v in clauses.items()}
    print("Comparisons",counts,sum(counts.values()),"including the supplement",flush=True)
    groups = {k+str(i):a[i:i+100] for k,a in clauses.items() for i in range(0,len(a),100)}
    return dict(counts=counts,exceptions=exceptions,proof=arithmetic(groups))


def run(write):
    committed("results","diagnostic","disc","budget","fold")
    src = pins(*SRC)
    before = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean version changed")
    laws = proof("FoldBudget",LAWS)
    finite = audit({k:check(k+".json") for k in DATA})
    require(before==engine(),"FormalGen changed")
    finish("proofs.json",src,write,engine=before,version=version,laws=laws,finite=finite,
           scope="General rational lemmas and explicit integer cross products including counterexamples. "
                 "Python constructs the operands and selects extrema. Lean does not verify the model or quadrature.")


if __name__=="__main__":
    run(options(__doc__).write)
