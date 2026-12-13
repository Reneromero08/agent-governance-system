"""Replay the conditional laws and all selected exact comparisons through FormalGen and Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import defaultdict
from fractions import Fraction as Q
import subprocess

from band216 import check, committed, finish, options, pins, require
from budget214 import LIMIT, RHO
from cover210 import proof as arithmetic
from diagnose214 import errors
from disc214 import geometry
import grade216
from order212 import engine
from policy216 import ARMS
from shift212 import P, PROBES
from theory194 import proof
from verify188 import find_lean_binary
from verify214 import LAWS as BUDGET, threshold
from verify_shift212 import T, relative

LAWS = {"SafePrefix":("shrink","preserve","earliest"),"FoldBudget":BUDGET,
        "EdgeWindow":("differences","samples","necessary","sufficient","interval","oneWindow","crossing")}
DATA = (*grade216.DATA,"results","judgment","curve","center")
SRC = ("verify216.py","verify214.py","judge216.py","curve216.py","grade216.py","verify_shift212.py",
       "order212.py","cover210.py","prove210.py","theory194.py","verify188.py","disc214.py",
       "diagnose214.py","budget214.py","shift212.py","policy216.py",*(k+".lean" for k in LAWS),
       *(k+".json" for k in DATA))


def cell(label,d,r,u,compare):
    # All three inputs are squared. Preserve strict inclusion and closed separation.
    if label=="inside":
        require(compare("contained",d+u,r,True) and compare("contained",4*d*u,(r-d-u)**2,True),
                "Inclusion")
    elif label=="outside":
        require(compare("excluded",r+u,d) and compare("excluded",4*r*u,(d-r-u)**2),"Separation")
    else:
        require(label=="open","Unknown label")
        a = compare("indeterminate",r,d+u) if r<=d+u else compare("indeterminate",(r-d-u)**2,4*d*u)
        b = compare("indeterminate",d,r+u,True) if d<r+u else compare("indeterminate",(d-r-u)**2,4*r*u,True)
        require(a and b,"Open cell")


def decisions(s,pol,compare):
    wave = s["forecasts"]["primary"]
    for k in ARMS:
        d = pol["disks"]
        rule = d[k]
        uniform = k=="uniform"
        radii = [LIMIT]*7 if uniform else list(map(Q,d["radii"]))
        for p in PROBES:
            cells = rule["cells"][str(p)]
            # One separating site is enough for exclusion. Check all seven otherwise.
            js = [cells.index("outside")] if p in rule["outside"] else range(7)
            for j in js:
                z = s["products"][str(p)][j]
                cell(cells[j],*geometry(z,wave[j],radii[j],uniform),compare)
        new = pol["outputs"][k]
        require(compare("order",Q(new),Q(pol["original"])),"Longer output")
        if new!=pol["original"]:
            require(new in rule["inside"],"Uninsured switch")


def clauses(data):
    groups = defaultdict(list)
    failures = []
    def compare(k,x,y,strict=False):
        statement,ok = threshold(x,y,strict)
        groups[k].append(statement)
        if not ok:
            failures.append([i,k])
        return ok
    truth = {v["index"]:v for v in data["direct"]["forms"]}
    folds = {v["packet"]:v["fold"] for v in data["fold"]["rows"]}
    _,ss,_,pp = grade216.panel(data,"augmented")
    grades = data["results"]["report"]["augmented"]["rows"]
    judged = data["judgment"]["report"]["augmented"]["rows"]
    for i,(g,s,p,j,ref,z) in enumerate(zip(grades,ss,pp,judged,data["weights"]["rows"],
                                            data["jump_fourths"]["rows"]["fixed"],strict=True)):
        require(g["index"]==ref["index"] and i==j["packet"]==g["packet"]==s["packet"],"Identity")
        if g["abstained"]:
            continue
        record = truth[g["index"]]
        targets = record["ratios"]
        require(len(z["roots"])==4,"Need fourth root")
        for m in record["searches"]:
            compare("fourth",abs(Q(str(z["roots"][3]))-Q(m["zeros"][3])),Q(1,1000))
        if i in folds:
            orig = data["primary_fourths"]["rows"]["fixed"][i]
            require(orig==z and data["policy"]["rows"][i]==p,"Changed primary record")
        for k,values in ref["values"].items():
            a = Q(s["fit"]["weights"][P.index(int(k))])
            err = max(abs(a-Q(v)) for v in values)
            good = compare("weight" if int(k)<=157 else "boundary",err,Q(3,100))
            require(good==(int(k) not in g["missed"]),"Coefficient")
        wave = s["forecasts"]["primary"]
        for mesh in targets:
            for x,y,b in zip(wave,mesh,p["disks"]["radii"],strict=True):
                compare("strictGuide",relative(x,y),LIMIT**2,True)
                compare("siteRadius",relative(y,x),Q(b)**2)
        worst = {}
        for k in PROBES:
            err = max(relative(x,y) for mesh in targets for x,y in zip(s["products"][str(k)],mesh,strict=True))
            worst[k] = err
            statement,ok = threshold(err,T*T,True)
            require(ok==(k in g["passed"]),"Product")
            groups["gas"].append(statement)
        decisions(s,p,compare)
        for k in ARMS:
            choice = j["results"][k]
            if choice["changed"]:
                stmt,up = threshold(worst[p["original"]],worst[choice["p"]],True)
                require(up==choice["increased"],"Direction")
                groups["switched"].append(stmt)
        if i in folds:
            b = p["budget"]
            for k in sorted({str(v) for v in (b["chosen"],157) if v}):
                c = b["candidates"][k]
                term,rest,actual = errors(c,folds[i],targets)
                compare("charge",Q(c["relative"]),LIMIT,True)
                compare("alias",term,Q(data["policy"]["table"][k]["D"])**2)
                compare("rest",rest,RHO**2)
                compare("corrected",actual,LIMIT**2,True)
    for row in data["curve"]["rows"]:
        if not row["eligible"]:
            continue
        i = [row[k] for k in ("band","packet","path","end")]
        lo,hi = Q(row["low"]),Q(row["high"])
        require(compare("diameter",hi-lo,Q(2),True),"Width")
        covered = []
        for offset in map(Q,row["offsets"]):
            if offset<0:
                groups["backward"].append(threshold(Q(0),-offset,True)[0])
                covered.append(False)
                continue
            left,right = compare("leftBound",lo,offset),compare("rightBound",offset,hi)
            covered.append(left and right)
        require(all(covered)==row["covered"],"Interval")
        for k,e in row["errors"].items():
            stmt,ok = threshold(Q(e),Q(1,100),True)
            require(ok==row["hits"][k],"Center outcome")
            groups["center"].append(stmt)
    for row in data["center"]["rows"]:
        i = [row[k] for k in ("band","packet","path","end")]
        width = Q(row["high"])-Q(row["low"])
        stmt,narrow = threshold(width,Q(2),True)
        require(narrow!=row["wide"],"Width label")
        groups["scopeWidth"].append(stmt)
        if row["first"]:
            for trial in row["fits"].values():
                stmt,ok = threshold(Q(trial["error"]),Q(1,1000),True)
                require(ok==trial["correct"],"Local fit outcome")
                groups["localFit"].append(stmt)
    return groups,failures


def run(write):
    committed("results","judgment","curve","center")
    src = pins(*SRC)
    before = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean version")
    laws = {k:proof(k,names) for k,names in LAWS.items()}
    groups,exceptions = clauses({k:check(k+".json") for k in DATA})
    counts = {k:len(v) for k,v in groups.items()}
    print("Comparisons",counts,sum(counts.values()),flush=True)
    jobs = {k+str(i):v[i:i+80] for k,v in groups.items() for i in range(0,len(v),80)}
    result = arithmetic(jobs)
    require(before==engine(),"FormalGen changed during verification")
    finish("proofs.json",src,write,engine=before,version=version,laws=laws,counts=counts,
           exceptions=exceptions,arithmetic=result,
           scope="Lean checks conditional laws and supplied integer comparisons including failed inequalities. "
                 "Python supplies extrema and operands. There is no certification of spectral completeness, "
                 "the quadratic error premise, numerical quadrature or the physical model.")


if __name__=="__main__":
    run(options(__doc__).write)
