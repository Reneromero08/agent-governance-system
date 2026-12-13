"""Verify the decisions, comparisons, and algebraic laws with the pinned Lean kernel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import defaultdict
from fractions import Fraction as Q
import subprocess

from band218 import check, committed, finish, options, pins, require
from budget214 import LIMIT, RHO
from cover210 import proof as arithmetic
from diagnose214 import errors
import grade218
from order212 import engine
from shift212 import P, PROBES
from strategy218 import PANELS
from theory194 import proof
from verify188 import find_lean_binary
from verify214 import threshold
from verify216 import LAWS as PRIOR, decisions
from verify_shift212 import T, relative

LAWS = dict(PRIOR,EdgeGuard=("vertex","midpoint","anyCenter"),
            SelectivePrefix=("preserve","gap","resolved","shortSafe","closerFails"))
DATA = (*grade218.DATA,"results","judgment")
SRC = ("verify218.py","verify216.py","verify214.py","judge216.py","judge218.py","verify_shift212.py",
       "order212.py","cover210.py","prove210.py","theory194.py","verify188.py","disc214.py",
       "diagnose214.py","budget214.py","shift212.py","policy216.py",*(k+".lean" for k in LAWS),
       *(k+".json" for k in DATA),*grade218.SRC)


def reciprocal(d,compare):
    waves = d["waves"]["forms"]
    rows = d["predictions"]["rows"]["fixed"]
    def ticks(v):
        require(len(v)==3 and 0<v[0]<v[1]<v[2],"Unresolved triple")
        return tuple(round(x*10**9) for x in v)
    distances = {}
    for i,w in enumerate(waves):
        a = ticks(w["first_three"])
        for j,r in enumerate(rows):
            if not r["abstained"]:
                b = ticks(r["triple"]["roots"])
                distances[i,j] = max(abs(x-y) for x,y in zip(a,b,strict=True))
    eligible = []
    accepted = []
    for (i,j),h in distances.items():
        if h<=30000000:
            eligible.append([i,j,h])
            require(compare("admission",Q(h),Q(30000000)),"Threshold")
            other = [y for (k,l),y in distances.items() if (k==i) != (l==j)]
            if not other or compare("reciprocal",Q(h),Q(min(other)),True):
                accepted.append([i,j])
    excluded = [x for x in distances.values() if x>30000000]
    if excluded:
        require(compare("nearestOutside",Q(30000000),Q(min(excluded)),True),"Omitted eligible link")
    require(d["matches"]["matches"]["fixed"]==dict(pairs=accepted,eligible=eligible),"Pair rule")
    return dict(eligible=len(eligible),links=len(accepted),tested=len(distances),
                maximum=max((distances[i,j] for i,j in accepted),default=None),
                nearest_excluded=min(excluded,default=None))


def clauses(data):
    groups = defaultdict(list)
    exceptions,links = [],{}
    def compare(k,x,y,strict=False):
        statement,ok = threshold(x,y,strict)
        groups[k].append(statement)
        if not ok:
            exceptions.append([arm,i,k])
        return ok
    def label(k,x,y,strict,expected):
        statement,ok = threshold(x,y,strict)
        require(ok==expected,"Wrong label "+k)
        groups[k].append(statement)
    truth = {v["index"]:v for v in data["direct"]["forms"]}
    folds = {v["packet"]:v["fold"] for v in data["fold"]["rows"]}
    for arm in PANELS:
        i = None
        d,ss,_,pp = grade218.panel(data,arm)
        links[arm] = reciprocal(d,compare)
        grades = data["results"]["report"][arm]["rows"]
        judged = data["judgment"]["report"][arm]["rows"]
        for i,(g,s,p,j,ref,z,t) in enumerate(zip(grades,ss,pp,judged,data["weights"]["rows"],
                                 d["fourths"]["rows"]["fixed"],d["predictions"]["rows"]["fixed"],strict=True)):
            require(g["index"]==ref["index"] and i==j["packet"]==g["packet"]==s["packet"],"Identity")
            if g["abstained"]:
                require(not z["roots"],"Fourth after abstention")
                continue
            record = truth[g["index"]]
            targets = record["ratios"]
            require(len(z["roots"])==4 and z["roots"][:3]==t["triple"]["roots"],"Fourth or prefix")
            for m in record["searches"]:
                compare("fourth",abs(Q(str(z["roots"][3]))-Q(m["zeros"][3])),Q(1,1000))
            # The remaining checks cover the primary arm and the sole new estimate in the control.
            if arm!="midpoint" and (arm!="vertex" or i not in data["queue"]["unresolved"]):
                continue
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
            def worst(values):
                return max(relative(x,y) for mesh in targets for x,y in zip(values,mesh,strict=True))
            label("dense",worst(t["ratios"]),T*T,True,g["dense"])
            for k in ("raw","step5","step6","step7"):
                for u,x in enumerate(s["forecasts"][k]):
                    label("control",max(relative(x,m[u]) for m in targets),T*T,True,not g["gas"][k]["lost"][u])
            bank = {k:worst(s["products"][str(k)]) for k in PROBES}
            for k in PROBES:
                label("gas",bank[k],T*T,True,k in g["passed"])
            decisions(s,p,compare)
            choices = j["results"]
            early,selected,base = (Q(choices[k]["p"]) for k in ("site","selective","baseline"))
            require(compare("prefix",early,selected) and compare("prefix",selected,base),"Shortening")
            if selected<base:
                require(base==163 and selected in p["disks"]["site"]["inside"],"No certificate")
                for k in p["disks"]["site"]["inside"]:
                    if k<base:
                        gaps = p["gap2"]
                        require(compare("choice",Q(gaps[str(selected)]),Q(gaps[str(k)]),k<selected),"Tie")
            for choice in choices.values():
                if choice["changed"]:
                    label("switched",bank[base],bank[choice["p"]],True,choice["increased"])
            if arm=="midpoint":
                b = p["budget"]
                for k in sorted({str(v) for v in (b["chosen"],157) if v}):
                    c = b["candidates"][k]
                    term,rest,actual = errors(c,folds[i],targets)
                    compare("charge",Q(c["relative"]),LIMIT,True)
                    compare("alias",term,Q(data["policy"]["table"][k]["D"])**2)
                    compare("rest",rest,RHO**2)
                    compare("corrected",actual,LIMIT**2,True)
    for arm in PANELS[2:]:
        trials = data["strategy"]["arms"][arm]["trials"]
        for r,t in zip(data["results"]["windows"][arm]["rows"],trials,strict=True):
            i,p = r["packet"],t["proposal"]
            require(i==t["packet"],"Packet")
            if not p:
                continue
            a,b,c = (Q(p[k]) for k in ("low","high","center"))
            if arm=="midpoint":
                require(compare("window",max(abs(a-c),abs(b-c)),Q(1,100),True),"Center guard")
            for v,ok in zip(r["minimum_discrepancy"],r["covered"],strict=True):
                if v is not None:
                    label("premise",Q(v),Q(1,40),False,ok)
            label("location",Q(r["fit_error"]),Q(1,1000),True,r["accurate"])
    return groups,exceptions,links


def run(write):
    committed("results","judgment")
    src = pins(*SRC)
    before = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean version")
    laws = {k:proof(k,names) for k,names in LAWS.items()}
    groups,exceptions,links = clauses({k:check(k+".json") for k in DATA})
    counts = {k:len(v) for k,v in groups.items()}
    print("Comparisons",counts,sum(counts.values()),flush=True)
    jobs = {k+str(i):v[i:i+80] for k,v in groups.items() for i in range(0,len(v),80)}
    receipt = arithmetic(jobs)
    require(before==engine(),"FormalGen changed during verification")
    finish("proofs.json",src,write,engine=before,version=version,laws=laws,counts=counts,
           exceptions=exceptions,links=links,arithmetic=receipt,
           scope="Lean checks conditional laws and supplied comparisons. Python supplies the minima, "
                 "maxima, radii and operands. Match and fourth checks span all four cohorts. Product, "
                 "weight and control comparisons cover midpoint and any new vertex estimates. This "
                 "does not certify spectral completeness, quadrature, physical interpretation or the "
                 "quadratic discrepancy premise.")


if __name__=="__main__":
    run(options(__doc__).write)
