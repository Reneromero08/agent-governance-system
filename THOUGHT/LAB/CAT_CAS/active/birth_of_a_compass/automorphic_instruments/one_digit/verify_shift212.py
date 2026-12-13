"""Run the general Lean arguments and replay exact finite comparison premises with FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_shift212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
import subprocess

from band212 import check, committed, finish, options, pins, require
from bracket212 import SITES, PROBES, FAMILIES, enclose, compare, bounds, classify
from cover210 import proof as arithmetic
from order212 import engine
from prove210 import le
from shift212 import P
from theory194 import proof
from verify188 import find_lean_binary

DATA = ("bracket","shift","residual","shift_grade","direct","predictions")
SRC = ("verify_shift212.py","WaveGuide.lean","ResidualBox.lean","bracket212.py","residual212.py",
       "gas_boxes208.py","gas_gap208.py","shift212.py","grade_shift212.py","order212.py","cover210.py",
       "prove210.py","theory194.py","verify188.py",*(k+".json" for k in DATA))
T = Q(1,10**5)
EPS = {"quarter":Q(1,4000000),"one":Q(1,10**6)}
LAWS = {"ResidualBox":("peak","scaled","close","accept"),
        "WaveGuide":("pass","reject","regret","square")}


def relative(w,t):
    x,y = map(Q,w)
    u,v = map(Q,t)
    return ((x-u)**2+(y-v)**2)/(u*u+v*v)


def ratios(cert):
    a,b = cert["distance2"]
    c,d = cert["denominator2"]
    require(0<=a<=b and 0<c<=d,"Unordered enclosure")
    return Q(a,d),Q(b,c)


def check_intervals(row):
    clauses = []
    for family in FAMILIES:
        for p in PROBES:
            block = row["intervals"][family][str(p)]
            require(len(block["sites"])==7 and block["status"]==classify(block["sites"]),"Status")
            for site in block["sites"]:
                l,h = ratios(site)
                if site["state"]=="excluded":
                    require(l>=T*T,"Exclusion")
                    clauses.append(le(T*T,l))
                elif site["state"]=="inside":
                    require(h<T*T,"Inclusion")
                    clauses.append(le(h,T*T,True))
                else:
                    require(site["state"]=="open" and l<T*T<=h,"Open")
                    clauses.extend((le(l,T*T,True),le(T*T,h)))
    return clauses


def wave_box(w,weights):
    # This second test uses the exact 108 point weights and binary64 wave.
    # Enclose each power and phase before forming the seven squared gaps.
    refs = [[bounds([z],Q(0)) for z in pair] for pair in w]
    cells = [bounds([x],Q(0)) for x in weights]
    out = {}
    for p in PROBES:
        n = P.index(p)+1
        base,*den = enclose(P[:n],cells[:n])
        v = [ratios(compare(base,d,t)) for d,t in zip(den,refs,strict=True)]
        out[p] = (max(a for a,b in v),max(b for a,b in v))
    return out


def decide(lo,hi,e):
    low = ((T-e)/(1+e))**2
    high = ((T+e)/(1-e))**2
    require(0<e<T<1 and lo<=hi,"Margin parameters")
    if hi<low:
        return "pass",[le(hi,low,True)]
    if lo>=high:
        return "fail",[le(high,lo)]
    return "open",[le(low,hi),le(lo,high,True)]


def check_menu(row,wave,truth,weights):
    values = wave_box(wave,weights)
    choice = row["choice"]
    lo,hi = values[choice]
    lower = min(a for p,(a,b) in values.items() if p!=choice)
    require(hi<lower and len(values)==10,"Unresolved guide choice")
    clauses = [le(hi,lower,True)]
    e2 = [relative(w,t) for mesh in truth for w,t in zip(wave,mesh,strict=True)]
    require(len(e2)==14 and max(e2)<min(EPS.values())**2,"Check guide premise")
    clauses.extend(le(x,min(EPS.values())**2,True) for x in e2)
    statuses = {}
    for k,e in EPS.items():
        status,parts = decide(lo,hi,e)
        clauses.extend(parts)
        statuses[k] = status
        if status=="pass":
            require(row["scores"][str(choice)]["maximum"]<1e-5,"Bad success")
        if status=="fail":
            require(all(q["maximum"]>=1e-5 for q in row["scores"].values()),"Missed possibility")
    return dict(index=row["index"],packet=row["packet"],choice=choice,squared=[str(lo),str(hi)],
                runner_up_lower=str(lower),wave_error2=str(max(e2)),statuses=statuses),clauses


def audit(data):
    bracket = data["bracket"]
    require(tuple(map(tuple,bracket["sites"]))==SITES and data["shift_grade"]["valid"],"Panel")
    table = {f["index"]:f["ratios"] for f in data["direct"]["forms"]}
    clauses,intervals,rows = [],[],[]
    for i,(a,b,c,d,g) in enumerate(zip(bracket["rows"],data["predictions"]["rows"]["fixed"],
             data["shift"]["rows"],data["residual"]["rows"],data["shift_grade"]["rows"],strict=True)):
        require(i==a["packet"]==g["packet"] and a["index"]==g["index"],"State mismatch")
        intervals.extend(check_intervals(a))
        item,conditions = check_menu(a,b["ratios"],table[a["index"]],c["answers"]["108"]["weights"])
        clauses.extend(conditions)
        rows.append(item)
        require(len(d)==9,"Missing fit")
        for fit in d.values():
            r = Q(fit["defect_limit"])
            require(0<=r<Q(9,10**6),"Feedback too large")
            clauses.append(le(r,Q(9,10**6),True))
    require(len(rows)==len(table)==35,"Missing state")
    counts = {k:dict(Counter(x["statuses"][k] for x in rows)) for k in EPS}
    print("Guide",counts,"conditions",len(clauses),"interval comparisons",len(intervals),flush=True)
    groups = {tag+str(i):batch[i:i+120] for tag,batch in (("bounds",intervals),("guide",clauses))
              for i in range(0,len(batch),120)}
    return rows,counts,arithmetic(groups)


def run(write):
    committed("bracket","residual","shift_grade")
    src = pins(*SRC)
    before = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean version changed")
    laws = {name:proof(name,names) for name,names in LAWS.items()}
    rows,counts,checks = audit({k:check(k+".json") for k in DATA})
    require(before==engine(),"FormalGen changed during verification")
    finish("shift_proofs.json",src,write,engine=before,version=version,laws=laws,rows=rows,
           comparisons=checks,summary=counts,eps={k:str(e) for k,e in EPS.items()},
           scope="Lean proves conditional implications and the supplied rational comparisons. Python constructs "
           "the matrices, intervals and maxima. The allowance is calibrated retrospectively on two meshes.")


if __name__=="__main__":
    run(options(__doc__).write)
