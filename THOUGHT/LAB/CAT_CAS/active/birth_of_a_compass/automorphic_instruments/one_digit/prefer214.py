"""Prefer a certified shorter output without inspecting weight errors or gas targets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh prefer214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q

from band214 import check, committed, finish, options, pins, require
import digitbase
from disc214 import LIMIT, answer, geometry, possible
from grade_shift212 import product
from order212 import engine
from shift212 import P, PROBES
from theory194 import proof
from verify214 import arithmetic, threshold
from verify_shift212 import relative

PAST = ("predictions","shift","shift_grade","direct","bracket")
DATA = ("sparse","disc","direct","queue","results","selection","proofs")
SRC = ("prefer214.py","SafePrefix.lean","disc214.py","verify214.py","grade_shift212.py","verify_shift212.py",
       "order212.py","shift212.py","cover210.py","prove210.py","verify188.py","theory194.py",
       *(k+".json" for k in DATA))


def prefer(original,certified):
    # This is the entire policy. It never queries the hidden parameters or targets.
    return min([original,*certified])


def record(i,guess,inside,passed,bad):
    cut = prefer(guess,inside)
    require(cut<=guess and (cut==guess or cut in inside) and set(inside)<=set(passed),"Unsafe switch")
    joint = [p for p in passed if not any(q<=p for q in bad)]
    require(guess not in joint or cut in joint,"Lost joint pass")
    require(guess not in passed or cut in passed,"Lost gas pass")
    return dict(packet=i,original=guess,chosen=cut,safe=inside,passed=passed,joint=joint)


def evaluate(i,guess,bank,w,b,uniform,refs,bad,clauses,saved=None):
    rule = answer(bank,w,b,uniform,guess)
    require(saved is None or rule==saved,"Disk drift")
    cut = prefer(guess,rule["inside"])
    # After deciding, check every premise against both meshes.
    for ref in refs:
        for a,t,radius in zip(w,ref,b,strict=True):
            err = relative(a,t) if uniform else relative(t,a)
            item,ok = threshold(err,radius**2)
            require(ok,"Bad premise")
            clauses.append(item)
    if cut!=guess:
        for a,t,radius in zip(w,bank[str(cut)],b,strict=True):
            d,r,u = geometry(t,a,radius,uniform)
            for x,y in ((d+u,r),(4*d*u,(r-d-u)**2)):
                item,ok = threshold(x,y,True)
                require(ok,"No inclusion")
                clauses.append(item)
    passed = sorted(set.intersection(*(set(possible(bank,t)) for t in refs)))
    return record(i,guess,rule["inside"],passed,bad)


def old(data,clauses):
    refs = {r["index"]:r["ratios"] for r in data["direct"]["forms"]}
    require(data["shift_grade"]["valid"],"Prior faults")
    for i,(wave,fit,score,guide) in enumerate(zip(data["predictions"]["rows"]["fixed"],data["shift"]["rows"],
            data["shift_grade"]["rows"],data["bracket"]["rows"],strict=True)):
        require(i==score["packet"]==guide["packet"] and score["index"]==guide["index"],"Old index")
        weights = fit["answers"]["108"]["weights"]
        bank = {str(p):product(weights[:P.index(p)+1]) for p in PROBES}
        bad = [int(p) for p,t in score["fits"]["108"]["scores"].items() if int(p)>31 and
               "standard" not in t["within"]]
        yield evaluate(i,guide["choice"],bank,wave["ratios"],[LIMIT]*7,True,refs[score["index"]],bad,clauses)


def current(data,uniform,clauses):
    refs = {r["index"]:r["ratios"] for r in data["direct"]["forms"]}
    q = data["queue"]
    for i,grade in enumerate(data["results"]["report"]["supplemented"]["rows"]):
        sub = i==q["packet"]
        d = data["disc"]["supplement"] if sub else data["disc"]["rows"][i]
        f = q["addition"]["sparse"] if sub else data["sparse"]["rows"][i]
        plan = q["addition"]["selection"] if sub else data["selection"]["rows"][i]
        require(i==f["packet"]==grade["packet"]==d["packet"] and not grade["reference_fault"]
                and not grade["faults"] and d["choice"]==plan["primary"]["choice"],"New index")
        b = [LIMIT]*7 if uniform else list(map(Q,d["radii"]))
        r = evaluate(i,d["choice"],f["products"],f["forecasts"]["primary"],b,uniform,
                     refs[grade["index"]],grade["missed"],clauses,d["uniform" if uniform else "site"])
        require(r["passed"]==grade["passed"],"New scores")
        yield r


def summary(rows):
    summary = dict(n=len(rows),available=sum(bool(r["joint"]) for r in rows),
                   changed=[r["packet"] for r in rows if r["original"]!=r["chosen"]],
                   gains=[r["packet"] for r in rows if r["original"] not in r["joint"] and r["chosen"] in r["joint"]],
                   missed=[r["packet"] for r in rows if r["joint"] and r["chosen"] not in r["joint"]])
    for k in ("original","chosen"):
        summary[k] = dict(gas=sum(r[k] in r["passed"] for r in rows),joint=sum(r[k] in r["joint"] for r in rows),
                          counts=dict(Counter(str(r[k]) for r in rows)))
    return summary


def run(write):
    committed("disc","prefix")
    src = dict(pins(*SRC),**digitbase.pins(*("t212_"+k+".json" for k in PAST)))
    before = engine()
    require(before==check("proofs.json")["engine"],"FormalGen version")
    laws = proof("SafePrefix",("shrink","preserve","earliest"))
    clauses = []
    rows = dict(prior=list(old({k:digitbase.check("t212_"+k+".json") for k in PAST},clauses)))
    data = {k:check(k+".json") for k in DATA}
    rows.update(uniform=list(current(data,True,clauses)),site=list(current(data,False,clauses)))
    stats = {k:summary([r for r in v if k=="prior" or r["packet"]!=data["queue"]["packet"]]) for k,v in rows.items()}
    for k,s in stats.items():
        print(k,s["n"],"gas",s["chosen"]["gas"],"joint",s["original"]["joint"],s["chosen"]["joint"],
              "available",s["available"],"gains",s["gains"],"missed",s["missed"],flush=True)
    checks = arithmetic({"prefer"+str(i):clauses[i:i+100] for i in range(0,len(clauses),100)})
    require(before==engine(),"FormalGen change")
    finish("prefer.json",src,write,rows=rows,summary=stats,laws=laws,arithmetic=checks,
           scope="Post hoc joint score requires gas and all hidden weights in the selected output at .03. "
                 "Predictions and full fit costs unchanged. New summaries omit the original abstention.")


if __name__=="__main__":
    run(options(__doc__).write)
