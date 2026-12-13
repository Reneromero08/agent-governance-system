"""Test both premises behind the folded correction and the independent uncertainty witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh diagnose214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from math import sqrt

from band214 import check, committed, finish, options, pins, require
from budget214 import LIMIT, MENU, RHO, budget, norm2
from disc214 import decide, possible
from panel_audit214 import panel
from verify_shift212 import relative

DATA = ("queue","sparse","selection","predictions","matches","fourths","extra_matches","extra_fourths",
        "results","direct","fold","disc","budget")
SRC = ("diagnose214.py","FOLD214.md","DISC214.md","panel_audit214.py","grade214.py","disc214.py",
       "fold214.py","budget214.py","verify_shift212.py",*(k+".json" for k in DATA))


def errors(c,fold,targets):
    w,a = c["w"],c["term"]
    alias = relative(fold,a)
    def residual(t):
        return norm2([Q(x)-Q(y)-Q(z)+Q(u) for x,y,z,u in zip(w,t,fold,a,strict=True)])/norm2(w)
    other = max(residual(t[-1]) for t in targets)
    wave = max(relative(w,t[-1]) for t in targets)
    return alias,other,wave


def checks(c,fold,targets,d):
    alias,other,wave = errors(c,fold,targets)
    valid = alias<=d*d and other<=RHO**2
    require(not valid or wave<=Q(c["relative"])**2,"Broken triangle inequality")
    return dict(alias=sqrt(float(alias)),other=sqrt(float(other)),wave=sqrt(float(wave)),
                local=alias<=d*d,rest=other<=RHO**2,passes=wave<LIMIT**2,
                conditional=c["passes"],charged=float(Q(c["relative"])))


def within(wave,radii,targets):
    # In this test the radii scale with the guide, not the unknown target.
    return [max(relative(t[j],w) for t in targets)<=Q(b)**2
            for j,(w,b) in enumerate(zip(wave,radii,strict=True))]


def measure(data,forecast,b,disc,diag,row,targets):
    require(row["packet"]==diag["packet"]==disc["packet"]==b["packet"],"Identity")
    wave = forecast["forecasts"]["primary"]
    require(wave[-1]==b["candidates"]["157"]["w"],"Final reading drift")
    budgeted = {p:checks(c,diag["fold"],targets,Q(data["budget"]["charges"][p]["D"]))
                for p,c in b["candidates"].items()}
    tests = [possible(forecast["products"],mesh) for mesh in targets]
    require(row["passed"]==sorted(set.intersection(*map(set,tests))),"Product disagreement")
    statuses = [("pass" if mesh else "fail") for mesh in tests]
    choice = [("pass" if disc["choice"] in mesh else "fail") for mesh in tests]
    uniform = all(relative(w,y)<=LIMIT**2 for mesh in targets for w,y in zip(wave,mesh,strict=True))
    site = within(wave,disc["radii"],targets)
    ok = dict(uniform=uniform,site=all(site))
    result = {}
    for k in ok:
        rule = disc[k]
        correct = all(s==rule["menu"] for s in statuses)
        selected = all(s==rule["chosen"] for s in choice)
        if ok[k]:
            require((correct or rule["menu"]=="open") and (selected or rule["chosen"]=="open"),
                    "A decisive result conflicts with a target in its disk")
        result[k] = dict(prediction=rule["menu"],correct=correct,selected=selected,valid=ok[k])
    return dict(packet=row["packet"],index=row["index"],chosen=b["chosen"],scores=budgeted,
                checks=result,actual=tests,site=site,closure=diag["closure"],witness=disc["witness"],
                eligible=not (row["reference_fault"] or row["faults"]))


def summary(rows):
    good = [r for r in rows if r.get("eligible")]
    require(good,"No eligible readings")
    def failed(f):
        return [r["packet"] for r in good if not f(r)]
    def tally(pairs):
        return dict(n=len(pairs),maxima={k:max(t[k] for _,t in pairs) for k in ("alias","other","wave","charged")},
                    failures={k:[i for i,t in pairs if not t[k]] for k in ("local","rest","passes","conditional")})
    by_prime = {str(p):tally([(r["packet"],r["scores"][str(p)]) for r in good]) for p in MENU}
    picked = [(r["packet"],r["scores"][str(r["chosen"])]) for r in good if r["chosen"]]
    chosen = tally(picked) if picked else None
    discs = {}
    for k in ("uniform","site"):
        discs[k] = dict(Counter(r["checks"][k]["prediction"] for r in good))
        for field in ("valid","correct","selected"):
            discs[k][field] = sum(r["checks"][k][field] for r in good)
        discs[k]["bad"] = failed(lambda r:r["checks"][k]["valid"])
        discs[k]["undecided_or_wrong"] = failed(lambda r:r["checks"][k]["correct"])
    missing = [r["packet"] for r in rows if not r.get("eligible")]
    joint = failed(lambda r:r["chosen"] and r["chosen"]<157 and r["closure"]<1e-9 and
                   all(r["scores"][str(r["chosen"])][k] for k in ("local","rest","passes","conditional")) and
                   all(r["checks"]["site"][k] for k in ("correct","valid","selected")))
    return dict(n=len(rows),eligible=len(good),unavailable=missing,all_failed=sorted(missing+joint),
                chosen=chosen,by_prime=by_prime,discs=discs,closure=max(r["closure"] for r in good),
                witnesses=[r["packet"] for r in good if r["witness"] and r["witness"]["opposite"]],
                failures_by_site=[failed(lambda r:r["site"][j]) for j in range(7)],
                cutoffs=dict(Counter(str(r["chosen"]) for r in good)))


def run(write):
    committed("results","disc","budget","fold")
    src = pins(*SRC)
    data = {k:check(k+".json") for k in DATA}
    diag = {v["packet"]:v for v in data["fold"]["rows"]}
    targets = {v["index"]:v["ratios"] for v in data["direct"]["forms"]}
    reports = {}
    for name,v in data["results"]["report"].items():
        supplemented = name=="supplemented"
        _,sparse,choices,_ = panel(data,supplemented)
        rows = []
        for i,(f,s,r) in enumerate(zip(sparse,choices,v["rows"],strict=True)):
            follow = supplemented and i==data["queue"]["packet"] and data["queue"]["addition"]
            b,d = (data[k]["supplement"] if follow else data[k]["rows"][i] for k in ("budget","disc"))
            require(budget(f,data["budget"]["charges"])==b and decide(f,s,b)==d,"Forecast drift")
            if r["abstained"]:
                rows.append(dict(packet=i,index=r["index"],abstained=True))
            else:
                rows.append(measure(data,f,b,d,diag[i],r,targets[r["index"]]))
        stats = summary(rows)
        reports[name] = dict(rows=rows,summary=stats)
        print(name,stats["all_failed"],stats["discs"],stats["chosen"])
    finish("diagnostic.json",src,write,report=reports,
           scope="Checks on the fivefold finite grid and two numerical references. "
                 "The product envelope does not prove that its infinite limit is this measured harmonic.")


if __name__=="__main__":
    run(options(__doc__).write)
