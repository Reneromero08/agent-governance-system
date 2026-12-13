"""Check the frozen forecasts beyond 107 against new modular solves and separate projections.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reach212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band212 import check, committed, finish, options, pins, require
from audit_reflect212 import score, summary
from grid204 import build
from gas_gap208 import align
import grids206
from reflect212 import P

NEW = ("109","113","127","131")
SOLVE = ((.252,.296),184,392,.29,1.534,296)
PROJ = {"first": ((.302,.292,.261,.252),384,.43,1.528,320),
        "second": ((.306,.296,.265,.256),400,.61,1.534,304)}
SRC = ("reach212.py","REACH212.md","audit_reflect212.py","reflect212.py","place212.py","grid204.py","grids206.py",
       "score198.py","catalogue.json","eleven.json","placements.json","reflection.json","reflection_grade.json")


def references(f,system,grids):
    z = grids206.solve(system,f,"second")
    faults = []
    if (z["rank"]+1 != z["terms"] or z["terms"] != SOLVE[1] or z["r"]!=f["second_r"]
            or z["residual"]>1e-6 or z["through47"]>1e-5):
        faults.append("system")
    projections = {}
    for side,rules in grids.items():
        form = dict(second_r=f["r" if side=="first" else "second_r"],second=f[side])
        require(len(form["second"])==47,"Comparator size")
        projections[side] = {p:grids206.project(g,form,p) for p,g in rules.items()}
    values = {p:[z["primes"][p],*(projections[s][p] for s in PROJ)] for p in NEW}
    gaps = {p:max(v)-min(v) for p,v in values.items()}
    faults.extend(p for p,v in gaps.items() if v>1e-6)
    return dict(system=z,projections=projections,values=values,gaps=gaps,faults=faults)


def run(write):
    committed("reflection","placements","reflection_grade")
    src = pins(*SRC)
    forms = align(check("catalogue.json")["forms"],check("eleven.json")["packets"],11)
    a,b = [check(k+".json")["rows"] for k in ("reflection","placements")]
    initial = check("reflection_grade.json")
    require(not initial["faults"] and len(forms)==len(a)==len(b)==len(initial["rows"]),"Missing forms")
    system = build(*SOLVE)
    grids = {s:{p:build((h,),int(p),*cfg) for p,h in zip(NEW,hs,strict=True)}
             for s,(hs,*cfg) in PROJ.items()}
    rows = []
    order = list(range(len(forms)))
    with patch.object(grids206,"PRIMES",NEW):
        for i in order if write else order[::-1]:
            f = forms[i]
            require(f["index"]==initial["rows"][i]["index"] and a[i]["receipt"]==b[i]["receipt"],"Lost identity")
            obs = references(f,system,grids)
            scores = {}
            for k,entry in (a[i]["answers"]|b[i]["answers"]).items():
                for p,actual in obs["values"].items():
                    scores[k+"_"+p] = score(entry["weights"][P.index(int(p))],actual)
            rows.append(dict(packet=i,index=f["index"],scores=scores,reference=obs,fault=bool(obs["faults"])))
            if len(rows)%5==0:
                print("New primes",len(rows),flush=True)
    if not write:
        rows.reverse()
    s = {k:summary(rows,k) for k in rows[0]["scores"]}
    faults = [r["index"] for r in rows if r["fault"]]
    ok = {}
    for k in ("52","dense","spread","61"):
        for p in NEW:
            v = s[k+"_"+p]
            print(k,p,v["maximum"],v["passed"])
            if p in NEW[:2] or k in ("spread","61"):
                yes = p in NEW[:2] and k in ("spread","61")
                ok[k+"_"+p] = not faults and ((v["passed"]["tight"]==len(rows)) if yes
                                                 else (v["passed"]["standard"]<len(rows)))
    print("Reference faults",faults,"failed predictions",[k for k,v in ok.items() if not v])
    finish("reach.json",src,write,rows=rows,summary=s,faults=faults,tests=ok,primes=NEW,system=SOLVE,projections=PROJ,
           scope="New targets on the same states after observing errors through 107. No retuning or new public inputs.")


if __name__=="__main__":
    run(options(__doc__).write)
