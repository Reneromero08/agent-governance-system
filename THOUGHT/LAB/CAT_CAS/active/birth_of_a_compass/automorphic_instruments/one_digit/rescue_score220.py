"""Grade the separate profile and rounding studies on the same full population.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rescue_score220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import sqrt

from band220 import check, committed, finish, options, pins, require, translated
from band218 import routed
from digitbase import micro
from grade218 import DATA, SRC as BASE, panel
import panel_audit214 as audit
from profile_compare220 import merged, SRC as PROFILE
from score220 import DECISIONS
from shift212 import P, PROBES
from verify_shift212 import relative, T

RECORDS = (*DATA,"profile","profile_matches","profile_fourths","cell","results","judgment",*DECISIONS)
SRC = ("rescue_score220.py","score220.py","cell220.py","profile_compare220.py","panel_audit214.py",
       *BASE,*PROFILE,*(k+".json" for k in RECORDS))


def metric(row,packet,refs,targets):
    w = row["fit"]["weights"]
    def worst(readings):
        return max(relative(x,t) for mesh in targets for x,t in zip(readings,mesh,strict=True))
    err = {int(k):max(abs(Q(w[P.index(int(k))])-Q(y)) for y in values) for k,values in refs["values"].items()}
    missed = [p for p in sorted(err) if err[p]>Q(3,100)]
    cells = [P[j] for j,m in enumerate(packet) if micro(w[j])!=m]
    guide = worst(row["forecasts"]["primary"])
    products = {k:worst(row["products"][str(k)]) for k in PROBES}
    passed = [p for p in PROBES if products[p]<T*T]
    return dict(faults=row["fit"]["faults"],cells=cells,missed=missed,through157=not any(p<=157 for p in missed),
                maximum=str(max(x for p,x in err.items() if p<=157)),boundary=str(err[163]),
                ppm=1e6*sqrt(float(guide)),quarter=guide<Q(1,4000000)**2,passed=passed,
                joint=[p for p in passed if all(q>p for q in missed)],
                products={str(p):1e6*sqrt(float(e)) for p,e in products.items()})


def location(trial,form):
    w = trial["steps"][-1]["fit"]["wide"]
    err = max(abs(Q(w["r"])-Q(form[k])) for k in ("r","second_r"))
    return dict(accepted=trial["accepted"],sweep=trial["calls"],products=trial["products"],
                local_calls=trial["local_calls"],rank=len(trial["steps"]),error=str(err),
                located=trial["accepted"] and err<=Q(1,100))


def run(write):
    committed(*RECORDS)
    src = pins(*SRC)
    data = {k:check(k+".json") for k in RECORDS}
    with translated(),routed(audit):
        ordered,lookup,refs,health = audit.references(data)
    require(not health["faults"] or health["faults"]==data["results"]["health"]["faults"],"Reference drift")
    dense,rows = merged(data)
    d = dict(data,predictions=dense,matches=data["profile_matches"],fourths=data["profile_fourths"])
    report = audit.identities(d,ordered,lookup,refs)
    _,original,_,_ = panel(data,"midpoint")
    primary = data["results"]["report"]["midpoint"]["rows"]
    cells = {v["packet"]:v for v in data["cell"]["rows"]}
    targeted = {t["packet"]:t for t in data["profile"]["rows"]}
    require(sorted(cells)==[i for i,s in enumerate(original) if not s["abstained"] and
            "cell" in s["fit"]["faults"]],"Cell inventory")
    cell_scores,comparisons,full = [],[],[]
    for i in range(len(ordered)) if write else reversed(range(len(ordered))):
        f = ordered[i]
        idx = f["index"]
        valid = idx not in {r[0] for r in health["faults"]}
        ident = report["rows"][i]
        ref = data["weights"]["rows"][i]
        packet = data["eleven"]["packets"][i]
        require(idx==ident["index"]==ref["index"]==primary[i]["index"],"Wrong state")
        def measure(s):
            return metric(s,packet,ref,lookup[idx]["ratios"])
        if i in cells:
            arms = dict(original=measure(original[i]),**{a:measure(cells[i][a]) for a in ("clip","refit")})
            a,b,c = arms.values()
            require(a["maximum"]==b["maximum"] and a["boundary"]==b["boundary"],"Clipping changed tail")
            cell_scores.append(dict(packet=i,valid=valid,arms=arms,improved=Q(c["maximum"])<Q(b["maximum"]),
                tests={k:not v["cells"] and not v["faults"] and v["through157"] and v["quarter"]
                       for k,v in arms.items()}))
        if i in targeted:
            methods = {k:location(targeted[i][k],f) for k in ("fixed","profile")}
            comparisons.append(dict(packet=i,index=idx,arms=methods,valid=valid,nodes=ident["nodes"]))
        s = rows[i]
        wave = ident["gas"]
        row = dict(packet=i,index=idx,valid=valid,abstained=ident["abstained"],
                   nodes=ident["nodes"],match=ident["match"],fourth=ident["fourth"],
                   dense=bool(wave and max(wave)<1e-5),count=ident["count_resolved"])
        require(s["abstained"]==ident["abstained"],"Profile availability")
        if not s["abstained"]:
            weight = measure(s)
            row.update(weight=weight,eligible=valid and row["nodes"] and not weight["faults"] and not weight["cells"])
            if i not in targeted:
                require(weight["missed"]==primary[i]["missed"] and weight["passed"]==primary[i]["passed"],
                        "Original error label changed")
        full.append(row)
    if not write:
        for seq in (cell_scores,comparisons,full):
            seq.reverse()
    ids = lambda k:[r["packet"] for r in full if r.get(k)]
    located = {a:sum(t["valid"] and t["arms"][a]["located"] for t in comparisons) for a in ("fixed","profile")}
    costs = {a:{k:sum(t["arms"][a][k] for t in comparisons) for k in ("sweep","products","rank","local_calls")}
             for a in ("fixed","profile")}
    summary = dict(admitted=len(full),targeted=len(comparisons),located=located,costs=costs,
        lost=[i for i,v in enumerate(primary) if v["match"] and not full[i]["match"]],
        counts={k:len(ids(k)) for k in ("match","nodes","count","dense","eligible")},
        through157=[r["packet"] for r in full if r.get("eligible") and r["weight"]["through157"]],
        strict=[r["packet"] for r in full if r.get("eligible") and r["dense"] and r["weight"]["quarter"]
                and r["weight"]["through157"]],
        tests=dict(gain=located["profile"]>located["fixed"],three=located["profile"]>=3,
                   nodes=all(t["nodes"] for t in comparisons if t["arms"]["profile"]["accepted"]),
                   constrained=all(c["improved"] for c in cell_scores),
                   both=all(c["tests"]["clip"] and c["tests"]["refit"] for c in cell_scores)))
    print("Separate rescue",summary,flush=True)
    finish("rescue.json",src,write,summary=summary,rows=full,identities=report,locations=comparisons,cells=cell_scores,
           scope="Separate adjustments on known warnings, with all original outcomes unchanged. "
                 "Individual location tests use the local estimate before the subsequent refit.")


if __name__=="__main__":
    run(options(__doc__).write)
