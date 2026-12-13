"""Test earlier-weight sensitivity with interval-valued interventions at every product cutoff.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh prefix214.py --check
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
from bracket212 import classify
from cover210 import proof as arithmetic
from gas_boxes208 import ONE, SITES, compare, factor, times
from gas_gap208 import bounds
from order212 import engine
from prove210 import le
from score198 import align
from shift212 import P, PROBES
from verify_shift212 import ratios, T

KEYS = ("reference","last","expanded","padded")
DATA = ("direct","catalogue","eleven","sparse","weights","queue","results","last","proofs")
SRC = ("prefix214.py","PREFIX214.md","replace214.py","bracket212.py","cover210.py","prove210.py","verify188.py",
       "order212.py","score198.py","gas_gap208.py","gas_boxes208.py","shift212.py","verify_shift212.py",
       *(k+".json" for k in DATA))
LABELS = P[:P.index(163)+1]


def ranges(key,actual,weights,meshes):
    cells = []
    for j,p in enumerate(LABELS):
        v = list(actual[p])
        if key=="expanded" and p<163:
            v.append(weights[j])
        width = (Q(1,2000000) if key=="padded" else
                 Q(3,100) if p==163 and key in ("last","expanded") else Q(0))
        cells.append(bounds(v,width))
    if key=="padded":
        targets = [[[bounds(t,Q(1,10**7)) for t in zip(a,b,strict=True)] for a,b in zip(*meshes,strict=True)]]
    else:
        targets = [[[bounds([x],Q(0)) for x in point] for point in mesh] for mesh in meshes]
    return cells,targets


def scan(cells,targets):
    acc = [ONE]*len(SITES)
    menu = {}
    for p,cell in zip(LABELS,cells,strict=True):
        acc = [times(a,factor(p,cell,s)) for a,s in zip(acc,SITES,strict=True)]
        if p not in PROBES:
            continue
        tests = [compare(acc[0],d,t) for mesh in targets for d,t in zip(acc[1:],mesh,strict=True)]
        intervals = list(map(ratios,tests))
        lo,hi = map(max,zip(*intervals,strict=True))
        j = max(range(len(tests)),key=lambda i:intervals[i][0])
        menu[str(p)] = dict(status=classify(tests),worst2=[str(lo),str(hi)],worst_site=j%7,
                            mesh=j//7,max_error=[sqrt(float(lo)),sqrt(float(hi))])
    require(tuple(map(int,menu))==PROBES,"Missing product")
    states = {v["status"] for v in menu.values()}
    verdict = "pass" if "pass" in states else "fail" if states=={"fail"} else "open"
    return dict(verdict=verdict,menu=menu)


def measure(job):
    i,form,f,weights,grade,meshes = job
    require(weights["index"]==form["index"]==grade["index"] and f["packet"]==grade["packet"]==i
            and not (grade["reference_fault"] or grade["faults"]),"Invalid fit or comparator")
    actual = {p:[form[k][p-1] for k in ("first","second")] if p<=47 else weights["values"][str(p)]
              for p in LABELS}
    require(all(actual[p]==weights["values"][str(p)] for p in (37,41,43,47)),"Reference order")
    output = {k:scan(*ranges(k,actual,f["fit"]["weights"],meshes)) for k in KEYS}
    for p in map(str,PROBES):
        original = output["reference"]["menu"][p]
        for k in KEYS[1:]:
            larger = output[k]["menu"][p]
            a,b = map(Q,original["worst2"])
            x,y = map(Q,larger["worst2"])
            require(x<=a<=b<=y,"Non-nested enclosure")
            if k=="last" and p!="163":
                require(larger==original,"Changed earlier factor")
            if k=="expanded" and p!="163":
                require(larger["status"] in ("open","pass" if int(p) in grade["passed"] else "fail"),
                        "Excluded fitted control")
    return dict(packet=i,index=grade["index"],arms=output,original=grade["passed"])


def summary(rows):
    out = {}
    for k in KEYS:
        def outcome(r):
            return r["arms"][k]["verdict"]
        out[k] = dict(states=dict(Counter(map(outcome,rows))),
                      losses=[r["packet"] for r in rows if r["original"] and outcome(r)=="fail"],
                      rescues=[r["packet"] for r in rows if not r["original"] and outcome(r)=="pass"],
                      open=[r["packet"] for r in rows if outcome(r)=="open"],
                      products=dict(Counter(q["status"] for r in rows for q in r["arms"][k]["menu"].values())))
    return out


def audit(rows):
    clauses = []
    for r in rows:
        for arm in r["arms"].values():
            for v in arm["menu"].values():
                lo,hi = map(Q,v["worst2"])
                require(0<=lo<=hi,"Negative")
                if v["status"]=="pass":
                    require(hi<T*T,"Inside")
                    clauses.append(le(hi,T*T,True))
                elif v["status"]=="fail":
                    require(lo>=T*T,"Excluded")
                    clauses.append(le(T*T,lo))
                else:
                    require(v["status"]=="open" and lo<T*T<=hi,"Unexpected open")
                    clauses.extend([le(lo,T*T,True),le(T*T,hi)])
    print("Prefix inequalities",len(clauses),flush=True)
    return arithmetic({"prefix"+str(i):clauses[i:i+100] for i in range(0,len(clauses),100)})


def run(write):
    committed("last")
    src = pins(*SRC)
    data = {k:check(k+".json") for k in DATA}
    ordered = align(data["catalogue"]["forms"],data["eleven"]["packets"],11)
    supply = {r["index"]:r["ratios"] for r in data["direct"]["forms"]}
    forecasts = data["sparse"]["rows"]
    q = data["queue"]
    forecasts[q["packet"]] = q["addition"]["sparse"]
    scored = data["results"]["report"]["supplemented"]["rows"]
    jobs = [(i,f,t,w,g,supply[f["index"]]) for i,(f,t,w,g) in enumerate(
            zip(ordered,forecasts,data["weights"]["rows"],scored,strict=True))]
    rows = list(map(measure,jobs if write else jobs[::-1]))
    if not write:
        rows.reverse()
    registered = [r for r in rows if r["packet"]!=q["packet"]]
    require(len(rows)==34 and len(registered)==33,"Missing packet")
    stats = dict(registered=summary(registered),supplemented=summary(rows))
    print(stats["registered"],flush=True)
    before = engine()
    require(before==data["proofs"]["engine"],"FormalGen change")
    proof = audit(rows)
    require(before==engine(),"Compiler changed")
    finish("prefix.json",src,write,rows=rows,summary=stats,arithmetic=proof,
           scope="Fixed menu with coefficient hulls, not an enclosure proof for the true Maass states. "
                 "Lean checks supplied rational inequalities after Python computes interval endpoints.")


if __name__=="__main__":
    run(options(__doc__).write)
