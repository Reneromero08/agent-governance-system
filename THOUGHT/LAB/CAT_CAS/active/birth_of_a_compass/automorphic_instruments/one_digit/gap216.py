"""Bound the least deviation from the comparison hull that lets a 163 product pass.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gap216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from unittest.mock import patch

from band216 import check, committed, finish, options, pins, require
from cover210 import proof as arithmetic
from gas_boxes208 import enclose
from gas_gap208 import bounds
import grade216
from order212 import engine
import prefix214
from prove210 import le
import replace214 as last
from shift212 import P
from verify_shift212 import relative, T
from verify214 import threshold

SRC = ("gap216.py","GAP216.md","move216.py","moved216.py","prefix214.py","replace214.py",
       "grade216.py","grade214.py","judge216.py","moved.json","move.json","judgment.json","results.json",
       "verify214.py","verify_shift212.py","order212.py","verify188.py","cover210.py","prove210.py",
       "bracket212.py","gas_boxes208.py","gas_gap208.py","score198.py","shift212.py",
       *(k+".json" for k in grade216.DATA))


def distance(x,y,l,r):
    require(x<=y and l<=r,"Inverted interval")
    return max(Q(0),l-y,x-r)


def bracket(weights,ref,meshes):
    n = P.index(163)
    prefix = enclose(P[:n],[bounds([v],Q(0)) for v in weights[:n]])
    targets = [[[bounds([v],Q(0)) for v in z] for z in mesh] for mesh in meshes]
    l,r = min(map(Q,ref)),max(map(Q,ref))
    x = Q(weights[n])
    b = distance(x,x,l,r)
    with patch.object(last,"DEPTH",18):
        leaves = last.cover(prefix,targets,l-b,r+b)
    require(Q(leaves[0]["low"])==l-b and Q(leaves[-1]["high"])==r+b and
            all(a["high"]==z["low"] for a,z in zip(leaves,leaves[1:])),"Gap in the union")
    low,high,point = b,b,x
    for leaf in leaves:
        a,c = Q(leaf["low"]),Q(leaf["high"])
        gap = distance(a,c,l,r)
        if leaf["status"]!="fail":
            low = min(low,gap)
        if leaf["status"]=="pass" and gap<high:
            high,point = gap,min(c,max(a,l))
    witness = last.verdict(prefix,targets,point,point)
    require(0<=low<=high<=b and distance(point,point,l,r)==high and witness["status"]=="pass",
            "No certified upper witness")
    return dict(hull=[str(l),str(r)],original=str(x),bound=[str(low),str(high)],point=str(point),
                check=witness,leaves=leaves,open_count=sum(v["status"]=="open" for v in leaves))


def packet32(form,s,w,g,targets,new):
    row = prefix214.measure((32,form,s,w,g,targets))
    actual = {p:[form[k][p-1] for k in ("first","second")] if p<=47 else w["values"][str(p)]
              for p in prefix214.LABELS}
    for j,p in enumerate(prefix214.LABELS[:-1]):
        actual[p] += [s["fit"]["weights"][j],new["fit"]["weights"][j]]
    row["arms"]["both"] = prefix214.scan(*prefix214.ranges("last",actual,[],targets))
    return row


def audit(data,rows,extra):
    tests = {}
    def add(name,a,b,strict=False):
        clause,ok = threshold(a,b,strict)
        tests.setdefault(name,[]).append(clause)
        return ok
    def verify(q):
        a,b = map(Q,q["worst2"])
        require(0<=a<=b,"Interval order")
        if q["status"]=="pass":
            require(add("inside",b,T*T,True),"Pass")
        elif q["status"]=="fail":
            require(add("outside",T*T,a),"Fail")
        else:
            require(q["status"]=="open" and add("left",a,T*T,True) and add("right",T*T,b),"Open")
    refs = {r["index"]:r["ratios"] for r in data["direct"]["forms"]}
    for row,new,ref,measured in zip(rows,data["move"]["rows"],data["weights"]["rows"],
                                     data["moved"]["report"]["augmented"]["rows"],strict=True):
        for v in (row["original"],*row["replacements"],*row["parts"]):
            verify(v)
        if "gap" in row:
            gap = row["gap"]
            for v in (gap["check"],*gap["leaves"]):
                verify(v)
            a,b = map(Q,gap["bound"])
            require(add("bracket",a,b),"Bounds")
            add("threshold",Q(3,100),a,True)
        require(row["index"]==ref["index"]==measured["index"] and
                new["packet"]==measured["packet"]==row["packet"],"Trial identity")
        for p,values in ref["values"].items():
            weight = Q(new["fit"]["weights"][P.index(int(p))])
            worst = max(abs(weight-Q(x)) for x in values)
            require(add("movedWeight",worst,Q(3,100))==(int(p) not in measured["missed"]),"New weight")
        for p,v in dict(new["products"],only=new["last"]).items():
            worst = max(relative(x,y) for mesh in refs[row["index"]] for x,y in zip(v,mesh,strict=True))
            actual = measured["only"] if p=="only" else int(p) in measured["passed"]
            require(add("movedProduct",worst,T*T,True)==actual,"New product")
    for arm in extra["arms"].values():
        for v in arm["menu"].values():
            verify(v)
    groups = {k+str(i):v[i:i+80] for k,v in tests.items() for i in range(0,len(v),80)}
    print("Arithmetic",sum(map(len,groups.values())),flush=True)
    return arithmetic(groups)


def run(write):
    committed("move","moved","results","judgment")
    src = pins(*SRC)
    before = engine()
    data = {k:check(k+".json") for k in (*grade216.DATA,"move","moved","results","judgment")}
    ordered = prefix214.align(data["catalogue"]["forms"],data["eleven"]["packets"],11)
    refs = {r["index"]:r["ratios"] for r in data["direct"]["forms"]}
    _,sparse,_,_ = grade216.panel(data,"augmented")
    grade = data["results"]["report"]["augmented"]["rows"]
    supp = data["queue"]["unresolved"]
    jobs = list(enumerate(zip(sparse,data["weights"]["rows"],grade,strict=True)))
    rows = []
    for i,(f,w,g) in (jobs if write else jobs[::-1]):
        idx = g["index"]
        require(idx==w["index"] and i==f["packet"]==g["packet"] and not
                (g["abstained"] or g["reference_fault"] or g["faults"]),"Invalid comparator")
        values = f["fit"]["weights"]
        row = last.evaluate(216,i,idx,values,w["values"]["163"],refs[idx],163 in g["passed"],i in supp)
        if row["original"]["status"]=="pass":
            row["gap"] = bracket(values,w["values"]["163"],refs[idx])
            print("Radius",i,list(map(float,map(Q,row["gap"]["bound"]))),flush=True)
        rows.append(row)
    if not write:
        rows.reverse()
    extra = packet32(ordered[32],sparse[32],data["weights"]["rows"][32],grade[32],
                     refs[grade[32]["index"]],data["move"]["rows"][32])
    report = dict(primary=last.summarize([r for r in rows if not r["supplement"]]),augmented=last.summarize(rows))
    lo,hi = map(Q,rows[32]["gap"]["bound"])
    tests = dict(beyond=lo>Q(3,100),tight=hi-lo<Q(1,10000),excluded=extra["arms"]["reference"]["verdict"]=="fail")
    print("Checks",tests,[(k,v["verdict"]) for k,v in extra["arms"].items()],flush=True)
    certificate = audit(data,rows,extra)
    require(before==engine(),"FormalGen changed")
    finish("gap.json",src,write,engine=before,summary=report,rows=rows,prefix=extra,tests=tests,
           arithmetic=certificate,scope="Distance to the reference hull at 163 with the earlier estimates fixed. "
           "Separate boxes vary earlier coefficients on packet 32. Python supplies outward bounds and operands. "
           "Lean checks the supplied endpoint comparisons. Numerical references are conditional.")


if __name__=="__main__":
    run(options(__doc__).write)
