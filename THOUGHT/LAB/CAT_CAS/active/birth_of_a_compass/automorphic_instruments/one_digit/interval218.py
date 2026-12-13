"""Bracket the least change from independent weights using a convex single-site exclusion.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh interval218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band218 import check, committed, finish, options, pins, require
from cover210 import proof as arithmetic
import digitbase
from gap216 import bracket, distance
from gas_boxes208 import SCALE, SITES, ZERO, delta, enclose, factor, power_box, square_bounds, times, units
import grade218
from order212 import engine
import replace214 as last
from shift212 import P
from theory194 import proof
from verify214 import threshold
from verify_shift212 import T

OLD = ("sparse","weights","direct","gap")
SRC = ("interval218.py","OneSite.lean","INTERVAL218.md","gap216.py","gas_boxes208.py",
       "gas_gap208.py","replace214.py","shift212.py","bracket212.py","verify214.py",
       "verify_shift212.py","order212.py","cover210.py","prove210.py","theory194.py",
       "verify188.py","results.json","judgment.json",*grade218.SRC)
LABELS = [list(site) for site in SITES[1:]]
N = P.index(163)
TARGET = Q(3,100)


def signs(prefix,targets,x):
    # With x=None use the slopes in the prime weight instead of function values.
    def component(s):
        return delta((ZERO,ZERO),power_box(163,s)) if x is None else factor(163,units(x,x),s)
    a,*bs = [times(y,component(s)) for y,s in zip(prefix,SITES,strict=True)]
    result = []
    for m,mesh in enumerate(targets):
        for j,(b,t) in enumerate(zip(bs,mesh,strict=True)):
            c = times(b,t)
            lo,hi = square_bounds(delta(a,c))
            r,s = square_bounds(c)
            require(x is None or r>0,"Possible singular comparison")
            lower,upper = 10**10*lo-s,10**10*hi-r
            require(lower<=upper,"Reversed sign")
            result.append(dict(mesh=m,site=j,range=[lower,upper]))
    require(len(result)==14,"Missing comparison")
    return result


def classify(records):
    failed = [v for v in records if v["range"][0]>=0]
    return ("fail" if failed else "pass" if all(v["range"][1]<0 for v in records) else "open"),failed


def refine(weights,meshes,gap):
    prefix = enclose(P[:N],[units(Q(v),Q(v)) for v in weights[:N]])
    targets = [[[units(Q(v),Q(v)) for v in z] for z in mesh] for mesh in meshes]
    lead = signs(prefix,targets,None)
    a,b = map(Q,gap["hull"])
    x = Q(weights[N])
    require(x==Q(gap["original"]) and a<=b,"Weight drift")
    h = min(b,max(a,x))
    anchor = signs(prefix,targets,x)
    require(classify(anchor)[0]=="pass","Fitted value changed")
    convex = all(v["range"][0]>=0 for v in lead)
    base = dict(leading=lead,convex=convex,positive=all(v["range"][0]>0 for v in lead),
                anchor=anchor,nearest=str(h),start=str(x))
    if not convex:
        return dict(**base,bound=None,reason="curvature")
    trace = []
    def probe(q):
        records = signs(prefix,targets,q)
        verdict,failed = classify(records)
        trace.append(dict(x=str(q),status=verdict,failed=failed))
        return verdict,records
    verdict,witness = probe(h)
    if verdict=="open":
        return dict(**base,bound=None,reason="nearest undecided",trace=trace)
    good,bad = h,None
    if verdict=="fail":
        good,bad,witness = x,h,anchor
        for _ in range(44):
            y = (good+bad)/2
            status,recs = probe(y)
            if status=="open":
                break
            if status=="pass":
                good,witness = y,recs
            else:
                bad = y
    lo,hi = (abs(h-bad) if bad is not None else Q(0)),abs(h-good)
    blocking = [] if bad is None else classify(signs(prefix,targets,bad))[1]
    if bad is not None:
        require(blocking and (a<=b<=bad<good<=x or x<=good<bad<=a<=b),"Exclusion direction")
    require(0<=lo<=hi==distance(good,good,a,b) and classify(witness)[0]=="pass","Bracket endpoint")
    base_lo,base_hi = map(Q,gap["bound"])
    return dict(**base,bound=list(map(str,[lo,hi])),trace=trace,steps=len(trace)-1,
                fail=None if bad is None else str(bad),blockers=blocking,
                point=str(good),pass_sites=witness,overlap=max(lo,base_lo)<=min(hi,base_hi),
                tight=hi-lo<Q(1,10**10),beyond=lo>TARGET)


def control():
    data = {k:digitbase.check("t216_"+k+".json") for k in OLD}
    v = data["gap"]["rows"][32]
    s,w = (data[k]["rows"][32] for k in ("sparse","weights"))
    require(s["packet"]==v["packet"]==32 and w["index"]==v["index"],"Control packet")
    meshes, = [t["ratios"] for t in data["direct"]["forms"] if t["index"]==w["index"]]
    weights = s["fit"]["weights"]
    q = bracket(weights,w["values"]["163"],meshes)
    require(q==v["gap"],"Reference bracket drift")
    return dict(band=216,packet=32,gap=q,refined=refine(weights,meshes,q))


def audit(rows):
    groups = {}
    def test(key,a,b,strict=False):
        stmt,ok = threshold(a,b,strict)
        groups.setdefault(key,[]).append(stmt)
        return ok
    for row in rows:
        q,r = row["gap"],row["refined"]
        for part in [*q["leaves"],q["check"]]:
            lo,hi = map(Q,part["worst2"])
            if part["status"]=="fail":
                require(test("outside",T*T,lo),"Exclusion")
            elif part["status"]=="pass":
                require(test("inside",hi,T*T,True),"Pass")
            else:
                require(part["status"]=="open" and test("lower",lo,T*T,True)
                        and test("upper",T*T,hi),"Open")
        for v in r["leading"]:
            a = v["range"][0]
            test("leading",Q(max(0,-a)),Q(max(0,a)),True)
        if r["bound"] is None:
            continue
        for v in r["pass_sites"]:
            require(test("accepted",Q(0),Q(-v["range"][1]),True),"Pass sign")
        for v in r["blockers"]:
            require(test("rejected",Q(0),Q(v["range"][0])),"Fail sign")
        l,h = map(Q,r["bound"])
        a,b = map(Q,q["bound"])
        require(test("overlap",max(l,a),min(h,b))==r["overlap"] and
                test("width",h-l,Q(1,10**10),True)==r["tight"] and
                test("floor",TARGET,l,True)==r["beyond"],"Endpoint labels")
    return arithmetic({k+str(i):v[i:i+80] for k,v in groups.items() for i in range(0,len(v),80)})


def run(write):
    committed("results","judgment")
    src = dict(pins(*SRC),**digitbase.pins(*("t216_"+k+".json" for k in OLD)))
    before = engine()
    laws = proof("OneSite",("chord","convex","exclude"))
    dev = control()
    data = {k:check(k+".json") for k in (*grade218.DATA,"results","judgment")}
    _,sparse,_,_ = grade218.panel(data,"midpoint")
    grades = data["results"]["report"]["midpoint"]["rows"]
    refs = {r["index"]:r["ratios"] for r in data["direct"]["forms"]}
    jobs = list(enumerate(zip(sparse,data["weights"]["rows"],grades,strict=True)))
    rows,omitted = [],[]
    for i,(s,w,g) in (jobs if write else reversed(jobs)):
        idx = g["index"]
        require(i==g["packet"]==s["packet"] and idx==w["index"],"Reference identity")
        if g["abstained"] or g["reference_fault"] or g["faults"]:
            omitted.append(i)
            continue
        values,ref,meshes = s["fit"]["weights"],w["values"]["163"],refs[idx]
        row = last.evaluate(218,i,idx,values,ref,meshes,163 in g["passed"],i in data["queue"]["unresolved"])
        row["passed"] = g["passed"]
        if row["original"]["status"]=="pass":
            q = bracket(values,ref,meshes)
            r = refine(values,meshes,q)
            row.update(gap=q,refined=r)
            print(i,q["open_count"],r["bound"] and list(map(float,map(Q,r["bound"]))),
                  [(v["mesh"],v["site"]) for v in r.get("blockers",[])],flush=True)
        rows.append(row)
    if not write:
        rows.reverse()
    passes = [v for v in rows if "gap" in v]
    def alone(v):
        low = Q(v["gap"]["bound"][0])
        bound = v["refined"]["bound"]
        return v["passed"]==[163] and (low>TARGET or bound and Q(bound[0])>TARGET)
    sole = [v["packet"] for v in passes if alone(v)]
    tests = dict(repeat=bool(sole),positive_floor=any(v["refined"].get("bound") and
                 Q(v["refined"]["bound"][0])>0 for v in passes),
                 **{k:all(v["refined"].get(k) for v in passes) if passes else None
                    for k in ("positive","overlap","tight")})
    print("Sole",sole,tests,"omitted",sorted(omitted),flush=True)
    receipt = audit([dev,*passes])
    require(before==engine(),"FormalGen changed during proof")
    finish("interval.json",src,write,labels=LABELS,scale=SCALE**2,control=dev,omitted=sorted(omitted),
           rows=rows,summary=last.summarize(rows),sole=sole,tests=tests,engine=before,
           arithmetic=receipt,laws=laws,scope="Conditional distance to the hull at 163. Earlier estimates "
           "are fixed. Python supplies the outward enclosures and operands. Lean verifies rational "
           "chord identities, conditional exclusion and supplied comparisons. Mesh numbers start at zero.")


if __name__=="__main__":
    run(options(__doc__).write)
