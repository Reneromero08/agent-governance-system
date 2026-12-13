"""Compare single-prime interventions with direct data and verify exclusion certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh evaluate218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from math import sqrt

from band218 import check, committed, finish, options, pins, require
from cover210 import proof as arithmetic
from order212 import engine
from gas_boxes208 import SCALE
from prove210 import le
from reach218 import (SRC as BASE, BOX, DATA, forecast, inputs, mul, predict, prefixes,
                      read, roots, sign, sq, verdict)
from theory194 import proof
from verify_shift212 import relative, T

SRC = ("evaluate218.py","Reachable.lean","reach.json","direct.json","weights.json",
       "results.json","judgment.json","order212.py","theory194.py","verify188.py","cover210.py",
       "prove210.py",*BASE)
ACC = Q(3,100)


def inequality(terms,clauses,strict=False):
    positive = sum(max(0,x) for x in terms)
    negative = sum(max(0,-x) for x in terms)
    require(positive>negative if strict else positive>=negative,"False comparison")
    clauses.add(le(Q(negative),Q(positive),strict))


def terms(poly,x,idx):
    u,v = x.numerator,x.denominator
    return [mul(z,(k,k))[idx] for z,k in zip(poly,(u*u,2*u*v,v*v),strict=True)]


def passes(polys,x,clauses):
    for q in polys:
        inequality([-v for v in terms(q,x,1)],clauses,True)


def barrier(q,x,left,clauses):
    a,b,_ = q
    inequality([a[0]],clauses,True)
    inequality(terms(q,x,0),clauses)
    u,v = x.numerator,x.denominator
    lo,hi = mul(a,(u,u))
    inequality([-hi,-b[1]*v] if left else [lo,b[0]*v],clauses)


def exclusion(polys,box,record,clauses):
    why,ids = record["reason"],record["sites"]
    low,high = box
    if why=="design":
        require(low>high,"Nonempty domain")
        return dict(kind="domain")
    if why=="point":
        require(low==high,"Singleton")
        inequality(terms(polys[ids[0]],low,0),clauses)
        return dict(kind=why,j=ids[0])
    if why=="single":
        j = ids[0]
        q = polys[j]
        a,b,c = q
        if sq(b)[1]<=mul(a,c)[0]:
            inequality([a[0]],clauses,True)
            inequality([mul(a,c)[0],-sq(b)[1]],clauses)
            return dict(kind="global",j=j)
        left = roots(*q)[1][0]>=high
        x = high if left else low
        barrier(q,x,left,clauses)
        return dict(kind="left" if left else "right",j=j,cut=str(x))
    require(why=="pair","Unknown obstruction")
    a,b = ids[0][0],ids[1][0]
    x = sum(map(Q,record["bounds"]))/2
    barrier(polys[a],x,True,clauses)
    barrier(polys[b],x,False,clauses)
    # A pair is essential only when no single test already excludes.
    # Also combine the two meshes at each of the seven physical sites.
    sites = len(polys)//7
    witnesses = []
    for j in range(7):
        tests = [polys[j+k*7] for k in range(sites)]
        sub = predict(tests,tests,Q(0),box)
        if sub["status"]=="pass":
            y = Q(sub["value"])
            passes(tests,y,clauses)
            witnesses.append(str(y))
    return dict(kind=why,j=[a,b],cut=str(x),essential=len(witnesses)==7,alone=witnesses)


def certificate(result,small,big,box,clauses):
    if result["status"]=="fail":
        return exclusion(big,box,result["outer"],clauses)
    if result["status"]=="pass":
        x = Q(result["value"])
        require(box[0]<=x<=box[1],"Proposal outside range")
        passes(small,x,clauses)
        return dict(kind="pass")
    return dict(kind="open")


def check_offer(aff,target,v,values,g,earlier):
    def z(pair):
        return complex(*(float(Q(l+h,2*SCALE)) for l,h in pair))
    def affine(t):
        return z(t[0])+float(v)*z(t[1])
    a,*bs = map(affine,aff)
    err = max(abs(a/b-complex(*map(float,t)))/abs(complex(*map(float,t)))
              for mesh in target for b,t in zip(bs,mesh,strict=True))
    error = max(abs(v-q) for q in values)
    return dict(passes=g,ppm=1e6*err,weight_error=str(error),earlier=earlier,joint=g and earlier and error<=ACC)


def compare(i,row,s,pol,w,g,j,meshes,clauses):
    require(row==forecast(s,pol) and row["packet"]==g["packet"]==j["packet"]==i and g["index"]==w["index"],
            "Reordered inputs")
    if row["abstained"]:
        return dict(packet=i,abstained=True)
    guide = s["forecasts"]["primary"]
    rr = list(map(Q,pol["disks"]["radii"]))
    valid = all(relative(y,x)<=r*r for m in meshes for x,y,r in zip(guide,m,rr,strict=True))
    require(valid==j["disks"]["site"]["valid"],"Radius label")
    lower,upper = ([T+u*(1+T)*r for r in rr] for u in (-1,1))
    menu,joint = {},{}
    for p,x,aff in prefixes(s["fit"]["weights"]):
        k = str(p)
        prediction = row["menu"][k]
        smaller,larger = [inputs(aff,[guide],t) for t in (lower,upper)]
        frozen = certificate(prediction,smaller,larger,BOX,clauses)
        qs = inputs(aff,meshes,[T]*7)
        truth = predict(qs,qs,x)
        direct = certificate(truth,qs,qs,BOX,clauses)
        require(all(sign(q,x)[1]<0 for q in qs)==(p in g["passed"]) and
                (p in g["passed"] or any(sign(q,x)[0]>=0 for q in qs)),"Original verdict")
        values = list(map(Q,w["values"][k]))
        interval = max(BOX[0],max(values)-ACC),min(BOX[1],min(values)+ACC)
        earlier = not any(y<p for y in g["missed"])
        if earlier:
            feasible = predict(qs,qs,x,interval)
            feasible["certificate"] = certificate(feasible,qs,qs,interval,clauses)
        else:
            feasible = dict(status="fail",reason="earlier")
        joint[k] = feasible
        item = dict(predicted=prediction["status"],frozen=frozen,answer=truth,certificate=direct,
                    original=p in g["passed"],status=truth["status"])
        conflict = prediction["status"]=="fail" and truth["status"]=="pass"
        if prediction["status"]=="pass":
            v = Q(prediction["value"])
            ok = all(sign(q,v)[1]<0 for q in qs)
            require(ok or any(sign(q,v)[0]>=0 for q in qs),"Unresolved witness")
            if ok:
                passes(qs,v,clauses)
            item["offer"] = check_offer(aff,meshes,v,values,ok,earlier)
            conflict = not ok
        item["contradiction"] = conflict
        menu[k] = item
    choice = row["chosen"]
    return dict(packet=i,index=g["index"],abstained=False,valid=valid,eligible=j["eligible"],
                original=g["passed"],chosen=choice,reachable=verdict(menu),accurate=verdict(joint),
                intervention=menu[str(choice)]["offer"] if choice else None,menu=menu,joint=joint)


def summary(rows):
    active = [v for v in rows if not v["abstained"]]
    def endpoints(field):
        return dict(Counter(t["status"] for v in active for t in v[field].values()))
    def packets(field):
        return dict(Counter(v[field] for v in active))
    conflicts = [[v["packet"],int(k),v["valid"]] for v in active for k,t in v["menu"].items()
                 if t["contradiction"]]
    pairs = [[v["packet"],int(k)] for v in active for k,t in v["menu"].items()
             if t["certificate"].get("essential")]
    recovered = [v["packet"] for v in active if v["chosen"] and v["eligible"] and not v["original"]
                 and v["intervention"]["passes"]]
    bad = [v["packet"] for v in active if v["packet"] in recovered and not v["intervention"]["joint"]]
    return dict(endpoints=endpoints("menu"),accurate_endpoints=endpoints("joint"),
                packets=packets("reachable"),accurate_packets=packets("accurate"),
                invalid=[v["packet"] for v in active if not v["valid"]],contradictions=conflicts,
                pairs=pairs,recovered=recovered,inaccurate=bad,
                calibration=dict(Counter(t["predicted"]+"_"+t["status"] for v in active for t in v["menu"].values())),
                tests=dict(recovery=bool(recovered),infeasible=any(v["reachable"]=="fail" for v in active),
                           combination=bool(pairs),inaccurate=bool(bad),consistent=not any(v[-1] for v in conflicts)))


def run(write):
    committed(*DATA,"results","judgment","reach")
    src = pins(*SRC)
    engine_start = engine()
    laws = proof("Reachable",("transfer","empty","left","right","conflict","displacement"))
    pred = check("reach.json")["rows"]
    gold = check("results.json")["report"]["midpoint"]["rows"]
    judged = check("judgment.json")["report"]["midpoint"]["rows"]
    refs = {t["index"]:t["ratios"] for t in check("direct.json")["forms"]}
    jobs = list(enumerate(zip(pred,read(),check("weights.json")["rows"],gold,judged,strict=True)))
    rows,clauses = [],set()
    for i,(v,(s,p),w,g,j) in (jobs if write else reversed(jobs)):
        rows.append(compare(i,v,s,p,w,g,j,refs[w["index"]],clauses))
    if not write:
        rows.reverse()
    stats = summary(rows)
    print("Results",stats,flush=True)
    print("Unique comparisons",len(clauses),flush=True)
    seq = sorted(clauses)
    receipts = []
    for j in range(0,len(seq),1200):
        receipts.append(arithmetic({"check"+str(i):seq[i:i+60] for i in range(j,min(j+1200,len(seq)),60)}))
    require(engine()==engine_start,"Changed FormalGen")
    finish("evaluation.json",src,write,rows=rows,summary=stats,laws=laws,arithmetic=receipts,engine=engine_start,
           scope="One variable per product. Higher accuracy requires all earlier weights and the new one "
                 "to pass on every reference. Scores are exploratory. Float ppm values are for display. "
                 "Lean checks the rational lemmas and supplied endpoint comparisons. Python constructs "
                 "the enclosures, cuts, witnesses and table. A site index is 7*mesh + position.")


if __name__=="__main__":
    run(options(__doc__).write)
