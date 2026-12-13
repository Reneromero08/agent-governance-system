"""Check the two joint reflection fits against each prime reference separately.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit_reflect212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band212 import check, committed, finish, options, pins, require
from gas_gap208 import PRIMES, align, references
from reflect212 import P

SRC = ("audit_reflect212.py","reflect212.py","gas_gap208.py","score198.py","check_four208.py",
       "REFLECTION212.md","place212.py","placements.json", *(k+".json" for k in ("catalogue","eleven","base","high","next","reflection",
                                                 "checked","judge","fifth","four","feedback")))
CUTS = {"tight":Q(1,1000),"standard":Q(3,100),"loose":Q(1,10)}


def score(point,actual):
    y = Q(point)
    errors = [abs(y-Q(x)) for x in actual]
    return dict(errors=list(map(float,errors)),worst=float(max(errors)),sign=all(y*Q(x)>0 for x in actual),
                within=[k for k,c in CUTS.items() if max(errors)<=c])


def summary(rows,k):
    group = [r["scores"][k] for r in rows]
    by_ref = [max(t) for t in zip(*(g["errors"] for g in group),strict=True)]
    bad = {cut:[r["packet"] for r,v in zip(rows,group,strict=True) if cut not in v["within"]
                or r["fault"]] for cut in CUTS}
    return dict(maximum=max(by_ref),maxima=by_ref,worst_packet=max(rows,key=lambda r:r["scores"][k]["worst"])["packet"],
                passed={c:len(rows)-len(v) for c,v in bad.items()},missed=bad,
                sign=sum(v["sign"] and not r["fault"] for r,v in zip(rows,group,strict=True)))


def run(write):
    committed("reflection","placements")
    controls = check("placements.json")["rows"]
    src = pins(*SRC)
    bank = check("reflection.json")
    require(tuple(bank["primes"])==P and P[:28]==PRIMES, "Prime order")
    packets = check("eleven.json")["packets"]
    forms = align(check("catalogue.json")["forms"],packets,11)
    grids = [{v["index"]:v for v in check(s+".json")["rows"]} for s in ("base","high","next")]
    require(all(set(q)=={f["index"] for f in forms} for q in grids),"Reference set mismatch")
    bad = set(check("checked.json")["faults"]+check("judge.json")["faults"])
    rows = []
    require(len(controls)==len(packets),"Control admissions")
    for i,(f,p,est,old,test,feed) in enumerate(zip(forms,packets,bank["rows"],check("four.json")["rows"],
                            check("fifth.json")["rows"],check("feedback.json")["rows"],strict=True)):
        idx = f["index"]
        require(idx==feed["index"],"Packet order")
        actual = {q:references(q,f,*(g[idx] for g in grids)) for q in PRIMES}
        gaps = {str(q):max(r)-min(r) for q,r in actual.items()}
        scores = {}
        require(controls[i]["receipt"]==est["receipt"],"Input tape")
        arms = dict(est["answers"],**controls[i]["answers"])
        for k,size in (("52",52),("61",61),("dense",61),("spread",52)):
            arm = arms[k]
            w = arm["weights"]
            require(arm["pairs"]==size and len(w)==len(P), "Column count")
            for j,q in enumerate(PRIMES):
                scores[k+"_"+str(q)] = score(w[j],actual[q])
        d = test["test"]
        before = d["next107"]
        scores["original_107"] = score(before["point"],actual[107])
        scores["original_103"] = score(old["late"]["103"]["point"],actual[103])
        scores["adjusted_103"] = score(feed["answers"]["103"]["opt"],actual[103])
        inside = all(abs(Q(before["point"])-Q(u)) <= Q(before["radius"]) for u in actual[107])
        cells = {k:max(abs(Q(x)-Q(t,10**6))*2000000 for x,t in zip(v["weights"][:11],p,strict=True))
                 for k,v in arms.items()}
        rows.append(dict(index=idx,packet=i,scores=scores,warning=not d["inside"],covered=inside,
                         references107=actual[107],fault=idx in bad,gaps=gaps,cells={k:float(x) for k,x in cells.items()}))
    s = {k:summary(rows,k) for k in rows[0]["scores"]}
    aims = ("52_107","61_107","dense_107","spread_107","original_107","original_103","adjusted_103","52_103","61_103")
    for k in aims:
        print(k,s[k]["maximum"],s[k]["passed"],s[k]["sign"])
    flags = [r["packet"] for r in rows if r["warning"]]
    misses = s["original_107"]["missed"]["loose"]
    outside = [r["packet"] for r in rows if not r["covered"]]
    scale = {k:max(r["cells"][k] for r in rows) for k in ("52","61","dense","spread")}
    placement = dict(wins=all(x<y for x,y in zip(s["spread_107"]["maxima"],s["dense_107"]["maxima"],strict=True)),
                     spread=s["spread_107"]["passed"]["standard"]==len(rows),
                     dense=s["dense_107"]["passed"]["standard"]<len(rows))
    goal = {k:all(x<y for x,y in zip(s["61_107"]["maxima"],s[k]["maxima"],strict=True))
            for k in ("original_107","52_107")}
    print("Flags",flags,"loose errors",len(misses),"uncovered",outside,"wins",goal)
    finish("reflection_grade.json",src,write,rows=rows,summary=s,flags=flags,uncovered=outside,cell_use=scale,
           faults=sorted(bad),maximum_reduced=goal,placement=placement,tests=dict(alarm=31 in misses,complete=set(misses)<=set(flags),
           targets=all(s[k]["passed"]["standard"]==len(rows) for k in ("61_103","61_107"))),
           scope="Numerical held-out comparisons on an existing panel. These are distinct approximations "
           "of each Maass form. No certified error for the infinite wave or a new independence claim.")


if __name__ == "__main__":
    run(options(__doc__).write)
