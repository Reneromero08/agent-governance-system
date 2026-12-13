"""Audit the selected actions by explicit pairs, deployed sensors and older regressions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
"""
from functools import lru_cache
from itertools import combinations
from collections import Counter

from growth import (ROOT,FOUND,ancestor,check,cli,decode,digest,ident,open_packet,
                    restore,save,WORDS)
from tree_study import ARMS,SIMPLE,lineage,stream
from plan_inquiry import Menu,Planner
from audit_inquiry import bill,dictionary,difference,feasible,replay
from check_share import history as regress


def rebuild(roles,options):
    # Independent partition count on all pairs of individual states.
    # Shared cache across the policies on this installation only.
    @lru_cache(None)
    def partitions(ids,credit,span):
        pairs = [(i,j,roles[i][0]==roles[j][0],roles[i]==roles[j]) for i,j in combinations(ids,2)]
        result = []
        for n in range(1,span+1):
            for action in combinations(range(len(options)),n):
                cost = sum(options[i][2] for i in action)
                if cost>credit:
                    continue
                rows = {j:tuple(options[k][3][j] for k in action) for j in ids}
                if len(set(rows.values()))<=1:
                    continue
                a = b = c = 0
                for i,j,context,equal in pairs:
                    if rows[i]!=rows[j]:
                        a += 1
                        b += context
                        c += equal
                result.append((action,a,b,c,cost))
        return result

    def build(program):
        span,order = program
        def key(row):
            _,a,b,c,p = row
            return tuple((x*a+y*b+z*c)/(p**e) for j in order for x,y,z,e in [WORDS[j]])
        def one(ids,left,rest=()):
            lookup = sorted(set(roles[i] for i in ids))
            if len(lookup)==len({g for g,v in lookup}):
                return ["output",[list(item) for item in lookup]]
            if not rest:
                candidates = partitions(ids,left,span)
                if not candidates:
                    return ["unresolved",list(ids)]
                rest = max(candidates,key=key)[0]
            i = rest[0]
            _,_,price,col = options[i]
            return ["query",i,[[v,one(tuple(j for j in ids if col[j]==v),left-price,rest[1:])]
                                for v in sorted(set(col[j] for j in ids))]]
        return one(tuple(range(len(roles))),2)
    return build


def verify(w,kind,entry,receipts,pin,expected,patterns):
    opts = dictionary(w,kind=="familiar")
    d = Menu(w.roles,tuple(opts),w.budget)
    ok = feasible(d.roles,opts,list(range(len(w.roles))),2)
    check(ok==(kind!="impossible"),"Unexpected feasibility")
    direct = rebuild(d.roles,opts)
    rows = entry["results"]
    check(set(rows)==set(receipts)==set(ARMS),"Missing arm")
    prices = {}
    for arm in ARMS:
        result = rows[arm]
        if arm in expected:
            check(direct(expected[arm])==result["tree"],"Wrong ordered product")
        paid = replay(w,opts,result,receipts[arm],pin+entry["world"],False)
        if arm=="exact" or (arm=="active" and kind!="test"):
            check((paid<=2)==ok,"Wrong feasibility result")
        if kind=="silent":
            check(paid==0,"Unnecessary reading")
        if not ok:
            check(paid==17,"Impossible release")
        prices[arm] = paid
    planner = Planner(d)
    possible = [planner.build(word,patterns)["success"] for word in WORDS]
    return prices,possible


def summarize(group,k):
    logs,reports,prices,oracle = zip(*group,strict=True)
    times = {a:[x[a] for x in prices] for a in ARMS}
    counts = {a:sum(t<=2 for t in vals) for a,vals in times.items()}
    running = {a:bill(logs,reports,a) for a in ARMS}
    for arm in ARMS:
        running[arm]["joint"] = sum(r["results"][arm].get("pairs",0) for r in logs)
        running[arm]["scores"] = sum(r["results"][arm].get("scores",r["results"][arm]["work"][0])
                                      for r in logs)
    comparisons = {a:difference(times["active"],times[a],300+k) for a in ARMS[1:]}
    gain = comparisons["previous"]
    ceiling = sum(any(row) for row in oracle)
    beyond = sum(t<=2 and not any(row) for row,t in zip(oracle,times["active"],strict=True))
    coverage = list(map(sum,zip(*oracle,strict=True)))
    witness = next((row["world"] for row,t in zip(logs,times["active"],strict=True) if t>2),None)
    print(k,counts,"ceiling",ceiling,"beyond",beyond,"gain",gain,flush=True)
    return dict(counts=counts,costs=running,comparisons=comparisons,any_old=ceiling,
                coverage=coverage,beyond=beyond,failed_world=witness,oracle=ident(oracle),
                threshold=gain["mean"]>=.10 and gain["interval"][0]>0)


def run(write,pin,cold):
    raw = (ROOT/"cold.json").read_bytes()
    check(digest(raw)==cold,"Wrong deployment")
    uses = decode(raw)
    data = open_packet("trees.holo",pin,FOUND)
    final,programs,patterns = lineage(data["parent"])
    check(uses["trees"]==pin and data["programs"]==ident(programs),"Mismatched arm")
    panels = {k:[] for k in range(1,5)}
    controls = Counter()
    for (k,kind,i,w),row,receipts in zip(stream(),data["records"],uses["rows"],strict=True):
        check(row["world"]==ident(vars(w)) and (k,kind,i)==(row["phase"],row["kind"],row["index"]),
              "Wrong installation")
        stage = 1 if k==1 else 2
        active,prior = programs[stage],programs[stage-1]
        arms = dict(active=active,previous=prior,original=programs[0],same_options=(active[0],prior[1]),
                    reset=data["reset"][stage-1][0],simple=SIMPLE)
        outcomes,possible = verify(w,kind,row,receipts,pin,arms,patterns)
        if k:
            panels[k].append((row,receipts,outcomes,possible))
        else:
            controls[kind] += 1
    check(controls==dict(impossible=16,familiar=16,silent=16),"Wrong controls")
    scores = [summarize(panels[k],k) for k in range(1,5)]
    retention = regress(dict(ancestor()[0],weights=final["weights"]))
    outcome = dict(programs=programs,link=data["parent"],plans=pin,cold=cold,retention=retention,
                   results=scores,controls=dict(controls),passed=all(r["threshold"] for r in scores[:2]))
    save("scores.json",outcome,write)


if __name__=="__main__":
    run(*cli(2))
