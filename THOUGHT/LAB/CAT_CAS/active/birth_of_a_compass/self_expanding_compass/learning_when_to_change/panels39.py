"""Test the frozen search on the earlier offer and class exclusion task.

FRAME: calibration
CONSTRUCTION INPUTS: frozen offer recipe, declared shortest-first order, old class keys
VERIFICATION INPUTS: independent rank, traversal, modular counts, paid certificates and new offers
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
import sys
from operator39 import ACTIONS, solve, port, pool, make, require
from grade39 import cold, move, MODEL
from reader39 import ident, sources, seal
from unseen import independent

NAMES = ("shift5","graph","clock")
CAPS = (64,256,1024)


def panel(name,i,reader,code,rule,static,plan):
    p = make(name,i)
    rows = pool(p.offers,p.q,reader)
    rows.sort(key=lambda r:sum(map(bool,r)))
    arms = dict(cached=0,parent=1,split=static,disabled=plan[0],adaptive=plan[0])
    audit = {}
    for j,row in enumerate(rows):
        x,op = port(row,p.q,3960000+1000000*NAMES.index(name)+1000*i+j)
        trials = {a:solve(code,rule,a,x,op) for a in sorted(set(arms.values())|set(plan[:2]))}
        label = independent(name,row)
        require(all(t[0]==(label is not None) for t in trials.values()),"independent label")
        audit[j] = label,trials
    results = {}
    for arm,initial in arms.items():
        # First serve every distinct offer, then start anew with class skipping.
        action = initial
        work = calls = changes = 0
        for j,(_,trials) in audit.items():
            ans,bill,_,_,_,_,site = trials[action]
            work += sum(bill)
            calls += bill[2]
            if arm=="adaptive" and j+1<len(rows):
                nxt = move(plan,action,site)
                changes += int(nxt!=action)
                work += 1+int(nxt!=action)
                action = nxt
        action = initial
        paid = additions = cost_cert = 0
        seen = set()
        events = []
        for j,row in enumerate(rows):
            paid += 1
            additions += 1
            key = p.key(row) if p.key else sum(map(bool,row))
            if key in seen:
                continue
            label,trials = audit[j]
            ans,bill,_,_,_,_,site = trials[action]
            paid += sum(bill)
            additions += bill[2]
            if ans:
                result,price = p.cert(row)
                cost_cert += price
                require(key==result==label,"certificate")
                seen.add(result)
                events.append([paid,additions,cost_cert,result])
            # The service may end as soon as a class is certified.
            if arm=="adaptive" and j+1<len(rows):
                nxt = move(plan,action,site)
                paid += 1+int(nxt!=action)
                action = nxt
        def score(axis,independent_check):
            return [p.bill({e[3] for e in events if e[axis]+int(independent_check)*e[2]<=cap})
                    for cap in CAPS]
        results[arm] = dict(work=work,calls=calls,changes=changes,classes=len(seen),trace=ident(events),
              verified=score(0,True),standalone=score(0,False),old_calls=score(1,False),
              old_verified=score(1,True))
    return dict(index=i,rows=len(rows),positive=sum(a is not None for a,_ in audit.values()),
                pool=ident(rows),outcomes=ident(list(audit.values())),arms=results)


def total(records):
    totals = {}
    for a in records[0]["arms"]:
        results = [r["arms"][a] for r in records]
        stats = {k:sum(v[k] for v in results) for k in ("work","calls","changes","classes")}
        for k in ("verified","standalone","old_calls","old_verified"):
            stats[k] = list(map(sum,zip(*(v[k] for v in results),strict=True)))
            gaps = [sum(r["arms"][a][k])-sum(r["arms"]["cached"][k]) for r in records]
            stats[k+"_pairs"] = [sum(v>0 for v in gaps),gaps.count(0),sum(v<0 for v in gaps)]
        totals[a] = stats
    return dict(rows=sum(r["rows"] for r in records),positive=sum(r["positive"] for r in records),
                arms=totals)


def panels(mode,recovered):
    (reader,code),(rule,static,plan),_ = recovered
    records = {s:[panel(s,i,reader,code,rule,static,plan) for i in range(650,682)] for s in NAMES}
    stats = {s:total(rs) for s,rs in records.items()}
    stats["all"] = total(sum(records.values(),[]))
    t = stats["all"]
    print("offered",t["rows"],"positives",t["positive"],flush=True)
    for a,v in t["arms"].items():
        print(a,v["work"],v["calls"],v["verified"],v["verified_pairs"],sum(v["old_calls"]),flush=True)
    return seal("panels39.holo",mode,dict(reader=MODEL,panels=records,stats=stats,
                inputs=sources("panels39.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    panels(sys.argv[1],cold())
