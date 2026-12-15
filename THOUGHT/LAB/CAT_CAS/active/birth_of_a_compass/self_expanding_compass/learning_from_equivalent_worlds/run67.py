"""Reopen one reader, grade every fresh fixed game and try to generate a successor.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter,defaultdict
import sys
from source67 import digest,require,seal,hashes
from carrier67 import train,load,sources
from contest67 import take,move,evaluate
from audit67 import verify,old_failures
from rank67 import POLICIES
from search67 import Job
from worlds67 import signature,panel

KEY = "45583b92344878ae7d73392d3f6a887505b8a847b4ad6ac3482fb8176650f788"


def lock():
    return dict(training=sources(),grader=hashes("audit67.py","run67.py","protocol.md",
                                               "Branches.lean","proof67.py"))


def grade(job,totals,learned,p,a,first,row,summary):
    row.update(first=first,anchor=a)
    z = first["work"]
    summary.update(cases=1,baseline=z["ok"],exhausted=z["exhausted"],initial_visits=z["visits"])
    if z["ok"]:
        return
    result = evaluate(job,a,first,totals,learned,p)
    row["retry"] = result
    totals["audit_labels"] += verify(job,a,first,result["prices"])
    for name,arm in result["arms"].items():
        ok,v,w = arm["score"]
        summary.update({name:ok,name+"_visits":v,name+"_labels":w})
    # Reconstruct the actual two-faceted rank from the independent
    # verifier. The installed arm uses no second split or source ID.
    i = result["arms"]["mirror"]["index"]
    prices = result["prices"]
    seq = [b for b,x in sorted(zip(prices["pool"],prices["features"]),key=lambda e:e[1][1])][:3]
    require((i<0 and not seq) or
            (i>=0 and seq==list(result["attempts"][i]["seq"])),"standalone policy")
    if "child" in result:
        c = result["child"]
        miss = 1-c["parent"]["work"]["ok"]
        summary.update(successors=1,hard=miss,returns=int(c["ref"]==row.get("source")))
        if miss:
            require(c["ref"]!=row.get("source"),"trivial return")


def run(mode):
    if mode=="check":
        train("check")
    fixed = lock()
    engine,p,learned,token,seen = load()
    require(token==KEY and POLICIES[learned["arms"]["mirror"]["arm"]]==(0,1,0,0,0),"reader")
    retrospective = Counter()
    old = old_failures(engine,retrospective,learned,p)
    seal("history67",dict(reader=token,work=retrospective,rows=old,source=fixed),mode)
    rows = []
    costs = defaultdict(Counter)
    summaries = defaultdict(Counter)
    for name,i,(W,D,k,a,cost) in panel():
        u = signature(W,D,k)
        require(u not in seen,"public overlap")
        seen.add(u)
        job = Job(engine,W,D,k)
        row = dict(domain=name,i=i,public=u,words=len(W),questions=len(D),k=k,setup=cost)
        first,T = take(costs[name],job,a)
        grade(job,costs[name],learned,p,a,first,row,summaries[name])
        if first["work"]["ok"] and T[1,0]<job.n:
            b,proof = move(costs[name],job,a,T,p,first["events"])
            other,_ = take(costs[name],job,b)
            sub = dict(source=a,transfer=proof)
            grade(job,costs[name],learned,p,b,other,sub,summaries[name+"_exchange"])
            row["exchange"] = sub
        rows.append(row)
        if len(rows)%60==0:
            print(len(rows),{x:(s["cases"],s["baseline"],s["mirror"],s["ordinary"])
                             for x,s in summaries.items()},flush=True)
    require(lock()==fixed and len(rows)==480 and len(seen)==1200,"coverage or drift")
    seal("results67",dict(reader=token,sources=fixed,summary=summaries,rows=rows,costs=costs),mode)


if __name__=="__main__":
    run(sys.argv[1])
