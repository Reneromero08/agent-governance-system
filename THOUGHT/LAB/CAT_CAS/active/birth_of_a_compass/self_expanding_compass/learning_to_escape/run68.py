"""Grade the sealed byte and compare coverage, new openings and cost.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter,defaultdict
import sys
from source68 import require,seal,digest,hashes
from carrier68 import load,train,sources
from play68 import new
from worlds68 import panel,signature
from audit68 import verify_ancestor,controls,compare
from read67 import get

KEY = "fdeb01aa42b3a22f55b5fb26f19d9b4d8dfcbc82b2847a7d6298e5e9a959fa15"
REPAIR = ("policy","blank","shuffled","no_gain","unfolded","just_fold","flat",
          "random","pilot","forward","wide","reciprocal")
MOVES = ("policy","blank","shuffled","no_gain","unfolded","flat","ban","tabu","random")
QUOTA = dict(test=24,pairs=16,sparse=12,dense=12,large=4,atlas=4,linked=4)
STEPS = 8


def files():
    return dict(fit=sources(),trial=hashes("run68.py","audit68.py","Reflection.lean",
                                         "proof68.py","protocol.md"))


def run(mode):
    frozen = files()
    if mode=="check":
        train("check")
    engine,p,law,prior,code,key,seen = load()
    require(key==KEY,"image")
    previous = get("results67")
    seen.update(r["public"] for r in previous["rows"])
    checked = controls(engine,p,law,code)
    seal("history68",dict(source=frozen,reader=key,**checked),mode)
    rows = []
    totals = defaultdict(Counter)
    audits = Counter()
    routes = Counter()
    summary = Counter()
    for name,i,case in panel():
        W,D,k,a,cost = case
        u = signature(W,D,k)
        require(u not in seen,"nonfresh")
        seen.add(u)
        arena,first,T = new(engine,case,p,law,totals[name])
        folded = verify_ancestor(arena,prior,a,first,audits)
        row = dict(domain=name,i=i,public=u,initial=first,folded=folded,construction=cost,
                   anchor=a,words=len(W),physical=len(D),depth=k,budget=arena.job.budget)
        summary.update(start=first["work"]["ok"],folded=folded["work"]["ok"])
        if not first["work"]["ok"]:
            row["arms"] = compare(arena,a,first,code,REPAIR)
            summary.update({h:v["ok"] for h,v in row["arms"].items()})
        elif T[1,0]<len(D) and routes[name]<QUOTA[name]:
            routes[name] += 1
            backup = digest(T.tolist())
            b,proof = arena.convert(a,first,T)
            row.update(second=b,source=proof["converted"],backup=backup)
            row["walks"] = {h:arena.explore(a,b,code,h,STEPS) for h in MOVES}
            require(backup==digest(T.tolist()) and first["events"]==arena.job.check(a,T),
                    "backup drift")
            audits.update(backup=first["events"]["events"])
        rows.append(row)
        if len(rows)%40==0 or len(rows)==430:
            print(name,i,len(rows),dict(routes),dict(summary),flush=True)
    require(len(rows)==430 and files()==frozen,"coverage")
    seal("results68",dict(source=frozen,reader=key,rows=rows,costs=totals,audit=audits,
                          summary=summary,starts=routes),mode)


if __name__=="__main__":
    run(sys.argv[1])
