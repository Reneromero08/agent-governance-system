"""Verify the all-zero obstruction and seek matching constructive upper bounds.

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
from collections import Counter
import sys
from source68 import require,digest,fetch,seal,hashes
from run68 import load,files,KEY
from play68 import new
from policy68 import loss as marks
from worlds68 import draw,panel,signature

ORIGINAL = "7aac99a4494aef985656181f2bf8fd05a297d902115d141d4e796d5290dfea1f"


def lower(W,D):
    # Greedy public packing. Any returned packing is sufficient for
    # the bound. No special handling of the linked domain.
    used = 0
    chosen = []
    for word in sorted(W,key=lambda w:(w.bit_count(),w)):
        if word and not word&used:
            chosen.append(word)
            used |= word
    m = len(chosen)
    require(len({w for w in chosen})==m and set(chosen)<=set(W),"selection")
    require(all(not (x&y) for i,x in enumerate(chosen) for y in chosen[:i]),"not disjoint")
    census = [sum(any((w>>i)&1 for i in d) for w in chosen) for d in D]
    require(max(census)<=3,"contact load")
    # With L contacts use d=L-1, leaving at most four answers.
    # Need 2*(2*m - 3*d) <= 4. Never assert this suffices.
    limit = 1+(max(0,2*m-2)+2)//3
    return dict(packed=chosen,peak=max(census),minimum=limit,
                witness_pairs=m*(m-1)//2,deck_tests=len(D)*m)


def trial(engine,p,law,code,old):
    totals = Counter()
    records = []
    seen = {s["public"] for s in old}
    for i in [*range(12),*range(1000,1012)]:
        W,D,k,a,cost = draw("linked",i)
        tag = signature(W,D,k)
        if i<12:
            matched, = [r for r in old if r["domain"]=="linked" and r["i"]==i]
            require(matched["public"]==tag and matched["anchor"]==a,"changed game")
        else:
            require(tag not in seen,"duplicate")
            seen.add(tag)
        bound = lower(W,D)
        limit = 11
        case = W,D,limit-1,a,cost
        arena,first,T = new(engine,case,p,law,totals)
        record = dict(i=i,public=tag,first=first,bound=bound,anchor=a,setup=cost)
        chosen = first
        if not first["work"]["ok"]:
            action,data,T = arena.action(a,marks(first,len(D)),code,"policy",first)
            record.update(retry=action)
            chosen = data
        record["solved"] = int(bool(chosen and chosen["work"]["ok"]))
        if record["solved"]:
            events = chosen["events"]
            require(events["wrong"]==events["refused"]==0 and
                    events["correct"]==events["located"]==events["events"] and
                    bound["minimum"]<=events["max_depth"]<=limit,"verification")
            record.update(events=events,tree=digest(T.tolist()))
        records.append(record)
    return records,totals


def run(mode):
    source,key = fetch("results68")
    require(key==ORIGINAL and source["source"]==files(),"freeze")
    rows = source["rows"]
    proof = []
    veto = Counter()
    for r,case in zip(rows,panel(),strict=True):
        name,i,(W,D,k,a,c) = case
        require((name,i,a,signature(W,D,k))==(r["domain"],r["i"],r["anchor"],r["public"]),"case")
        result = lower(W,D)
        refused = result["minimum"]>k+1
        success = r["initial"]["work"]["ok"] or r["folded"]["work"]["ok"] or any(
            v["ok"] for v in r.get("arms",{}).values())
        require(not (refused and success),"false positive")
        if refused:
            veto[name] += 1
        proof.append(result)
    print("veto",veto,flush=True)
    engine,p,law,_,code,token,_ = load()
    require(token==KEY,"reader")
    tests,work = trial(engine,p,law,code,rows)
    for part in (tests[:12],tests[12:]):
        print("linked",part[0]["i"],Counter((v["bound"]["minimum"],v["first"]["work"]["ok"],
              v["solved"]) for v in part),sum(v.get("events",{}).get("events",0) for v in part),flush=True)
    seal("bound68",dict(inputs=hashes("bound68.py","bound.md"),source=key,screen=proof,
                        veto=veto,rows=tests,work=work),mode)


if __name__=="__main__":
    run(sys.argv[1])
