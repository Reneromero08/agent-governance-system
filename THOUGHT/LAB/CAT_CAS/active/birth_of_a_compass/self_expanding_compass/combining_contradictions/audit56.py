"""Reconstruct transitions and forecasts without the incremental cost representation.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run56.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how contradictions combine and use them to challenge a confident forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from collections import Counter,defaultdict
from source56 import HERE,seal,fetch,pin,require,WINDOW,HORIZON,inspect
from run56 import worlds,FIRST,restore,READER,TRI,FIVE,SEVEN,LONG,DOUBLE,THREE,CROSS
from sixteenth56 import load
from audit54 import independent
from divisors54 import truth
from verify56 import price


def direct(events,d,p,spec,targets):
    active = []
    projection = [set() for t in targets]
    for m,cap in spec:
        if m*d>639:
            continue
        match = price(events,d,p,m)
        if match is None or match[0]>cap:
            continue
        cost,cells = match
        active.append([m,cap,cost])
        for t,options in zip(targets,projection,strict=True):
            row = cells.get(t%d,{})
            # Reoptimize the cost on both possible completions at this
            # target. A forced single sign must survive the entire union.
            before = min(sum(y!=s for y in row.values()) for s in (1,-1))
            j = t%(m*d)
            for x in (1,-1):
                z = x*p**((t//d)%2)
                if j in row and row[j]!=z:
                    continue
                filled = {**row,j:z}
                after = min(sum(y!=s for y in filled.values()) for s in (1,-1))
                if cost-before+after<=cap:
                    options.add(x)
    answer = None
    if active:
        require(all(projection),"no completions")
        if all(len(v)==1 for v in projection):
            answer = [next(iter(v)) for v in projection]
    return active,answer


def evidence(seq,m):
    # Only for attribution after grading. All assessed repetitions
    # are odd, so the base orientation persists across the full copy.
    w,p = truth(seq)
    require(m%2 and w%m==0,"ambiguous world")
    d = w//m
    k,cells = price([(i,2*b-1) for i,b in enumerate(seq)],d,p,m)
    edits = set()
    for row in cells.values():
        majority = 1 if sum(row.values())>0 else -1
        edits.update(u for u,v in row.items() if v!=majority)
    require(len(edits)==k,"edit count")
    return d,p,edits


def audit(mode):
    spec,_,(delay,_,ms,_),_,rules,_,feature,learner,params,key = load()
    bags,tags = restore()
    grade,ref = fetch("results56")
    require(tags==grade["sources"] and key==READER,"archive")
    totals,work = Counter(),Counter()
    groups = defaultdict(Counter)
    witnesses = []
    targets = range(WINDOW,WINDOW+HORIZON)
    counts = {TRI[1]:(3,1),FIVE[1]:(5,1),SEVEN[1]:(7,1),DOUBLE[1]:(3,2),
              THREE[0]:(3,1),THREE[1]:(3,3),CROSS[0]:(5,1),CROSS[1]:(5,2)}
    for i,bag in enumerate(bags):
        schedules = dict(worlds(FIRST+10*i))
        for name,entry in bag.items():
            signs = inspect(entry,feature,learner,rules,params)
            note = entry["notes"]["active"]
            pred,n,bill,released = entry["rows"]["active"]
            seq = schedules[name][LONG-WINDOW:]
            target = [2*x-1 for x in seq[WINDOW:]]
            require(note["witness"][0][0]==delay and all(x==2*seq[t]-1 for t,x in signs),"signs")
            work.update(note["work"])
            totals.update(checked=1,signs=len(signs),paid=n,training=bill)
            different = note["trace"]!=entry["notes"]["rollback"]["trace"]
            status = "right" if pred and pred[1][1:]==target else ("wrong" if pred else "abstain")
            rows = groups[name+"/"+status]
            rows.update(cases=1,changed=int(different),trigger=int(bool(note["transitions"])))
            for tick,size,d,p,survived in note["transitions"]:
                history = signs[:size]
                require(history and history[-1][0]<=tick and
                        (size==len(signs) or signs[size][0]>=tick),"time")
                sets,_ = direct(history,d,p,spec,[])
                require(sets==survived and independent(history,d,p,(),())[0]==0,"trigger")
                totals.update(checks=1,empty=int(not sets))
            if note["expanded"]:
                if not note["live"]:
                    require(not pred,"empty")
                else:
                    _,d,p,_,_ = note["promoted"][-1]
                    if note["extended"]:
                        sets,answer = direct(signs,d,p,spec,targets)
                        live = len(sets)
                        totals.update(unions=1,several=int(live>1),several_release=int(live>1 and released))
                        rows.update(extended=1,several=int(live>1))
                    else:
                        live,answer = independent(signs,d,p,ms,targets)
                    totals.update(confirmed=1,released=released)
                    require(live==note["live"] and (pred[1][1:] if pred else None)==answer,"projection")
            if name in counts:
                m,k = counts[name]
                d,p,edits = evidence(seq,m)
                require(len(edits)==k,"shape")
                seen = {t%(d*m) for t,x in signs}
                touched = len(seen&edits)
                seen_all = touched==k
                exact = bool(note["promoted"] and note["promoted"][-1][1:3]==[d,p])
                gaps = len({t%(d*m) for t in targets}-seen)
                conflict = price(signs,d,p,m)[0]
                rows.update(covered=int(seen_all),base=int(exact),missing=gaps,complete=int(not gaps),
                            identified=int(conflict==k),both=int(conflict==k and exact))
                witnesses.append([i,name,status,d,p,sorted(edits),touched,gaps,conflict,
                                  note["promoted"][-1] if note["promoted"] else None])
    active = grade["totals"]["all/active"]
    require(totals["checked"]==active["n"] and active["work"]==sum(work.values()) and
            totals["training"]==active["training"] and totals["paid"]==active["paid"],"bill")
    print("verified",dict(totals),"costs",work.most_common(9),flush=True)
    seal("audit56",dict(results=ref,code=[pin(HERE/f) for f in ("audit56.py","verify56.py")]+
        [pin(HERE.parent/"learning_when_to_look"/f) for f in ("divisors54.py","audit54.py")],
        totals=totals,groups=groups,work=work,witnesses=witnesses),mode)


if __name__=="__main__":
    audit(sys.argv[1])
