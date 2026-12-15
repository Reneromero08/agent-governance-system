"""Post-grade exposure to one more edit. Generate a distinct rival for each missing class.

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
from run56 import worlds,FIRST,restore,READER,DOUBLE,THREE,CROSS,LONG
from sixteenth56 import load
from verify56 import price


def expose(signs,forecast,d,p,spec):
    future = range(WINDOW,WINDOW+HORIZON)
    candidates = []
    for m,cap in spec:
        if d*m>639:
            continue
        partial = price(signs,d,p,m)
        if partial is None or partial[0]>cap:
            continue
        seen = {t%(d*m) for t,x in signs}
        exposed = sorted({t%(d*m) for t in future}-seen)
        # Fill the normalized classes at minimum cost, then give
        # each unknown class its own adversarial intervention.
        cost,rows = partial
        proposed = {}
        for j,row in rows.items():
            majority = 1 if sum(row.values())>=0 else -1
            for u in range(j,m*d,d):
                proposed[u] = row.get(u,majority)
        def value(t,slot=-1):
            return proposed.get(t%(m*d),1)*p**(t//d%2)*(-1 if t%(m*d)==slot else 1)
        require([value(t) for t in future]==forecast and all(value(t)==x for t,x in signs),
                "not forced")
        if exposed:
            require(cost==cap,"free edit")
            for u in exposed:
                require(u not in seen and any(value(t,u)!=x for t,x in zip(future,forecast,strict=True)),
                        "no rival")
        candidates.append([m,cap,cost,exposed])
    return candidates


def run(mode):
    spec,_,_,_,rules,_,feature,learner,params,key = load()
    bags,tags = restore()
    grade,ref = fetch("results56")
    require(tags==grade["sources"] and key==READER,"archive")
    summary = defaultdict(Counter)
    records = []
    for i,bag in enumerate(bags):
        schedules = dict(worlds(FIRST+10*i))
        for name,entry in bag.items():
            note = entry["notes"]["active"]
            forecast = entry["rows"]["active"][0]
            if not forecast or not note["extended"]:
                continue
            signs = inspect(entry,feature,learner,rules,params)
            _,d,p,_,_ = note["promoted"][-1]
            predicted = forecast[1][1:]
            rivals = expose(signs,predicted,d,p,spec)
            require(len(rivals)==note["live"],"shared periods")
            # Only now score each generated family against the real continuation.
            target = [2*y-1 for y in schedules[name][LONG:]]
            extended = signs+list(enumerate(target,WINDOW))
            possible = False
            exact = False
            witness = None
            for m,cap,k,slots in rivals:
                total = price(extended,d,p,m)
                if total is not None and total[0]<=cap+1:
                    possible = True
                diffs = {t%(d*m) for t,(x,y) in enumerate(zip(predicted,target,strict=True),WINDOW) if x!=y}
                if len(diffs)==1 and diffs.issubset(slots):
                    u = next(iter(diffs))
                    if all((t%(d*m)==u)==(x!=y) for t,(x,y) in enumerate(zip(predicted,target,strict=True),WINDOW)):
                        exact = True
                        witness = m,u
            status = "right" if predicted==target else "wrong"
            bound = max(len(r[3]) for r in rivals)
            # Under a fixed period these rivals differ in disjoint time
            # classes. A separating sign in each class is necessary.
            for scope in ("all",name):
                summary[scope+"/"+status].update(n=1,exposed=int(bound>0),bound=bound,
                                                  exact=int(exact),possible=int(possible))
            records.append([i,name,status,d,p,bound,witness,rivals])
    print({k:dict(v) for k,v in summary.items() if k.split("/")[0] in ("all",DOUBLE[1],THREE[1],CROSS[1])})
    seal("exposure56",dict(results=ref,code=[pin(HERE/f) for f in ("exposure56.py","verify56.py")],
                          summary=summary,records=records),mode)


if __name__=="__main__":
    run(sys.argv[1])
