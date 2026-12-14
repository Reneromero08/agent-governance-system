"""Check hidden wirings, every monotone certificate and the limit of negative evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit246.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover influential assumptions from anonymous intervention results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import Counter
from itertools import combinations,permutations
from statistics import median
from functools import lru_cache

from blind246 import discover
from bound235 import pins
from grade246 import saved
from learn246 import lessons,answers,panels,FILE
from peel227 import digest,encoded,mode,save,need

AUDIT = "audit246.json"


def signature(row):
    return tuple(not r for r in row)


def lift(raw,places):
    return sum(1<<k for i,k in enumerate(places) if k>=0 and raw>>i&1)


def route(s,places):
    a,b,c = places
    return int(a>=0 and s>>a&1)+2*int(b>=0 and s>>b&1)+4*int(c>=0 and s>>c&1)


def boundary(row,size,places):
    # Enumerate the physical truth table. All inactive positions must
    # be absent from minimal successes and present in maximal failures.
    universe = (1<<size)-1
    free = universe^lift(7,places)
    win = {lift(s,places) for s in range(8) if row[route(lift(s,places),places)]}
    loss = {lift(s,places) for s in range(8)}-win
    lower = sorted(w for w in win if not any(w!=v and w&v==v for v in win))
    upper = sorted(w|free for w in loss if not any(w!=v and w&v==w for v in loss))
    need(not any(a&b==a for a in lower for b in upper),"Nonmonotone calibration")
    return [lower,upper]


def validate(rows,size,places,result,deep=False):
    expected = {r:boundary(r,size,places) for r in set(rows)}
    relevant = sorted({k for a,_ in expected.values() for s in a for k in range(size) if s>>k&1})
    need(result["actions"]==relevant,"Wrong functional support")
    need(result["frontier"]==[expected[r] for r in rows],"Wrong frontier")
    if not deep:
        return
    seen = {(i,0):r[0] for i,r in enumerate(rows)}
    for i,s,y in result["trace"]:
        need((i,s) not in seen and y==rows[i][route(s,places)],"Unpaid or repeated probe")
        seen[i,s] = bool(y)
    necessary = set()
    for i,(lo,hi) in enumerate(result["frontier"]):
        necessary.update((i,s) for s in lo+hi if s)
    need(necessary<=set(seen) and len(necessary)==result["certificate"],"Certificate mismatch")
    for w in result["witnesses"]:
        i,a,b = w["row"],w["off"],w["on"]
        need((b^a)==1<<w["action"] and a<b and not rows[i][route(a,places)]
             and rows[i][route(b,places)],"Invalid pivot")
    # All controls, including each read-only replica. Equal truth tables
    # share one exhaustive check after checking all row boundaries above.
    for r,(low,high) in expected.items():
        for s in range(1<<size):
            yes = any(s&x==x for x in low)
            no = any(s&x==s for x in high)
            need(yes!=no and yes==r[route(s,places)],"Uncertified setting")


def fixed(rows,size,places):
    return discover(size,[r[0] for r in rows],lambda i,s:rows[i][route(s,places)])


def spread(xs):
    return [min(xs),median(xs),max(xs)] if xs else []


def sweep(rows,size):
    summary = {}
    for m in range(4):
        questions,first,active = [],[],Counter()
        for subset in combinations(range(3),m):
            for wiring in permutations(range(size),m):
                mapping = dict(zip(subset,wiring))
                places = tuple(mapping.get(i,-1) for i in range(3))
                outcome = fixed(rows,size,places)
                validate(rows,size,places,outcome)
                active[len(outcome["actions"])] += 1
                questions.append(len(outcome["trace"]))
                first.append(max((w["at"] for w in outcome["witnesses"]),default=0))
        summary[m] = dict(cases=len(questions),visible=dict(active),completion=spread(questions),
                          last_witness=spread(first))
    return summary


def negatives(runs,table):
    # The same real panel admits a knob whose writes are unobservable.
    # In a nonmonotone world, even an unasked combination can matter.
    d = runs["full7"]
    row = d["baseline"].index(True)
    need(all(i!=row for i,_,_ in d["trace"]),"Asked a clear row")
    hidden = [v[:] for v in table]
    hidden[row][1] = False
    # Quiescent variant affects a private register only. Observational
    # equivalence cannot prove that a silent button is mechanically locked.
    duplicate = discover(7,d["baseline"],lambda i,s:hidden[i][s])
    need(duplicate["trace"]==d["trace"] and duplicate["frontier"]==d["frontier"],
         "Counterexample reached")
    return dict(row=row,flipped_setting=1,baseline=True,alternate=False,identical_trace=True)


def audit():
    learned = saved()
    seed,edges,_,_ = lessons()
    raw = answers(seed,edges)
    need(learned["answers"]==digest(encoded(raw)),"Changed oracle")
    groups = panels(raw)
    need(groups==learned["cases"],"Split changed")
    runs = learned["sessions"]
    result = {}
    for g,ids in groups.items():
        rows = [signature(raw[i]) for i in ids]
        for n in (7,14):
            tag = g+str(n)
            d = runs[tag]
            placement = tuple(d["layout"].index(k) for k in (4,5,6))
            validate(rows,n,placement,d,True)
            replay = fixed(rows,n,placement)
            need(all(replay[k]==d[k] for k in replay),"Isolated reader diverged")
            one = [j for j in range(n) if any(not r[0] and r[route(1<<j,placement)] for r in rows)]
            ambiguous = sum(not r[0] for r in rows)
            sweep_result = sweep(rows,n)
            result[tag] = dict(sweep=sweep_result,singletons=one,single_cost=ambiguous*n,
                               brute=ambiguous*((1<<n)-1),coverage=len(rows)*(1<<n))
            print(tag,one,"placements",sweep_result[3],"locks",
                  [sweep_result[m]["visible"] for m in range(3)],flush=True)
    full = runs["full7"]
    placement = tuple(full["layout"].index(k) for k in (4,5,6))
    expanded = [[not raw[i][route(s,placement)] for s in range(128)] for i in groups["full"]]
    return dict(inputs=pins(FILE,"audit246.py","blind246.py","grade246.py"),
                sessions=result,limit=negatives(runs,expanded))


if __name__=="__main__":
    write = mode()
    save(AUDIT,encoded(audit()),write)
