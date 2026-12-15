"""Recover an executable strategy from threshold relations. No clock completions in the planner.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
from collections import Counter
from itertools import product
import sys
from source58 import HERE,require,pin,seal
from graph58 import shortest
from depth58 import indices,construct
from scalar58 import oracle


def design(h,k,dates,limit):
    # Two plain periods with opposite pins on dates 0 and 1.
    # Each newly won ordered pair carries the latest viable question
    # and one continuation for each of its two possible outcomes.
    rel = [[1<<u for u in range(h+k)] for d in range(limit+1)]
    moves = {}
    work = Counter()
    for t in reversed(dates):
        a,b = t%h,h+t%k
        for d in range(limit,0,-1):
            left,right = rel[d-1][a],rel[d-1][b]
            reach = left|right
            work["layers"] += 1
            work["visits"] += reach.bit_count()
            for u in indices(reach):
                for v in indices(reach&~rel[d][u]):
                    moves[d,u,v] = t,a if left>>u&1 else b,a if left>>v&1 else b
                rel[d][u] |= reach
    roots = [(d,u,v) for d in range(1,limit+1)
             for u,v in product((0,h),(1,h+1)) if (d,u,v) in moves]
    work.update(rows=(h+k)*(limit+1),pairs=len(moves))
    return min(roots,default=None),moves,work


def replay(h,k,dates,limit):
    root,moves,work = design(h,k,dates,limit)
    require(root is not None,"no plan")
    pending = [(root,[(0,1),(1,-1)])]
    available = set(dates)
    bought = Counter()
    used = set()
    while pending:
        (d,u,v),events = pending.pop()
        a = oracle(events,h,1)
        b = oracle(events,k,1)
        if u==v:
            require((a is None)!=(b is None),"missing refutation")
            bought[len(events)-2] += 1
            continue
        require(a is not None and b is not None and d>0,"invalid partial branch")
        t,left,right = moves[d,u,v]
        require(t in available and t>events[-1][0],"chronology")
        used.add(t)
        pending.append(((d-1,u,left),events+[(t,-1)]))
        pending.append(((d-1,right,v),events+[(t,1)]))
    require(max(bought)==root[0],"policy depth")
    return dict(depth=root[0],first=moves[root][0],distinct=len(used),
                leaves=sum(bought.values()),histogram=sorted(bought.items()),work=work)


def compact():
    # Endpoints of the even edges have distinct residues on each side.
    # The inserted edge shares the current k-slot and the following
    # h-slot because the clocks differ by one. Trailing zero counts put
    # the larger splits earlier in time.
    h,k = 448,449
    pairs = 224
    dates = []
    for i in range(pairs):
        t = 9*h-2*i+i.bit_count()
        dates.append(t)
        if i+1<pairs:
            dates.append(t-k*((i+1)&-(i+1)).bit_length())
    require(len(dates)==len(set(dates))==447 and 1<min(dates)<=max(dates)<4063,"window")
    return h,k,sorted(dates)


def run(mode):
    rows = {}
    for name,(h,k,path),d in (("compact",compact(),9),("long",construct(10,"balanced"),10)):
        dates = sorted(path)
        history = [(0,1),(1,-1)]
        require(shortest(history,h,1,k,1,dates)==dates,"fixed optimum")
        record = replay(h,k,dates,d)
        require(record["depth"]==d and record["distinct"]==len(dates)
                and record["leaves"]==len(dates)+1 and len(dates).bit_length()==d,"accounting")
        # An additional opportunity to link the already opposing pins
        # gives a static and adaptive one-query solution.
        extra = k
        require(k%h==1 and extra not in dates,"shortcut")
        broad = sorted([*dates,extra])
        require(shortest(history,h,1,k,1,broad)==[extra] and
                replay(h,k,broad,1)["depth"]==1,"shortcut missed")
        rows[name] = dict(h=h,k=k,dates=dates,extra=extra,policy=record)
        print(name,h,k,len(dates),min(dates),max(dates),record,flush=True)
    seal("compact58",dict(rows=rows,code=[pin(HERE/f) for f in
          ("compact58.py","graph58.py","depth58.py","scalar58.py")]),mode)


if __name__=="__main__":
    run(sys.argv[1])
