"""Branch only on times that hit an unserved pair and test whole schedules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh whole265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from collections import Counter
from check265 import confirmed,extract,integer,Frame,SRC as BASE
from grade254 import load,check
from peel227 import lock,need,digest,encoded,mode,save
from double261 import N

SRC = BASE+("WHOLE265.md","whole265.py","check265.json")
CAP = 2000000


class StopSearch(Exception):
    pass


def number(x):
    return (x & -x).bit_length()-1


def families():
    t,d = load("pack265.json"),load("check265.json")
    f = Frame()
    A = integer(f)
    prev = digest(A.tobytes())
    q = dict(initial=extract(A,t),uniform=confirmed(A,t,d,"uniform"),active=confirmed(A,t,d))
    need(prev==digest(A.tobytes()),"Tape")
    return q


def integer_problem(groups):
    # Remove any constraint already implied by a contained one.
    rows,points = [],[]
    for sites in sorted(groups,key=lambda v:(len(v),v)):
        bits = sum(1<<j for j in sites)
        need(bits.bit_count()==len(sites)>0,"Ordered set")
        if not any(bits&r==r for r in rows):
            rows.append(bits)
            points.append(sites)
    cols = [0]*N
    for i,g in enumerate(points):
        for j in g:
            cols[j] |= 1<<i
    disjoint = [sum(1<<i for i,r in enumerate(rows) if not r&b) for b in rows]
    return rows,points,cols,disjoint


def solve(data,depth,cap=CAP):
    rows,points,cols,disjoint = data
    cache = [set() for _ in range(depth+1)]
    hit = Counter()
    state = 0
    def descend(res,budget):
        nonlocal state
        if not res:
            return ()
        if budget==1:
            # Last step needs only the intersection, no branching.
            hit["last"] += 1
            first = number(res)
            x = rows[first]
            s = res&(res-1)
            while x and s:
                x &= rows[number(s)]
                s &= s-1
            return (number(x),) if x else None
        if res in cache[budget]:
            hit["reuse"] += 1
            return None
        if state>=cap:
            raise StopSearch
        state += 1
        cache[budget].add(res)
        pivot = number(res)
        # Greedy disjoint packing. This is only a prune.
        s = res
        for _ in range(budget):
            if not s:
                break
            s &= disjoint[number(s)]
        if s:
            hit["disjoint"] += 1
            return None
        kids = {}
        for j in points[pivot]:
            bits = cols[j]&res
            kids.setdefault(bits,j)
        if budget==2:
            # The expensive case. If intersecting some remaining
            # masks yields the empty set, any first choice that
            # misses all of those masks can be discarded together.
            left = rows[pivot]
            for bits in sorted(kids,key=lambda u:-u.bit_count()):
                j = kids[bits]
                if not ((left>>j)&1):
                    continue
                cover,rest,required = (1<<N)-1,res^bits,0
                hit["last"] += 1
                while cover and rest:
                    b = rows[number(rest)]
                    required |= b
                    cover &= b
                    rest &= rest-1
                if cover:
                    return (j,number(cover))
                left &= required
                if not left:
                    break
            return None
        for bits in sorted(kids,key=lambda u:-u.bit_count()):
            sub = descend(res^bits,budget-1)
            if sub is not None:
                return (kids[bits],)+sub
        return None
    try:
        ans = descend((1<<len(rows))-1,depth)
        status = "yes" if ans is not None else "no"
    except StopSearch:
        ans,status = None,"capped"
    return dict(depth=depth,status=status,answer=ans,visits=state,stats=hit)


def study(groups,first=6,last=9,cap=CAP):
    data = integer_problem(groups)
    tests = []
    floor = first
    for depth in range(first,last+1):
        t = solve(data,depth,cap)
        print(depth,t,flush=True)
        tests.append(t)
        if t["answer"] is not None:
            H = set(t["answer"])
            need(len(H)==len(t["answer"])<=depth and all(not H.isdisjoint(G) for G in groups),
                 "Positive proof")
        if t["status"]!="no":
            break
        floor = depth+1
    return dict(groups=len(groups),reduced=len(data[0]),floor=floor,
                answer=tests[-1]["answer"],trials=tests)


def run():
    results = {}
    for name,groups in families().items():
        print("Family",name,flush=True)
        results[name] = study(groups)
    return dict(arms=results,cap=CAP)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("whole265.json",encoded(dict(inputs=src,**run())),write)
