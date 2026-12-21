"""Check graph bounds by Hall deficiency and test simultaneous edge witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit285.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 attribute a second component with unresolved wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: binary decision on signed synthetic coefficient paths
"""
from collections import Counter
from functools import cache
from itertools import combinations, permutations
from math import isqrt
from pathlib import Path
import json

from shared285 import events
from bound285 import START,END,archive,capacities,Q,S,TOL,check,pin,save


@cache
def hall(g):
    # Number of possible matches from maximum Hall deficiency.
    sets = [0]
    for mask in g:
        sets += [v|mask for v in sets]
    return len(g)-max(k.bit_count()-v.bit_count() for k,v in enumerate(sets))


def graph_audit():
    total = 0
    for path in ("bound285.json","shared285.json","score285.json"):
        d = json.loads(Path(path).read_bytes())
        check(all(pin(k)==v for k,v in d["inputs"].items()),"inputs")
        for m,graphs in d.get("graphs",{}).items():
            m = int(m)
            for rows in graphs:
                g = tuple(rows)
                n = len(g)
                stat = capacities(g,m)
                check(hall(g)==stat["raw"],"Hall")
                for paired in (False,True):
                    # Give every corrupt endpoint every possible edge.
                    v = max(hall(tuple((1<<m)-1 if paired and j==k else r|1<<k
                                       for j,r in enumerate(g))) for k in range(m))
                    check(v==stat["paired" if paired else "monitor"],"fault")
                total += 1
    return total


def candidates(a,b,paired):
    # One spoiled monitor can create one match. A spoiled row and column
    # can create two, but their label must be absent from all healthy edges.
    need = 4 if paired else 5
    seen = set()
    for w,g in events(a,b):
        edges = [(i,j) for i,row in enumerate(g) for j in range(7) if row>>j&1]
        for sub in combinations(edges,need):
            r,c = map(set,zip(*sub))
            if min(len(r),len(c))<need or (paired and len(r|c)==7):
                continue
            seen.add(sub)
    return sorted(seen)


def restrict(a,b,edges):
    # Independently intersect all share inequalities for the selected edges.
    left,right = START,END
    for i,j in edges:
        lo,hi = a[i]
        if i==j:
            gap = max(0,lo-b[i][1],b[i][0]-hi)
            if gap:
                right = min(right,Q(TOL,gap))
        else:
            for c,d in ((b[i][0]-lo,a[j][1]+TOL-lo),
                        (hi-b[i][1],hi+TOL-a[j][0])):
                if c>0:
                    right = min(right,Q(d,c))
                elif c<0:
                    left = max(left,Q(d,c))
                else:
                    check(d>=0,"impossible edge")
    check(left<=right,"empty range")
    return left,right


def mul(x,y):
    corners = [a*b for a in x for b in y]
    return min(corners)//S,-((-max(corners))//S)


def contract(a,b,edges,wl,wh,law):
    # All boxes in integer ticks. Outward floor and ceiling preserve every
    # solution. Intersect forward along directed paths, never fit a wave.
    z = list(a)
    for _ in range(8):
        old = z.copy()
        if law:
            # x^2 = 1+y,  coefficient 5 = x*coefficient 4.
            radius = isqrt((S+z[1][1])*S)+1
            x = max(z[0][0],-radius),min(z[0][1],radius)
            if x[0]>x[1]:
                return True
            z[0] = x
            for i,j,k in ((0,4,5),(1,2,6)):
                l,h = mul(z[i],z[j])
                z[k] = max(l,z[k][0]),min(h,z[k][1])
                if z[k][0]>z[k][1]:
                    return True
        for i,j in edges:
            lo,hi = z[i]
            l,h = b[i]
            lower = lo+min(wl*(l-lo),wh*(l-lo))//S-TOL
            upper = hi-(-max(wl*(h-hi),wh*(h-hi))//S)+TOL
            z[j] = max(z[j][0],lower),min(z[j][1],upper)
            if z[j][0]>z[j][1]:
                return True
        if z==old:
            break
    return False


def exclude(a,b,edges,law):
    l,h = restrict(a,b,edges)
    stack = [(int(l*S),-((-h*S)//1),0)]
    leaves = 0
    while stack:
        lo,hi,level = stack.pop()
        if contract(a,b,edges,lo,hi,law):
            leaves += 1
        elif level==12:
            return False,leaves
        else:
            mid = (lo+hi)//2
            stack.extend(((lo,mid,level+1),(mid,hi,level+1)))
    return True,leaves


def run():
    total = graph_audit()
    bank,_ = archive()
    out = {}
    d = json.loads(Path("shared285.json").read_bytes())
    for mode in ("monitor","paired"):
        lines = []
        for i,j,_ in d["unresolved"]["7x7_range_"+mode]:
            a,b = bank[i],bank[j]
            sets = candidates(a,b,mode=="paired")
            check(sets,"candidate")
            reports = []
            for edges in sets:
                lo,hi = restrict(a,b,edges)
                base = exclude(a,b,edges,False)
                full = exclude(a,b,edges,True)
                reports.append(dict(edges=edges,range=[str(lo),str(hi)],shared=base,arithmetic=full))
            print(mode,i,j,len(sets),sum(t["shared"][0] for t in reports),
                  sum(t["arithmetic"][0] for t in reports))
            lines.append(dict(pair=[i,j],tests=reports))
        out[mode] = lines
    # Beyond this archive, 50% injection can be invisible to anonymous
    # paths even with no faults. Upstream mix and source differ by a swap.
    a = (1,3,5,6,7,8,9)
    b = (5,-1,5,6,7,8,9)
    mix = tuple((x+y)//2 for x,y in zip(a,b,strict=True))
    check(mix!=a and sorted(mix)==sorted(a),"counterexample")
    out["outside"] = [a,b,mix]
    out["graphs_checked"] = total
    out["inputs"] = {s:pin(s) for s in ("audit285.py","score285.json","shared285.json","bound285.json")}
    return out


if __name__=="__main__":
    data = run()
    print(data["graphs_checked"])
    save("audit285.json",data)
