"""Post-freeze four-row grader. Exhaust the measured packet windows independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade243.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back
"""
from collections import defaultdict
from itertools import combinations, product
from common236 import overlap, feasible
from forecast241 import C,T
from read235 import reverse
from train243 import P, LINKS, message
from peel227 import need

I = tuple(range(4))
EDGES = tuple(combinations(I,2))
INDEX = {p:i for i,p in enumerate(P)}


def motion(a,b):
    """An edge connects two x reports competing for one identical packet."""
    p,q = P[a[0]],P[b[0]]
    need(a[1]==b[1],"Different pilot maps")
    return frozenset(tuple(sorted((i,q.index(j)))) for i,j in enumerate(p) if q[i]!=j)


def measured_masks():
    # Independent reference. Enumerate the encoder's entire equality table.
    # The learner's types, wave estimates and route never enter this screen.
    marks = {sum(1<<EDGES.index(e) for e in motion(a,b))
             for a,b in combinations(LINKS,2) if message(a)==message(b)}
    return [any(mask&mark==mark for mark in marks) for mask in range(1<<len(EDGES))]


def census(n,split,neighbors):
    """Enumerate every eligible quadruple. Build its six edge bits incrementally."""
    keep = measured_masks()
    adjacency = [[int((i,j) in neighbors) for j in range(n)] for i in range(n)]
    found = []
    counts = [0]*len(keep)
    for a in range(n-3):
        x = adjacency[a]
        for b in range(a+1,n-2):
            y = adjacency[b]
            for c in range(b+1,n-1):
                z = adjacency[c]
                fixed = x[b] | (x[c]<<1) | (y[c]<<3)
                for d in range(max(split,c+1),n):
                    mask = fixed | (x[d]<<2) | (y[d]<<4) | (z[d]<<5)
                    counts[mask] += 1
                    if keep[mask]:
                        found.append((a,b,c,d))
    return found,counts


def packed(data,t):
    """Erase the association. Every column is sorted separately."""
    ax,ay,x,y,z = data
    orders = [sorted(t,key=lambda i:sum(x[i])),sorted(t,key=lambda i:sum(y[i])),
              sorted(t,key=lambda i:z[i][0][1])]
    paired = sorted((ax[i],ay[i]) for i in t)
    columns = [[column[i] for i in order]
               for column,order in zip((x,y,z),orders,strict=True)]
    return (paired,*columns),orders


def assignment(js,ks):
    # js and ks give y and pilot positions for each x position.
    return INDEX[tuple(js)],INDEX[tuple(ks[js.index(j)] for j in I)]


def blind(columns):
    """Search distinct y, pilot and Alice rows with common sign in anonymous order."""
    paired,x,y,z = columns
    support = {}
    for sign in (1,-1):
        rows = [[] for _ in I]
        for l,(a,b) in enumerate(paired):
            if sign<0:
                a,b = reverse(a),reverse(b)
            for i in I:
                u = overlap(x[i],a)
                if u[0]>u[1]:
                    continue
                for j in I:
                    v = overlap(y[j],b)
                    if v[0]>v[1]:
                        continue
                    for k in I:
                        if feasible(u,v,z[k]):
                            rows[i].append((j,k,l,(1<<j)|(16<<k)|(256<<l)))

        def visit(i,used,js,ks,ls):
            if i==len(rows):
                support.setdefault(assignment(js,ks),(sign,ls))
                return
            for j,k,l,bits in rows[i]:
                if not bits&used:
                    visit(i+1,used|bits,js+(j,),ks+(k,),ls+(l,))

        if all(rows):
            visit(0,0,(),(),())
    return support


def hall(a,b,c,d):
    """Every subfamily of four rows must have sufficiently many neighbors."""
    return (a and b and c and d and a|b|c|d==15
            and all((i|j).bit_count()>=2 for i,j in combinations((a,b,c,d),2))
            and all((i|j|k).bit_count()>=3 for i,j,k in combinations((a,b,c,d),3)))


def reference(data,t):
    """Unsorted independent check via projection and a four-row marriage test."""
    ax,ay,x,y,z = [[col[i] for i in t] for col in data]
    out = set()
    for flip in (False,True):
        table = [[[0]*4 for _ in I] for _ in I]
        for i,j in product(I,repeat=2):
            for l in I:
                xl,xh = ax[l]
                yl,yh = ay[l]
                if flip:
                    xl,xh,yl,yh = -xh,-xl,-yh,-yl
                left,right = max(x[i][0],xl),min(x[i][1],xh)
                low,high = max(y[j][0],yl),min(y[j][1],yh)
                if left>right or low>high:
                    continue
                lo,hi = C*left+T*low,C*right+T*high
                for k,((s,r,v),) in enumerate(z):
                    if lo<=v and r<=hi:
                        table[i][j][k] |= 1<<l
        for ip,p in enumerate(P):
            a,b,c,d = [table[i][j] for i,j in enumerate(p)]
            if not (any(a) and any(b) and any(c) and any(d)):
                continue
            for iu,u in enumerate(P):
                if hall(a[u[p[0]]],b[u[p[1]]],c[u[p[2]]],d[u[p[3]]]):
                    out.add((ip,iu))
    return out


def ranked(link,t,orders):
    p,u = map(P.__getitem__,link)
    x,y,z = orders
    return (INDEX[tuple(y.index(t[p[t.index(i)]]) for i in x)],
            INDEX[tuple(z.index(t[u[t.index(j)]]) for j in y)])


def observe(data,t,model):
    columns,orders = packed(data,t)
    guessed = blind(columns)
    bins = defaultdict(list)
    for link in guessed:
        bins[model[link]].append(link)
    predicted = {tuple(sorted(p)) for members in bins.values() for p in combinations(members,2)}
    # Reveal the association only for scoring and the independent solver.
    legal = reference(data,t)
    need((0,0) in legal and {ranked(a,t,orders) for a in legal}==set(guessed),
         "Source and anonymous solvers disagree")
    witnesses = [p for p in combinations(sorted(legal),2) if message(p[0])==message(p[1])]
    need(predicted=={tuple(sorted(ranked(a,t,orders) for a in p)) for p in witnesses},
         "Recorder disagrees")
    return legal,witnesses
