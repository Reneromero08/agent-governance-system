"""Price the next question from both possible origins, without any source advice.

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
from random import Random
import numpy as np
from source67 import require,digest
from school67 import POLICIES

CAP = [1,1,1,4,16,64,214,744,2620,9360,33824]
SIZE = 12


def hist(matrix):
    n = matrix.shape[1]
    indices = matrix+4*np.arange(n)
    return np.bincount(indices.ravel(),minlength=4*n).reshape(n,4)


def rank(h,a,m,n,r):
    d = 3*r*h+(m-h)
    valid = ((m+d<=4**r)&(h<=CAP[r])).all(axis=1)
    valid[a::n] = False
    j = np.flatnonzero(valid)
    return j[np.lexsort((j,(h[j]**2).sum(axis=1),d[j].max(axis=1),
                         (d[j]**2).sum(axis=1)))].tolist()


def children(V,F,R,a,b,n,r):
    # V is the signed prediction relative to a. After reply y to b,
    # spent rows come either from one substitution (aligned at a),
    # or a bad reference (aligned at b and shifted back by y).
    best,top,sizes = [],[],[]
    for y in range(4):
        x = hist(V[V[:,b]==y])
        z = F+np.roll(R,y,axis=1)-2*x
        require((z>=0).all() and (z.sum(axis=1)==2*(len(V)-F[b,y])).all(),"spent")
        d = 3*r*x+z
        valid = ((F[b,y]+d<=4**r)&(x<=CAP[r])).all(axis=1)
        valid[a::n] = valid[b%n::n] = False
        sizes.append(int(valid.sum()))
        if sizes[-1]:
            best.append(int((d[valid]**2).sum(axis=1).min()))
            top.append(int(d[valid].max(axis=1).min()))
        else:
            best.append(10**15)
            top.append(10**15)
    return max(best),max(top),-min(sizes)


def exclude(old):
    tried = old["tried"]
    # Earlier attempts failed outright. Retry an interrupted choice
    # only if it could get more visits this time.
    if old["work"]["exhausted"] and len(tried)>1:
        return set(tried[:-1])
    return set(tried)


def openings(job,a,old):
    m,n,k = job.m,job.n,job.k
    V = (job.raw-job.raw[:,a,None])%4
    F = hist(V)
    ordered = rank(F,a,m,n,k-1)
    require(old["tried"]==ordered[:len(old["tried"])] and not old["work"]["ok"],"rank")
    left = [b for b in ordered if b not in exclude(old)]
    menu = left[:SIZE]
    features = []
    for b in menu:
        R = hist((V-V[:,b,None])%4)
        reverse = rank(R,b,m,n,k-1).index(a) if b<n else 2*n
        features.append((ordered.index(b),reverse,*children(V,F,R,a,b,n,k-2)))
    # Equal observations get equal rank, then use the original order.
    columns = []
    for col in zip(*features):
        lookup = {x:i for i,x in reversed(list(enumerate(sorted(col))))}
        columns.append([lookup[x] for x in col])
    ranks = list(zip(*columns))
    def sortby(rows,p):
        score = {b:sum(x*y for x,y in zip(p,row,strict=True)) for b,row in zip(menu,rows)}
        return tuple(sorted(menu,key=score.get)[:3])
    def shuffled(i):
        rng = Random(int(digest([V.tolist(),i]),16))
        return tuple(rng.sample(menu,min(3,len(menu))))
    orders = {i:sortby(ranks,p) for i,p in enumerate(POLICIES)}
    orders.update(base=tuple(b for b in menu if b<n)[:3],wide=tuple(left),
                  backward=tuple(reversed(menu[:3])))
    for i in range(4):
        orders["random"+str(i)] = shuffled(i)
    return orders,dict(pool=menu,legal=len(ordered),features=features,positions=ranks,
                       forward=2*n*m,reverse=len(menu)*2*n*m,joint=len(menu)*2*n*m,
                       reverse_tests=sum(b<n for b in menu)*2*n,child_tests=8*n*len(menu))


def overhead(stats,h):
    if h=="shuffled":
        return stats["forward"]+stats["reverse"]+stats["joint"]
    if isinstance(h,str):
        return stats["forward"]
    _,reverse,*future = POLICIES[h]
    if any(future):
        return stats["forward"]+stats["reverse"]+stats["joint"]
    return stats["forward"]+(stats["reverse"] if reverse else 0)
