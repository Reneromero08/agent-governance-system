"""Turn a verified policy into an equally priced test of the same solver.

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
from itertools import product
import numpy as np
from source67 import require,digest
from school67 import transform,observe,MAPS


def verify_map(p):
    checked = broken = 0
    for q in (4,6,7):
        for t,v,s,w in observe(q):
            pair = transform(p,q,t,v)
            require(pair==(s,w) and transform(p,q,*pair)==(t,v),"out of sample")
            checked += 1
    # Replacing the actual second gain with the base gain changes
    # its count by the first input bit. Witness this on real triples.
    for x,y in product(product((0,1),repeat=3),repeat=2):
        a,b = (u+v+2*w for u,v,w in (x,y))
        for h in (1,-1):
            old = h*(b+y[0]-a)%4
            new = h*(a-b)%4
            broken += transform(p,4,new,0)[0]!=old
    require(0<broken<128,"gain control")
    return dict(compositions=checked,gain_cases=128,broken=broken)


def swap(a,T,n,p):
    b = int(T[1,0])
    require(0<=b<n and a!=b,"different contact gain")
    out = T.copy()
    out[1,0] = a
    count = 1
    for t in range(4):
        old,_ = transform(p,4,t,0)
        root = int(T[1,old+1])
        out[1,t+1] = root
        queue = [root]
        while queue:
            x = queue.pop()
            if x<=0:
                continue
            count += 1
            for v in range(4):
                _,j = transform(p,4,t,v)
                child = int(T[x,j+1])
                out[x,v+1] = child
                queue.append(child)
    require(count==len(T)-1,"coverage")
    return b,out


def transport(job,a,T,p,original):
    b,U = swap(a,T,job.n,p)
    back,again = swap(b,U,job.n,p)
    require(a==back and np.array_equal(T,again),"inverse")
    result = job.check(b,U)
    require(result==original,"event cost drift")
    return b,dict(converted=digest(U.tolist()),nodes=len(T)-1,events=result)
