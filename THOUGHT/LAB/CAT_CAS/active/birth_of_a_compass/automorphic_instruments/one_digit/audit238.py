"""Recount a 497-bit message alphabet and round-trip the earlier streams.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from collections import Counter
from itertools import permutations,combinations,product
from math import prod

import numpy as np

from bound235 import load,pins
from codec238 import Codec
from rank237 import ARMS,update
from read237 import reports
from peel227 import encoded,save,need,mode

SRC = ("audit238.py","capacity238.py","capacity238.json","codec238.py","rank237.py",
       "read237.py","stream237.json","read237.json","bound236.json","bound235.py",
       "peel227.py")


def terms():
    # Rediscover all polynomial coefficients without the scalar formula.
    # Restrict the six matching boxes to the fixed points of each permutation.
    expr = Counter()
    perms = tuple(permutations(range(3)))
    for g in perms:
        cycles = {min(i,g[i],g[g[i]]) for i in range(3)}
        for n in range(1,7):
            for family in combinations(perms,n):
                sets = {c:0 for c in cycles}
                for sigma in family:
                    for i,j in enumerate(sigma):
                        sets[min(i,g[i],g[g[i]])] |= 1<<j
                expr[tuple(sorted(sets.values()))] += (-1)**(n+1)
    return {m:k for m,k in expr.items() if k}


def check_grid(d):
    n,t,p,q = (d[k] for k in ("n","unit","p","q"))
    need(n==256 and t==10**12,"Wrong scale")
    ex,ey = d["errors"]
    m,r = 4*(t+p)+ex,4*(t+q)+ey
    u,v = d["widths"]
    need(d["limits"]==[m,r] and (u-1)*n<=2*m<u*n and (v-1)*n<=2*r<v*n,"Cover")
    inner = np.zeros((n,n),np.int64)
    ends = []
    for i in range(n):
        a = i*u-m
        safe = []
        for j in range(n):
            b = j*v-r
            # Inverse transform on all four corners using Python integers.
            corners = [(y-x,q*x+p*y) for x,y in
                       product((a-ex,a+u-1+ex),(b-ey,b+v-1+ey))]
            xx,yy = zip(*corners)
            z = 4*(p+q)
            if max(map(abs,xx))<=z and max(map(abs,yy))<=t*z:
                inner[i,n-1-j] = 1
            if min(xx)<=z and max(xx)>=-z and min(yy)<=z*t and max(yy)>=-z*t:
                safe.append(j)
        need(safe==list(range(min(safe),max(safe)+1)),"Noninterval")
        ends.append((safe[0],safe[-1]))
    # Count by the middle member. Its two sides are independent.
    x,y = d["steps"]
    for s,w,e in zip((x,y),(u,v),(ex,ey)):
        need((s-2)*w+1<2*e<=(s-1)*w+1,"Step")
    left = inner.cumsum(0).cumsum(1)
    right = inner[::-1,::-1].cumsum(0).cumsum(1)[::-1,::-1]
    lo = sum(int(left[i-x,j-y])*int(right[i+x,j+y])
             for i,j in zip(*np.nonzero(inner))
             if x<=i<n-x and y<=j<n-y)
    # Projected outer sets are intervals. Vectorize intersections by endpoints.
    lb,ub = np.array(ends,dtype=np.int64).T
    coeff = terms()
    total = 0
    for i in range(n):
        j,k = np.triu_indices(n-i)
        idx = (i,j+i,k+i)
        widths = {}
        for s in range(1,8):
            select = [idx[b] for b in range(3) if s>>b&1]
            a,h = lb[select[0]],ub[select[0]]
            for r in select[1:]:
                a,h = np.maximum(a,lb[r]),np.minimum(h,ub[r])
            widths[s] = np.maximum(0,h-a+1)
        # Even 6*63*n^3 per triple and n^2 triples fit signed 64 bits.
        counts = sum(w*prod(widths[z] for z in m) for m,w in coeff.items())
        need(np.all(counts>=0) and np.all(counts%6==0),"Orbit count")
        total += int(counts.sum())//6
    need([lo,total]==d["cells"],"Independent count")
    return len(coeff)


def roundtrip(d):
    codec = Codec()
    need(codec.stop+1==d["upper"] and codec.stop.bit_length()==497,"Capacity")
    ds = [load("bound236.json")["options"][j] for j in ARMS]
    runs = load("stream237.json")["samples"]
    stats = {}
    for k,group in runs.items():
        n = 0
        for row in group:
            state = (None,None)
            code = None
            for reading in zip(*reports(ds,row[3]),strict=True):
                state = tuple(update(a,b) for a,b in zip(state,reading,strict=True))
                code = codec.advance(code,reading)
                need(code.bit_length()<=497 and codec.unpack(code)==state,"History")
                n += 1
        stats[k] = n
    need(codec.unpack(codec.stop) is None,"Impossible")
    for index in (0,1,codec.stop//codec.block//2,codec.stop//codec.block-1):
        need(codec.index(*codec.inverse(index))==index,"Cell ranking")
    return stats


def run(write):
    d = load("capacity238.json")
    m = check_grid(d)
    print("Count verified",d["cells"],m,flush=True)
    stats = roundtrip(d)
    obj = dict(inputs=pins(*SRC),visits=stats,terms=m,cells=d["cells"],bits=d["bits"])
    save("audit238.json",encoded(obj),write)
    print(stats)


if __name__=="__main__":
    run(mode())
