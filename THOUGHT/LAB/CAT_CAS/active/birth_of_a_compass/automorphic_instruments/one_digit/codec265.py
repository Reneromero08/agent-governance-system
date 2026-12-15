"""Recover certified prices from active equations with no saved weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh decode265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from math import comb
from flint import arb,arb_mat
from angle264 import Family,objective,verify,TARGET
from prices264 import D
from pick264 import take
from peel227 import need


def width(n,k):
    need(0<=k<=n,"Subset")
    return (comb(n,k)-1).bit_length()


def subset(read,n,k):
    b = width(n,k)
    x = read(b) if b else 0
    need(x<comb(n,k),"Rank out of bounds")
    out = []
    for i in range(n):
        if not k:
            break
        m = comb(n-i-1,k-1)
        if x<m:
            out.append(i)
            k -= 1
        else:
            x -= m
    need(k==x==0,"Unranking")
    return out


def solve(m,ids,c,sites,coords):
    x = [ids[j] for j in sites]
    need(len(x)==len(coords)+1,"Not square")
    a = arb_mat([[m.bank[j][i] for j in x] for i in coords]+[[1]*len(x)])
    b = arb_mat([[c[i]] for i in coords]+[[0]])
    v = a.solve(b)
    w = [0]*len(ids)
    for r,j in enumerate(sites):
        t = (v[r,0]*D+arb(1)/2).floor().unique_fmpz()
        need(t is not None,"Uncertain rounding")
        w[j] = int(t)
    w[max(range(len(w)),key=lambda j:abs(w[j]))] -= sum(w)
    return w


def receive(time,proof):
    need(set(time+proof)<={"0","1"},"Binary protocol")
    t,p = take(time),take(proof)
    ids = [t(14) for _ in range(t(9))]
    t()
    n = len(ids)
    need(ids and sorted(set(ids))==ids and ids[-1]<10240,"Schedule")
    angles = [p(8) for _ in range(p(4))]
    m = Family()
    m.extend(ids)
    rows,shapes = [],[]
    for c in m.targets+[objective(m.f,k) for k in angles]:
        if p(1):
            k = p(7)
            need(1<=k<=n,"Empty or overfull basis")
            w = solve(m,ids,c,subset(p,n,k),subset(p,139,k-1))
            shapes.append(k)
        else:
            bits = [p(1) for _ in ids]
            w = [p(40,True) if b else 0 for b in bits]
            shapes.append(None)
        rows.append(w)
    p()
    note,lines = verify(m,ids,rows[:5],list(zip(angles,rows[5:],strict=True)))
    need(note["upper"]+2<=TARGET,"Price insufficient")
    return m.f,ids,rows,dict(verified=note,strips=lines,systems=shapes)
