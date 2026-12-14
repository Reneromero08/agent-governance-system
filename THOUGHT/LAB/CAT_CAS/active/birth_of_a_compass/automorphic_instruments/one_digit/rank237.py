"""Stream sorted rank endpoints and encode the two-slope support exactly.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rank237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

from math import comb,prod
from peel227 import need

T = 10**12
ARMS = (1,7)
VISITS = 32
N = 3


def update(history,row):
    # The caller can discard this row immediately after the update.
    v = tuple(sorted(row))
    need(len(v)>0 and all(type(x) is int for x in v),"Report")
    if history is None:
        return v,v
    low,high = history
    return (tuple(min(a,b) for a,b in zip(low,v,strict=True)),
            tuple(max(a,b) for a,b in zip(high,v,strict=True)))


def summary(rows):
    state = None
    for row in rows:
        state = update(state,row)
    need(state is not None,"Empty stream")
    return state


def bounds(d):
    e = d["cap"]
    m = 4*(T+abs(d["c"]))+e
    return m,e


def block(d,n=N):
    m,e = bounds(d)
    return comb(2*m+n,n)*(2*e+1)**n


def rank(values,m):
    # A weakly increasing vector shifted by its index is a subset.
    need(tuple(sorted(values))==tuple(values) and -m<=values[0]<=values[-1]<=m,"Outside grid")
    return sum(comb(x+m+i,i+1) for i,x in enumerate(values))


def unrank(v,m,n):
    need(0<=v<comb(2*m+n,n),"Bad subset")
    top = 2*m+n
    ans = []
    for i in range(n,0,-1):
        l,r = i-1,top
        while l+1<r:
            h = (l+r)//2
            if comb(h,i)<=v:
                l = h
            else:
                r = h
        v -= comb(l,i)
        top = l
        ans.append(l-i+1-m)
    need(v==0,"Unrank")
    return tuple(reversed(ans))


def pack(ds,states,n=N):
    # One reserved sentinel for a coordinate contradiction. No extra bit needed.
    out = 0
    for d,(lo,hi) in zip(ds,states,strict=True):
        m,e = bounds(d)
        need(len(lo)==len(hi)==n and tuple(sorted(hi))==tuple(hi),"Shape")
        if lo[0]<-m or hi[-1]>m or any(y-x>2*e for x,y in zip(lo,hi)):
            return prod(block(u,n) for u in ds)
        v = rank(lo,m)
        for x,y in zip(lo,hi):
            need(x<=y,"Reversed")
            v = v*(2*e+1)+y-x
        out = out*block(d,n)+v
    return out


def unpack(ds,code,n=N):
    stop = prod(block(d,n) for d in ds)
    need(0<=code<=stop,"Bad code")
    if code==stop:
        return None
    out = []
    for d in reversed(ds):
        m,e = bounds(d)
        code,v = divmod(code,block(d,n))
        widths = []
        for _ in range(n):
            v,r = divmod(v,2*e+1)
            widths.append(r)
        lo = unrank(v,m,n)
        hi = tuple(x+w for x,w in zip(lo,reversed(widths),strict=True))
        need(hi[-1]<=m and tuple(sorted(hi))==hi,"Unused code")
        out.append((lo,hi))
    return tuple(reversed(out))


def advance(ds,code,columns,n=N):
    state = unpack(ds,code,n)
    if state is None:
        return code
    return pack(ds,[update(h,r) for h,r in zip(state,columns,strict=True)],n)


def cover(rows):
    # Exact least number of original reports attaining every rank endpoint.
    # Also the best two visits by number of endpoints, with earliest tie break.
    u,v = summary(rows)
    k = 2*len(u)
    masks = []
    best = {0:()}
    for i,row in enumerate(rows):
        w = tuple(sorted(row))
        mask = sum(1<<j for j,(a,b) in enumerate(zip(u+v,w+w,strict=True)) if a==b)
        masks.append(mask)
        for bits,old in list(best.items()):
            z = bits|mask
            if z not in best or len(best[z])>len(old)+1:
                best[z] = old+(i,)
    pair = max(((i,j) for i in range(len(rows)) for j in range(i+1,len(rows))),
               key=lambda p:(masks[p[0]]|masks[p[1]]).bit_count())
    return best[(1<<k)-1],pair
