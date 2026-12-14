"""Bound the number of distinct future feasibility records and rank the central window.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh count237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

from itertools import combinations_with_replacement,product
from math import comb,prod
from bound235 import load,pins
from rank237 import T,ARMS,N,block,bounds
from peel227 import save,mode,need,encoded

MOVES = ((1,0),(0,1),(1,1))


def size(d,n):
    # Two weak rows, a_i <= b_i, entries from 0 to d inclusive.
    return comb(d+n,n)*comb(d+n+1,n)//(n+1)


def completions(m,a,b):
    # Reverse the suffix and swap rows. The first row must always lead.
    if not 0<=a<=b<=m:
        return 0
    return comb(m,b)*comb(m,a)-(comb(m,b+1)*comb(m,a-1) if a else 0)


def pack_window(rows,d):
    a,b = rows
    n = len(a)
    need(len(b)==n and n>0 and all(0<=x<=y<=d for x,y in zip(a,b))
         and list(a)==sorted(a) and list(b)==sorted(b),"Tableau")
    x,y = [{v+i for i,v in enumerate(row)} for row in rows]
    m = n+d
    u,v = n,n
    pos = 0
    value = 0
    for i in sorted(x|y):
        value += completions(m-pos,u,v)-completions(m-i,u,v)
        code = (int(i in x),int(i in y))
        for j,k in MOVES:
            if (j,k)==code:
                break
            value += completions(m-i-1,u-j,v-k)
        u,v = u-code[0],v-code[1]
        pos = i+1
    need(u==v==0 and value<size(d,n),"Code")
    return value


def unpack_window(value,d,n):
    need(0<=value<size(d,n),"Rank")
    m,pos = n+d,0
    a,b = [],[]
    while len(b)<n:
        u,v = n-len(a),n-len(b)
        total = completions(m-pos,u,v)
        i,stop = pos,m
        while i+1<stop:
            h = (i+stop)//2
            if value<total-completions(m-h,u,v):
                stop = h
            else:
                i = h
        value -= total-completions(m-i,u,v)
        for j,k in MOVES:
            r = completions(m-i-1,u-j,v-k)
            if value<r:
                if j:
                    a.append(i-len(a))
                if k:
                    b.append(i-len(b))
                pos = i+1
                break
            value -= r
        else:
            raise ValueError("Undecodable")
    need(value==0 and len(a)==n,"Residue")
    return a,b


def small(n,e):
    # Exhaust every pair of bounded reports, then distinguish by concrete
    # one-report extensions. Enumerate the possible new endpoint vectors.
    d = 2*e
    rows = list(combinations_with_replacement(range(d+1),n))
    seen = set()
    for a,b in product(rows,repeat=2):
        lo,hi = [tuple(f(x,y) for x,y in zip(a,b)) for f in (min,max)]
        index = pack_window((lo,hi),d)
        need(unpack_window(index,d,n)==(list(lo),list(hi)),"Small round trip")
        witnesses = tuple(x-d for x in hi),tuple(y+d for y in lo)
        seen.add((index,witnesses))
    need(len(seen)==len({v for v,w in seen})==len({w for v,w in seen})==size(d,n),"Small counts")
    return [n,e,len(seen)]


def run(write):
    ds = [load("bound236.json")["options"][j] for j in ARMS]
    lower,upper,narrow = [],[],[]
    limits = [2*T,66*T]
    p,q = [d["c"] for d in ds]
    need(p<0<q and sum(limits)<=4*(q-p) and
         q*limits[0]-p*limits[1]<=4*T*(q-p),"Independent projection rectangle")
    for d,L in zip(ds,limits,strict=True):
        m,e = bounds(d)
        need(2*e<=L and L+e<=m,"Future grid")
        lower.append(comb(2*L-2*N*e+N,N)*(2*e+1)**N)
        upper.append(block(d))
        count = size(2*e,N)
        need(count==completions(2*e+N,N,N),"Formula")
        for value in (0,1,count//3,count//2,count-2,count-1):
            need(pack_window(unpack_window(value,2*e,N),2*e)==value,"Large round trip")
        narrow.append(count)
    tests = [small(n,e) for n in (1,2,3,4) for e in (1,2,3)]
    bits = [(v-1).bit_length() for v in (prod(lower),prod(upper)+1,prod(narrow))]
    need(bits==[490,499,444],"Width")
    out = dict(lower=lower,upper=upper,narrow=narrow,bits=bits,small=tests,
               limits=limits,inputs=pins("count237.py","rank237.py","bound236.json"))
    save("count237.json",encoded(out),write)
    print(bits,tests[-1])


if __name__=="__main__":
    run(mode())
