"""Verify the weighted determinant reduction and support constructions.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_tableau
CORE_TARGET: general multitape C-Wall 2
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: proof audits, no new core solver
Research-Gate: diagnostic finite matrix and support checks only, no general coverage claim
CONSTRUCTION INPUTS: small binary rows, height, fixed source
VERIFICATION INPUTS: reference elimination, direct truth and proof receipt
REPRO: python3 -B global_tableau_audit.py
"""
from itertools import product
import json
from hashlib import sha256
from pathlib import Path

def need(condition):
    if not condition:
        raise ValueError('certificate failure')

def rank(rows):
    pivots = {}
    for v in rows:
        while v:
            p = v&-v
            if p not in pivots:
                pivots[p] = v
                break
            v ^= pivots[p]
    return len(pivots)

def coefficient(rows,n,d,e):
    # One scalar coefficient at a time, no tables, no memoization.
    m = len(rows)
    def path(i,j,q,a,b):
        if b<0 or b>q*(m+n) or (q and b<2*q):
            return 0
        if q == 0:
            return int(a==j and b==0)
        if q == 1:
            col = b-a-2
            return ((rows[a]&rows[j])>>col)&1 if 0<=col<n else 0
        r = q//2
        out = 0
        for k in range(i,m):
            for s in range(b+1):
                if path(i,k,r,a,s):
                    out ^= path(i,j,q-r,k,b-s)
        return out
    # The scalar Schur factor i has a loop of length q with
    # internal visits restricted to suffix i+1..m-1.
    def factor(i,q,z):
        if q==0:
            return int(z==0)
        if q==1:
            return path(i,i,1,i,z)
        out = 0
        for k in range(i+1,m):
            for s in range(z+1):
                if path(i,k,1,i,s):
                    out ^= path(i+1,i,q-1,k,z-s)
        return out
    def prod(a,b,q,z):
        if q==0:
            return int(z==0)
        if z<2*q or z>q*(m+n):
            return 0
        if a+1==b:
            return factor(a,q,z)
        mid = (a+b)//2
        out = 0
        for t in range(q+1):
            for u in range(z+1):
                if prod(a,mid,t,u):
                    out ^= prod(mid,b,q-t,z-u)
        return out
    return prod(0,m,d,e)

def determinant(rows,n):
    m = len(rows)
    for d in reversed(range(1,min(m,n)+1)):
        for z in range(2*d,(m+n)*d+1):
            if coefficient(rows,n,d,z):
                return d
    return 0

def xor_rows(h,x):
    cells = [(i,j) for j in range(h+1) for i in range(j,-1,-1)]
    z = {v:2<<k for k,v in enumerate(cells)}
    rows = []
    for i,j in cells:
        if i==j:
            rows.append(z[i,j]^((x>>i)&1))
        else:
            rows.append(z[i,j]^z[i+1,j]^z[i,j-1])
    # Include a constant column and query its two candidate values.
    r = rank(rows)
    y = [b for b in [0,1] if rank(rows+[z[0,h]^b])==r]
    need(len(y)==1)
    without = rows[:-1]
    need(all(rank(without+[z[0,h]^b])>rank(without) for b in [0,1]))
    return y[0]

def boundary(h):
    # Reversible conversion of a full row to a right boundary.
    live = set()
    peak = steps = 0
    def flip(i,j):
        nonlocal peak,steps
        if j!=i:
            # apply the elementary exchange with the right subinterval held
            need((i+1,j) in live)
            need(((i,j) in live) != ((i,j-1) in live))
            live.symmetric_difference_update({(i,j),(i,j-1)})
        else:
            live.symmetric_difference_update({(i,i)})
        peak = max(peak,len(live))
        steps += 1
    def convert(a,b,undo):
        moves = [(i,i) for i in range(a,b+1)]
        moves += [(i,i+k) for k in range(1,b-a+1) for i in range(a,b-k+1)]
        for u in (reversed(moves) if undo else moves):
            flip(*u)
    # Build the full boundary, then remove its elements shortest first.
    # To erase an isolated suffix root, create the missing shorter
    # boundary, then undo that suffix's conversion.
    convert(0,h,False)
    for a in reversed(range(1,h+1)):
        if a<h:
            convert(a+1,h,False)
        convert(a,h,True)
    need(live=={(0,h)} and peak==h+1)
    return peak,steps

if __name__=='__main__':
    folder = Path(__file__).resolve().parent
    receipt = json.loads((folder/'global_tableau.json').read_text())
    need(sha256((folder/'global_tableau.py').read_bytes()).hexdigest()==receipt['sha256']['global_tableau.py'])
    tested = 0
    for m,n in [(2,3),(3,2),(3,3)]:
        for rows in product(range(1<<n),repeat=m):
            need(determinant(rows,n)==rank(rows))
            tested += 1
    need(determinant([3,3],2)==1)
    print('weighted determinant ranks',tested,'unweighted Gram matrix zero for two repeated [1,1] rows')
    for h in range(6):
        for x in range(1<<(h+1)):
            z = x
            for _ in range(h):
                z ^= z>>1
            need(xor_rows(h,x)==z&1)
        print('height',h,'all inputs, missing equation rejected, support and exchanges',boundary(h))
    need(boundary(31)[0]==32)
    # Unsupported reductions: AND zero does not specify either child.
    # XOR output alone never specifies either child.
    for op in [lambda a,b:a&b,lambda a,b:a^b]:
        for j in [0,1]:
            need({p[j] for p in product([0,1],repeat=2) if op(*p)==0}=={0,1})
    print('reverse controls and 32-bit boundary passed')
