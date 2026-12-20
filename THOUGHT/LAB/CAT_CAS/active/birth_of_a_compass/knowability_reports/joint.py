"""Distributed phase calibration and constructive stabilizer chain.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_joint.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compile a selective operation from two global rotations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation control, no physical hardware claim
"""
from collections import deque

I = tuple(range(8))
A = I[1:]+I[:1]


def undo(w):
    return w[::-1].translate(str.maketrans('aAbB','AaBb'))


def align(a_view,b_view,ask):
    """a_view[j] from A during B's tour, b_view[i] vice versa."""
    if all(a_view[j]==a_view[j+4] for j in range(4)):
        return None
    p = [None]*8
    for j in I:
        if p[j] is not None:
            continue
        options = [i for i in (a_view[j],a_view[j]+4) if b_view[i]==j%4]
        if len(options)==1:
            p[j] = options[0]
            continue
        lo,hi = options
        if j==0:
            p[j] = 0
        else:
            k = next(k for k in (1,-1,2,-2,3,-3)
                     if b_view[(lo+k)%8]!=b_view[(hi+k)%8])
            seen = ask('b'*j+('a' if k>0 else 'A')*abs(k))
            p[j] = lo if b_view[(lo+k)%8]==seen else hi
        p[j+4] = p[j]^4
    return tuple(p)


def then(p,q):
    return tuple(q[i] for i in p)


def inverse(p):
    return tuple(p.index(i) for i in I)


def ring(p):
    return tuple(p[(p.index(i)+1)%8] for i in I)


def build(b):
    """Fix 7,6,...,2 in turn, leaving a generator interchanging 0 and 1."""
    gens = {A:'a',b:'b'}
    sizes = []
    for base in range(7,0,-1):
        via = {base:(I,'')}
        q = deque([base])
        while q:
            x = q.popleft()
            v,w = via[x]
            for g,z in gens.items():
                if g[x] not in via:
                    via[g[x]] = then(v,g),w+z
                    q.append(g[x])
        sizes.append(len(via))
        if len(via)!=base+1:
            return None,sizes
        if base==1:
            return via[0][1],sizes
        back = {x:(inverse(v),undo(w)) for x,(v,w) in via.items()}
        new = {}
        for x,(v,w) in via.items():
            for g,z in gens.items():
                r,u = back[g[x]]
                h = then(then(v,g),r)
                if h!=I and (h not in new or len(w)+len(z)+len(u)<len(new[h])):
                    new[h] = w+z+u
        gens = new
