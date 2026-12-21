"""Synthesize tests on candidate populations and retire unsupported explanations.

FRAME: readout
OFF-FRAME: exact recovery of joint populations from anonymous counters
CARRIER: catalytic_tape
REPRO: python3 -B audit_chime.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating higher order measurements from shared constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software observations, no hardware claim
"""
from collections import Counter
from math import gcd

OP = b'\xff'


def apply(f,a,b):
    return (f>>(2*a+b))&1


def leaf(i):
    return bytes([i])


def bit(f,w,x):
    stack = []
    for i in w:
        if i==255:
            b = stack.pop()
            stack.append(apply(f,stack.pop(),b))
        else:
            stack.append((x>>i)&1)
    v, = stack
    return v


def count(f,w,h):
    return sum(n*bit(f,w,x) for x,n in h)


def coupled(f):
    return (any(apply(f,i,0)!=apply(f,i,1) for i in range(2)) and
            any(apply(f,0,i)!=apply(f,1,i) for i in range(2)))


class Rows:
    # Exact integer elimination. Store only independent measured directions.
    def __init__(self):
        self.pivots = {}

    def add(self,v):
        a = list(v)
        for i,u in sorted(self.pivots.items()):
            if a[i]:
                a = [u[i]*b-a[i]*c for b,c in zip(a,u)]
                g = gcd(*a)
                if g>1:
                    a = [b//g for b in a]
        for i,b in enumerate(a):
            if b:
                self.pivots[i] = a
                return True
        return False


def solve(matrix,values):
    n = len(values)
    rows = Rows()
    for v,y in zip(matrix,values):
        assert rows.add(v+[y])
    assert sorted(rows.pivots)==list(range(n))
    ans = [0]*n
    for i in reversed(range(n)):
        v = rows.pivots[i]
        rem = v[-1]-sum(v[j]*ans[j] for j in range(i+1,n))
        ans[i],r = divmod(rem,v[i])
        if r:
            return None
    return ans


def recover(f,n,d,read):
    hist = [(0,n)]
    basis = []
    steps = []
    for i in range(d):
        new = leaf(i)
        directions = Rows()
        matrix,values,tests = [],[],[]
        for w in [new]+[b+new+OP for b in basis]:
            off = [bit(f,w,x) for x,_ in hist]
            diff = [bit(f,w,x+(1<<i))-v for (x,_),v in zip(hist,off)]
            if directions.add(diff):
                tests.append(w)
                matrix.append(diff)
                values.append(read(w)-sum(m*v for (_,m),v in zip(hist,off)))
        assert len(tests)==len(hist)
        yes = solve(matrix,values)
        if yes is None or any(not 0<=k<=m for (_,m),k in zip(hist,yes)):
            return None
        children = [(x+(b<<i),v) for (x,m),k in zip(hist,yes)
                    for b,v in enumerate((m-k,k)) if v]
        rows = Rows()
        assert rows.add([1]*len(children))
        basis = [w for w in basis+tests if rows.add([bit(f,w,x) for x,_ in children])]
        assert len(basis)+1==len(children)
        steps.append([len(hist),len(children),[w.hex() for w in tests]])
        hist = sorted(children)
    return [hist],steps


def marginal(n,totals):
    varying = [i for i,t in enumerate(totals) if 0<t<n]
    def example(offset):
        return sorted(Counter(sum(1<<i for i,t in enumerate(totals)
                                  if (j+(i==offset))%n<t) for j in range(n)).items())
    return [example(None)]+([example(min(varying,key=totals.__getitem__))] if len(varying)>1 else [])


def separate(d,f,h,g,k):
    # The augmented coordinates contribute a constant 1 for affine closure.
    rows = Rows()
    basis = []
    pop = h+k
    mass = [m for x,m in h]+[-m for x,m in k]
    tables = [f]*len(h)+[g]*len(k)
    def offer(w,v):
        if sum(m*b for m,b in zip(mass,v)):
            return w
        if rows.add([1]+v):
            basis.append((w,v))
        return None
    for i in range(d):
        w = offer(leaf(i),[(x>>i)&1 for x,_ in pop])
        if w is not None:
            return w
    for j,(w,v) in enumerate(basis):
        for u,z in basis[:j+1]:
            for a,b,p,q in ((w,u,v,z),(u,w,z,v)):
                found = offer(a+b+OP,[apply(t,r,s) for t,r,s in zip(tables,p,q)])
                if found is not None:
                    return found
    return None


def infer(n,d,survivors,probe):
    cache = {}
    def read(w):
        if w not in cache:
            cache[w] = probe(w)
        return cache[w]
    totals = [read(leaf(i)) for i in range(d)]
    possible = list(survivors)
    for i,m in enumerate(totals):
        guesses = {f:(n-m)*apply(f,0,0)+m*apply(f,1,1) for f in possible}
        if len(set(guesses.values()))>1:
            y = read(leaf(i)*2+OP)
            possible = [f for f in possible if guesses[f]==y]
    models = {}
    for f in possible:
        result = recover(f,n,d,read) if coupled(f) else (marginal(n,totals),[])
        if result is not None:
            models[f] = result
    challenges = []
    while True:
        models = {f:r for f,r in models.items()
                  if all(count(f,w,r[0][0])==y for w,y in cache.items())}
        assert models
        f = min(models)
        a = models[f][0][0]
        for g in sorted(models):
            if f==g:
                continue
            w = separate(d,f,a,g,models[g][0][0])
            if w is not None:
                assert w not in cache
                challenges.append([f,g,w.hex(),read(w)])
                break
        else:
            return dict(models={str(j):dict(options=h,steps=s) for j,(h,s) in models.items()},
                        challenges=challenges,log=[[w.hex(),v] for w,v in cache.items()])


def possible(page):
    return set(map(int,page['models']))


def report(page,common):
    # One distinct histogram is enough to refute uniqueness.
    options = {}
    for f in sorted(common):
        for h in page['models'][str(f)]['options']:
            options.setdefault(tuple(map(tuple,h)),f)
    return [[f,list(h)] for h,f in list(options.items())[:2]]
