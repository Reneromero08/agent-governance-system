"""Exact integer Gaussian devices. The planner never receives the hidden matrices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_echo.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated tests and representation growth from complex returns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear software experiments with exact complex observations
"""
from hashlib import sha256
from random import Random
from sympy import QQ_I

Z = (0,0)
U = (1,0)


def plus(a,b):
    return a[0]+b[0],a[1]+b[1]


def adj(a):
    return [[(x,-y) for x,y in row] for row in zip(*a)]


def identity(n):
    return [[(int(i==j),0) for j in range(n)] for i in range(n)]


def sparse(a):
    return [[(i,u,v) for i,(u,v) in enumerate(row) if u or v] for row in a]


def act(op,x):
    out = []
    for row in op:
        re = im = 0
        for i,u,v in row:
            a,b = x[i]
            re += u*a-v*b
            im += u*b+v*a
        out.append((re,im))
    return tuple(out)


class Plant:
    def __init__(self,matrices,sigma):
        self.n = len(matrices[0])
        self.sigma = sigma
        self.ops = dict(zip('0123',map(sparse,matrices)))
        self.reverse = dict(zip('0123',[sparse(adj(a)) for a in matrices]))
        if sigma:
            for j,k in enumerate(sigma):
                assert adj(matrices[j])==matrices[int(k)]
        self.source = (U,)+(Z,)*(self.n-1)

    def vector(self,word,dual=False):
        x = self.source
        for a in reversed(word) if dual else word:
            x = act((self.reverse if dual else self.ops)[a],x)
        return tuple(QQ_I(*v) for v in x)

    def mixture(self):
        # Target probe source is independent of the acquired basis.
        rng = Random(4417+self.n)
        x = [Z]*self.n
        for n in range(11):
            v = self.source
            for _ in range(n):
                v = act(self.ops[str(rng.randrange(4))],v)
            x = list(map(plus,x,v))
        return tuple(x)


class Meter:
    def __init__(self,world,source=None):
        self.world = world
        self.source = world.source if source is None else source
        self.seen = set()
        self.cost = 0
        self.digest = sha256()

    def read(self,word):
        assert word not in self.seen and len(word)<=128
        self.seen.add(word)
        self.cost += 2*len(word)
        assert self.cost<=2000000 and len(self.seen)<=25000
        tape = [self.source]
        for a in word:
            tape.append(act(self.world.ops[a],tape[-1]))
        signal = tape[-1][0]
        for a in reversed(word):
            old = tape.pop()
            rebuilt = act(self.world.ops[a],tape[-1])
            assert all((x-u,y-v)==Z for (x,y),(u,v) in zip(old,rebuilt))
        assert tape==[self.source]
        self.digest.update((word+'='+str(signal)+'\n').encode())
        return QQ_I(*signal)


def panels():
    rng = Random(732109)
    for t in range(10):
        for name,sigma in [('J','1032'),('L','2301'),('R','0213')]:
            n = 1 if t<2 else 4+(t-2)%4
            matrices = [None]*4
            for i,c in enumerate(sigma):
                j = int(c)
                if j<i:
                    continue
                if t==0:
                    a = identity(1)
                elif t==1:
                    a = [[U if i==j else (0,1)]]
                else:
                    a = [[(rng.randrange(3)-1,rng.randrange(3)-1)
                          for _ in range(n)] for _ in range(n)]
                    if i==j:
                        a = [[plus(x,y) for x,y in zip(r,s)] for r,s in zip(a,adj(a))]
                matrices[i],matrices[j] = a,adj(a)
            yield name,t,Plant(matrices,sigma)
    for n in (4,8,16):
        forward = [[(int(i==j+1),0) for j in range(n)] for i in range(n)]
        for i in range(2):
            pair = [forward,adj(forward)]
            if i:
                pair.reverse()
            yield {4:'BA',8:'DG',16:'ET'}[n][i],10,Plant(pair+[identity(n)]*2,'1023')


def violation():
    ring = [[(int(i==(j+1)%7),0) for j in range(7)] for i in range(7)]
    return Plant([ring]*4,None),Plant([[[Z]]]*4,'0123')
