"""Single specimen, hidden hardware and independent certificate checks.

FRAME: readout
OFF-FRAME: reconstructing an unknown linear response before irreversible interference
CARRIER: catalytic_tape
REPRO: python3 -B audit_quay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving future experimental access from paid responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact rational software instrument, no hardware claim
"""
from fractions import Fraction as Q
from random import Random
from math import gcd


def unit(n):
    return [[int(i==j) for j in range(n)] for i in range(n)]


def lines():
    for n in (2,3,4,5,6,8):
        for j in range(2):
            rng = Random(431500+10*n+j)
            def matrix():
                return [[rng.randint(-1,1)+8*n*(a==b) for a in range(n)]
                        for b in range(n)]
            yield n,matrix(),[matrix() for _ in range(8)]
    yield 4,unit(4),[unit(4) for _ in range(8)]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def apply(a,b):
    return [dot(row,b) for row in a]


def carried(x):
    data = str(x).encode('ascii')
    block = bytearray([149]*len(data))
    for j,a in enumerate(data):
        block[j] ^= a
    read = bytes(v^149 for v in block)
    for j,a in enumerate(read):
        block[j] ^= a
    assert all(v==149 for v in block)
    return int(read)


class Specimen:
    def __init__(self,g,m):
        self.g,self.m = g,m
        self.used,self.log = [],[]

    def launch(self,u):
        assert len(u)==len(self.g) and all(type(x)==int for x in u) and any(u)
        assert len(self.used)<len(u)
        if any(dot(v,u) for v in self.used):
            self.log.append(['lost',u])
            return None
        y = list(map(carried,apply(self.m,u)))
        self.used.append(apply(self.g,y))
        self.log.append(['launch',u,y])
        return y

    def read(self,v):
        assert len(v)==len(self.g) and all(type(x)==int for x in v)
        y = carried(sum(dot(v,w) for w in self.used))
        self.log.append(['read',v,y])
        return y


class Proof:
    # Integer elimination on the observed query equations only.
    def __init__(self):
        self.pivots = {}
        self.checks = 0

    def remainder(self,w):
        v = list(w)
        while True:
            i = next((i for i,a in enumerate(v) if a),None)
            if i not in self.pivots:
                return i,v
            p = self.pivots[i]
            a,b = p[i],v[i]
            v = [a*x-b*y for x,y in zip(v,p,strict=True)]
            scale = gcd(*v)
            if scale>1:
                v = [x//scale for x in v]

    def add(self,w):
        j,v = self.remainder(w)
        if j is not None:
            assert j<len(w)-1
            self.pivots[j] = v

    def audit(self,g,m,log,res,target):
        n = len(g)
        responses = []
        for event in log:
            kind,v = event[:2]
            if kind=='read':
                y = [sum(a) for a in zip(*responses,strict=True)]
                assert event[2]==dot(v,apply(g,y))
                self.add([v[i]*y[j] for i in range(n) for j in range(n)]+[-event[2]])
            else:
                assert kind=='launch'
                for r in responses:
                    self.checks += 1
                    assert dot(v,apply(g,r))==0
                    # Entailment of each zero against every fitting matrix.
                    assert self.remainder([a*b for a in v for b in r]+[0])[0] is None
                assert event[2]==apply(m,v)
                responses.append(event[2])
        if res['status']=='solved':
            assert len(responses)==n
            assert [list(map(Q,col)) for col in res['model']]==[list(z) for z in zip(*m)]
            assert apply(m,list(map(Q,res['command'])))==target
        else:
            assert res['status']=='refused' and len(responses)<n
