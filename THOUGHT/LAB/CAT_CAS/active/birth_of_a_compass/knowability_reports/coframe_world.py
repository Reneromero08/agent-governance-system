"""Private signed involutions, anonymous packed observations and sealed interventions.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_coframe.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compiling signed observations into new experiments and predicting unseen compositions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter, deque
from itertools import combinations
from random import Random
import numpy as np

from protocol_service import carry

OPS = 'ABC'


def generate(kind, d, seed):
    rng = Random(seed)
    links = {a: list(range(d)) for a in OPS}
    for i in range(1, d):
        v, a = rng.choice([(v,a) for v in range(i) for a in OPS if links[a][v] == v])
        links[a][v], links[a][i] = i, v
    extra = dict(training=1, tree=0, mesh=3, full=3*d)[kind]
    for _ in range(extra):
        free = [(u,v,a) for u,v in combinations(range(d),2)
                if all(p[u] != v for p in links.values()) for a,p in links.items()
                if p[u] == u and p[v] == v]
        if not free:
            break
        u,v,a = rng.choice(free)
        links[a][u], links[a][v] = v,u
    signs = {a: [0]*d for a in OPS}
    for a,p in links.items():
        for i,j in enumerate(p):
            if i <= j:
                signs[a][i] = signs[a][j] = rng.randrange(2)
    labels = list(range(1<<d))
    rng.shuffle(labels)
    return links, signs, labels


class World:
    def __init__(self, kind, d, seed):
        self.d, self.seed, self.n = d, seed, 1<<d
        self.links, self.signs, self.labels = generate(kind, d, seed)
        values = np.asarray(self.labels,dtype=np.uint16)
        self.masks = [int.from_bytes(np.packbits((values>>i)&1, bitorder='little').tobytes(),
                                     'little') for i in range(d)]
        self.ones = (1<<self.n)-1
        self.dist = {0:0}
        todo = deque([0])
        while todo:
            u = todo.popleft()
            for p in self.links.values():
                if p[u] not in self.dist:
                    self.dist[p[u]] = self.dist[u]+1
                    todo.append(p[u])
        assert len(self.dist) == d and (d <= 10 or max(self.dist.values()) >= 3)

    def follow(self, w, i=0, flip=0):
        for a in w:
            flip ^= self.signs[a][i]
            i = self.links[a][i]
        return i, flip

    def response(self, w):
        i,f = self.follow(w)
        assert self.follow(w[::-1],i,f) == (0,0)
        return self.masks[i] ^ (self.ones if f else 0)

    def meter(self, negative=False):
        cost = Counter(columns=0, scalar=0, actions=0, updates=0, tape_failures=0)
        def read(w):
            value = self.response(w)
            cost.update(columns=1, scalar=self.n, actions=2*self.n*len(w))
            code = self.ones if negative else 0
            raw = carry((value^code).to_bytes(self.n//8,'little'))
            decoded = int.from_bytes(raw,'little')^code
            assert decoded == value
            return decoded
        return read, cost


def interventions(t, d, count):
    rng = Random(10000000000+t)
    words = []
    while len(words) < count:
        w = ''
        for _ in range(rng.randint(2*d+1,3*d)):
            w += rng.choice(OPS.replace(w[-1:], ''))
        if w not in words:
            words.append(w)
    return words
