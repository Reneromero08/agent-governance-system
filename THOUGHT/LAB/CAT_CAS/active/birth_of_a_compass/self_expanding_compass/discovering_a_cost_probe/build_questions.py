"""Search for an informative Boolean request by composing terms on the current family.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
from itertools import combinations

import numpy as np

OPS = ("xor","and","or")
ORDERS = ("largest","squares","diversity")


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def apply(name,a,b):
    if name=="xor":
        return a^b
    if name=="and":
        return a&b
    if name=="or":
        return a|b
    raise ValueError("Unknown operation")


def library(r,mask,ordering=0):
    bits = list(range(2*r))
    raw = [(0,j,j) for j in bits]+[
             (k+1,i,j) for k in range(len(OPS)) if mask>>k&1 for i,j in combinations(bits,2)]
    def key(term):
        k,i,j = term
        return [(k,i,j),(k,-j,-i),(k,j-i,i),(k,i-j,i),(k,-i,j),(k,j,i)][ordering]
    return sorted(raw,key=key)


def evaluate(r,instruction):
    ws = np.arange(4**r)
    y = np.zeros(len(ws),dtype=np.uint8)
    for k,i,j in instruction:
        a,b = (ws>>i)&1,(ws>>j)&1
        y ^= (a if k==0 else apply(OPS[k-1],a,b)).astype(np.uint8)
    return y


def criterion(group,order):
    sizes = np.bincount(group,minlength=1)
    loss = int(sizes.max()),int(sizes@sizes),-int(np.count_nonzero(sizes))
    return loss[order:]+loss[:order]


class Model:
    def __init__(self,r,edges):
        self.r = r
        self.n = 4**r
        self.edges = np.array(edges,dtype=np.int32)
        check(self.edges.ndim==2 and self.edges.shape[1]==2,"Require pairs")
        self.tallies = {}
        self.evaluations = self.products = self.comparisons = 0
        self.distinct = None
        self.permutations = np.arange(self.n,dtype=np.int32)[:,None]^self.edges[:,0]
        self.rights = np.arange(self.n,dtype=np.int32)[:,None]^self.edges[:,1]

    def counts(self,question):
        # Total price equals base plus the common weight times
        # this integer. No hidden shift or device label is used.
        query = tuple(sorted(map(tuple,question)))
        if query not in self.tallies:
            y = evaluate(self.r,query)
            values = (y[self.permutations]^y[self.rights]).sum(axis=1,dtype=np.int32)
            self.tallies[query] = values
            self.evaluations += 1
            self.products += self.n*len(self.edges)
        return self.tallies[query]

    def classes(self):
        if self.distinct is None:
            base = {tuple(sorted((int(a),int(b)))) for a,b in self.edges}
            stable = [d for d in range(self.n)
                      if all(tuple(sorted((i^d,j^d))) in base for i,j in base)]
            check(stable and self.n%len(stable)==0,"Invalid stabilizer")
            self.distinct = self.n//len(stable)
        return self.distinct

    def probe(self,live,policy):
        mask,order,width,ordering = policy
        pool = library(self.r,mask,ordering)
        program = []
        current = criterion(np.zeros(len(live),dtype=np.int32),order)
        for j in range(self.r if width==0 else width):
            best = current
            choice = None
            for term in pool:
                if term in program:
                    continue
                group = self.counts(program+[term])[live]
                self.comparisons += 1
                score = criterion(group,order)
                if score<best:
                    best,choice = score,term
            if choice is None:
                break
            program.append(choice)
            current = best
        return program

    def build(self,policy,cap):
        target = self.n//self.classes()
        lengths = []
        nodes = []
        def grow(live,depth):
            index = len(nodes)
            node = dict(live=live.tolist())
            nodes.append(node)
            if len(live)==target:
                lengths.extend([depth]*len(live))
                return index
            if depth==cap:
                return index
            q = self.probe(live,policy)
            if not q:
                return index
            values = self.counts(q)[live]
            node["request"] = q
            node["children"] = [[int(z),grow(live[values==z],depth+1)] for z in np.unique(values)]
            return index
        grow(np.arange(self.n),0)
        return dict(nodes=nodes,missed=self.n-len(lengths),total=sum(lengths),
                    depth=max(lengths,default=0),classes=self.n//target,
                    longest=max(len(x.get("request",[])) for x in nodes))
