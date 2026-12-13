"""Use residual ambiguity to extend Boolean terms, preserving every live translation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent/"discovering_a_cost_probe"
sys.path.insert(0,str(PRIOR))
from build_questions import check,library


def cubics(r):
    for i,j in combinations(range(2*r),2):
        for k in range(2*r):
            if k!=i and k!=j:
                for flip in (0,1):
                    if flip or k>j:
                        yield (i,j,k,flip)


def ordinary(r):
    return [(i,j) for i,j in combinations(range(2*r),2)]


class Effects:
    def __init__(self,r,edges):
        self.r = r
        self.n = 4**r
        self.edges = edges
        self.zero = (0,)*self.n
        base = {tuple(sorted((a,b))) for a,b in edges}
        self.tie = sum(all(tuple(sorted((i^d,j^d))) in base for i,j in base)
                       for d in range(self.n))
        self.compared = self.rows = self.created = self.filtered = 0
        self.forms = {}
        self.left,self.right = self.columns()
        masks = {}
        for i,(x,y) in enumerate(edges):
            masks[x^y] = masks.get(x^y,0)|(1<<(i//8*8+7-i%8))
        self.masks = list(masks.values())

    def columns(self):
        ar = np.arange(self.n,dtype=np.uint16)
        def columns(indices):
            z = ar[:,None]^np.array(indices,dtype=np.uint16)
            return [[int.from_bytes(row,"little") for row in np.packbits((z>>i)&1,axis=1)]
                    for i in range(2*self.r)]
        a,b = zip(*self.edges)
        return columns(a),columns(b)

    def term(self,t):
        if t not in self.forms:
            def endpoint(side):
                i,j = t[:2]
                base = [a&b for a,b in zip(side[i],side[j],strict=True)]
                if len(t)==2:
                    return base
                k,flip = t[2:]
                return [v&(~z if flip else z) for v,z in zip(base,side[k],strict=True)]
            self.forms[t] = tuple(x^y for x,y in zip(endpoint(self.left),endpoint(self.right),strict=True))
            self.created += 1
        return self.forms[t]

    def effect(self,program):
        result = self.zero
        for t in program:
            result = tuple(x^y for x,y in zip(result,self.term(tuple(t)),strict=True))
        return result

    def repair(self,live,degree,style="extend",ordering=0):
        # Grow only on a failed strict refinement when extending.
        # At every step the question remains a single binary output.
        now = [0 for _ in live]
        best = (len(live),len(live)**2,-1)
        program = []
        pool = [p[1:] for p in library(self.r,2,ordering) if p[0]==2]
        active = 2
        stalled = []
        if style=="restart" and degree>2:
            pool += list(cubics(self.r))
            active = 3
        rejected = set()
        while len(program)<self.r and best[0]>self.tie:
            winner = None
            for t in pool:
                if t in program or t in rejected:
                    continue
                form = self.term(t)
                if style=="constant" and any((form[i]&mask) not in (0,mask)
                           for i in live for mask in self.masks):
                    self.filtered += 1
                    rejected.add(t)
                    continue
                hist = Counter((form[i]^v).bit_count() for i,v in zip(live,now,strict=True))
                self.compared += 1
                self.rows += len(live)
                key = max(hist.values()),sum(n*n for n in hist.values()),-len(hist)
                if key<best:
                    best = key
                    winner = t
            if winner is None:
                stalled.append([active,len(program),list(best)])
                if active==degree:
                    break
                active = 3
                pool += list(cubics(self.r))
                continue
            program.append(winner)
            add = self.term(winner)
            now = [add[i]^v for i,v in zip(live,now,strict=True)]
        return program,best,stalled


def score_first(agent,q,degree,style):
    first = agent.effect(q)
    groups = {}
    for j,z in enumerate(first):
        groups.setdefault(z.bit_count(),[]).append(j)
    second = []
    unresolved = terms = high = 0
    for bill,live in sorted(groups.items()):
        program,_,stalled = agent.repair(live,degree,style)
        split = {}
        answers = agent.effect(program)
        for j in live:
            split.setdefault(answers[j].bit_count(),[]).append(j)
        unresolved += sum(len(x) for x in split.values() if len(x)>agent.tie)
        high += sum(len(t)>2 for t in program)*len(live)
        terms += len(live)*(len(q)+len(program))
        second.append(dict(bill=bill,live=live,program=program,stalled=stalled,
                           cells=sorted(split.items())))
    return dict(first=q,groups=second,rank=(unresolved,high,terms))
