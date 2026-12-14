"""Forecast conditional outcomes before seeing new bits or panel metadata.

FRAME: bridge
CONSTRUCTION INPUTS: repeated device access, observations so far, frozen score and supplied error budget
VERIFICATION INPUTS: all possible next responses, separate raw device replay and literal consistency
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from math import comb
from random import Random
from evidence import check
from future_questions import unique


def move(m,state,q,z):
    same = m.cols[q] if z else m.cols[q]^m.all
    a,b,c = state
    return a&same,(b&same)|(a&~same),(c&same)|(b&~same)


def start(m,log):
    state = (m.all,0,0)
    for q,z in log:
        state = move(m,state,q,z)
    return state


def live(state):
    a,b,c = state
    return a|b|c


class Follow:
    def __init__(self,m,reader,mode):
        self.m = m
        self.mode = mode
        self.code = reader[23]
        check(self.code==[2,13,0,5,9,5] and m.machine==(1,2,2,0),'Different rule')
        self.order = list(range(1,m.full))
        if mode=='fixed':
            Random(418907+m.n).shuffle(self.order)
        elif mode=='learned':
            self.order.sort(key=int.bit_count)
        self.candidates = self.nodes = self.scored = 0

    def ask(self,state,used,k):
        self.nodes += 1
        worlds = live(state)
        if self.mode=='fixed' or not worlds&self.m.targets:
            self.candidates += 1
            return next(q for q in self.order if q not in used)
        if self.mode=='learned':
            # As in the frozen score, merge unspent states only
            # while proposing questions. Keep all three for inference.
            a,b,c = self.code[:3]
            weights = (6,6,1)
        else:
            check(self.mode=='conflict','Unrecognized arm')
            a,b,c = 1,2,0
            weights = (comb(k-1,2),k-1,1)
        parts = tuple((p&self.m.targets,p&self.m.blockers,v)
                      for v,p in zip(weights,state,strict=True) if v and p)
        small = sum(x.bit_count()*v for x,_,v in parts)
        large = sum(y.bit_count()*v for _,y,v in parts)
        best = choice = None
        tried = set()
        self.candidates += len(self.order)-len(used)
        for q in self.order:
            if q in used:
                continue
            h = self.m.cols[q]&worlds
            if h in tried:
                continue
            tried.add(h)
            u,w = -small,-large
            for x,y,v in parts:
                u += 2*v*(x&h).bit_count()
                w += 2*v*(y&h).bit_count()
            score = a*u*u+b*u*w+c*w*w
            if best is None or score<best:
                best,choice = score,q
        self.scored += len(tried)
        return choice

    def branch(self,state,used,k):
        possible = live(state)
        answer = unique(possible)
        small = bool(possible&self.m.targets)
        if answer or not k or not possible:
            return answer or 0,[int(bool(answer) or not small)]*(k+1)
        q = self.ask(state,used,k)
        children = [self.branch(move(self.m,state,q,z),used|{q},k-1) for z in (0,1)]
        (a,x),(b,y) = children
        return [q,a,b],[int(not small)]+[int(i and j) for i,j in zip(x,y,strict=True)]

    def schedule(self,log):
        state = start(self.m,log)
        check(live(state) and not unique(live(state)),'Different initial ambiguity')
        relevant = bool(live(state)&self.m.targets)
        tree,coverage = self.branch(state,{q for q,z in log},4)
        return tree,coverage,relevant
