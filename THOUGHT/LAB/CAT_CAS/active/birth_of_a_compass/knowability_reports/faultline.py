"""A path reducer and peer scheduler synthesized only from observed terminal triples.

FRAME: readout
OFF-FRAME: isolate a numerical change on local CatOS model handoff
CARRIER: catalytic_tape
REPRO: bash faultline.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn failed invariants into reusable experiment programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software fidelity under a terminal-only test interface, no installed changes
"""
from itertools import product
import numpy as np

N = 1 << 30
CAP = 64
LIMIT = 3456
IMMEDIATE = (0,0,1)
RULES = [('left',),('right',)]+list(product(
    ('first','last','sum','squared','vector'),('lm','mr','lr'),('eq','lt'),('left','right')))
DIRECT = RULES.index(('vector','lm','eq','right'))
OTHER = RULES.index(('vector','mr','eq','left'))
TRAINED = ('learn','early','shuffle','constant','remove')
ARMS = (*TRAINED,'rollback','cold','d1','d12','d16','d20','d24','d30','scale','right16','random')
KNOCK = ('early','shuffle','remove','rollback','cold')


def branch(rule,obs):
    if rule<2:
        return rule
    feature,pair,test,positive = RULES[rule]
    def read(v):
        if feature=='first':
            return v[0]
        if feature=='last':
            return v[-1]
        if feature=='sum':
            return sum(v)
        if feature=='squared':
            return sum(x*x for x in v)
        return tuple(v)
    x,y = [read(obs['lmr'.index(t)]) for t in pair]
    yes = x==y if test=='eq' else x<y
    return int((positive=='right')==yes)


def loses(rule,obs):
    s = branch(rule,obs)
    return obs[s]==obs[s+1] and obs[1-s]!=obs[2-s]


class Reducer:
    def __init__(self,rule=0,mutable=False):
        self.rule,self.mutable = rule,mutable
        self.lessons = []

    def choose(self,obs,location):
        if self.mutable and loses(self.rule,obs):
            examples = [e['triple'] for e in self.lessons]+[obs]
            valid = [r for r in range(len(RULES)) if not any(loses(r,x) for x in examples)]
            assert DIRECT in valid and self.rule not in valid
            self.lessons.append(dict(where=location,triple=obs,before=self.rule,after=valid[0],
                                     remaining=len(valid)))
            self.rule = valid[0]
        return branch(self.rule,obs)


def threshold(law,features):
    k,s,b = law
    return max(1,min(30,b+s*features[k]))


def compile_checks(traces,shuffle=False,constant=False):
    data = [t for t in traces if t['depth'] and not t['corner']]
    depths = [t['depth'] for t in data]
    if shuffle:
        depths = depths[1:]+depths[:1]
    rules = [(0,0,i) for i in range(1,31)]
    if not constant:
        rules += list(product(range(3),(-1,1,-2,2),range(-16,49)))
    def loss(r):
        cost = 0
        for t,d in zip(data,depths,strict=True):
            z = threshold(r,t['features'])
            cost += d-z if d>=z else 8
        return cost
    costs = [loss(r) for r in rules]
    return dict(law=list(rules[costs.index(min(costs))]),loss=min(costs),support=len(data),
                depths=depths,features=[t['features'] for t in data],ties=costs.count(min(costs)))


def policy(arm,programs,online):
    if arm=='cold':
        return online,IMMEDIATE
    if arm in TRAINED:
        k = arm if arm in ('constant','shuffle') else 'learn'
        rule,law = programs[k]
        return Reducer(0 if arm=='remove' else rule),IMMEDIATE if arm=='early' else law
    if arm=='rollback':
        return Reducer(),IMMEDIATE
    if arm=='scale':
        return Reducer(DIRECT),(0,-1,28)
    if arm=='right16':
        return Reducer(OTHER),(0,0,16)
    if arm=='random':
        return Reducer(DIRECT),IMMEDIATE
    return Reducer(DIRECT),(0,0,int(arm[1:]))


class NoCredit(Exception):
    pass


def explore(ask,w,K,seed,job,arm,reducer,law,allowance):
    # The controller has no model or hidden path data. Keys are (input index,
    # number of checkpoint changes). Equal requests within one job are free.
    seen = {}
    t = dict(job=job,rule=reducer.rule,corner=False,depth=None,opening=None,
             witness=None,features=None,first=None,skipped=0,cuts=[0,0])
    def pay(i,j):
        if (i,j) not in seen:
            if len(seen)>=min(CAP,allowance):
                raise NoCredit
            seen[i,j] = ask(i,j)
        return seen[i,j]

    def shrink(axis,fixed,l,m,r):
        read = (lambda p:seen[p,fixed]) if axis==0 else (lambda p:seen[fixed,p])
        obs = [read(p) for p in (l,m,r)]
        side = reducer.choose(obs,[seed,job,axis,fixed,l,m,r])
        t['cuts'][axis] += 1
        return (m,r) if side else (l,m)

    def localize(i,depth):
        assert seen[i,0]!=seen[i,K]
        t.update(opening=i,depth=depth,corner=i in (0,N))
        l,r = 0,K
        while r>l+1:
            m = (l+r)//2
            pay(i,m)
            l,r = shrink(1,i,l,m,r)
        if seen[i,l]!=seen[i,r]:
            t['witness'] = [i,l]

    def walk():
        for i in (0,N):
            for j in (0,K):
                pay(i,j)
        ends = (seen[0,0],seen[N,0])
        h = [max(map(abs,w)),max(abs(x) for v in ends for x in v),
             max(abs(x-y) for x,y in zip(*ends,strict=True))]
        t['features'] = [int(x).bit_length() for x in h]
        first = t['first'] = threshold(law,t['features'])
        for i in (0,N):
            if seen[i,0]!=seen[i,K]:
                return localize(i,0)
        if arm=='random':
            rng = np.random.default_rng(9010000+seed+job)
            for idx in rng.choice(N-1,CAP,replace=False):
                i = int(idx)+1
                if pay(i,0)!=pay(i,K):
                    return localize(i,None)
            return
        l,r = 0,N
        for d in range(1,31):
            m = (l+r)//2
            a = pay(m,0)
            if d>=first:
                if a!=pay(m,K):
                    return localize(m,d)
            else:
                t['skipped'] += 1
            l,r = shrink(0,0,l,m,r)
        for i in (l,r):
            if pay(i,0)!=pay(i,K):
                return localize(i,None)
    try:
        walk()
    except NoCredit:
        pass
    t['asks'] = [list(k) for k in seen]
    t['end_rule'] = reducer.rule
    return t
