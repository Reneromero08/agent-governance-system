"""Learn predictive loops, then generate experiments that try to break them.

FRAME: readout
OFF-FRAME: blind calibration of text service lengths from byte strings
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pleat.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turning successful predictions into experiments against their assumptions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from collections import deque
from itertools import product
from random import Random

ABC = '0123'
POWERS = [2,4,8,16,32,64,128]
ARMS = ['live','shuffle','random','period','local']


class Limit(Exception):
    pass


def predict(model, word):
    state, cost = 0, model['start']
    rows = model['rows']
    for c in word:
        state, d = rows[state][ord(c)-48]
        cost += d
    return cost


def loops(model):
    rows = model['rows']
    # Find shortest return paths to the source of each edge.
    for i,row in enumerate(rows):
        for c,(q,_) in zip(ABC,row):
            todo = deque([(q,c)])
            seen = {q}
            while todo:
                z,w = todo.popleft()
                if z==i:
                    yield w,i
                    break
                for a,(p,_) in zip(ABC,rows[z]):
                    if p not in seen:
                        seen.add(p)
                        todo.append((p,w+a))


def menu(model, arm, rng):
    tests = sorted(set(['']+model['tests']),key=lambda s:(len(s),s))
    reps = model['reps']
    if arm=='random':
        while True:
            yield ''.join(str(rng.randrange(4)) for _ in range(rng.randint(1,128)))
    elif arm=='period':
        for n in range(1,5):
            for k in POWERS:
                if n*k<=128:
                    for x in product(ABC,repeat=n):
                        yield ''.join(x)*k
    elif arm=='local':
        for tail in tests:
            for p in reps:
                for a,b in product(ABC,repeat=2):
                    if len(p)+2+len(tail)<=128:
                        yield p+a+b+tail
    else:
        assert arm in ('live','shuffle')
        cycles = sorted(loops(model),key=lambda z:(len(z[0]),len(reps[z[1]]),z))
        for tail in tests:
            for k in POWERS:
                for w,i in cycles:
                    if len(reps[i])+len(w)*k+len(tail)>128:
                        continue
                    t = reps[i]+w*k+tail
                    if arm=='shuffle':
                        s = list(t)
                        rng.shuffle(s)
                        t = ''.join(s)
                    yield t


class Compass:
    def __init__(self, meter):
        self.meter = meter
        self.memo = {}
        self.reps = ['']
        self.root = [0]
        self.tests = []
        self.splits = []

    def read(self, s):
        if s not in self.memo:
            if len(self.memo)>=3072 or len(s)>256:
                raise Limit
            self.memo[s] = self.meter(s)
        return self.memo[s]

    def residual(self, s, tail):
        return self.read(s+tail)-self.read(s)

    def route(self, t):
        node = self.root
        while len(node)>1:
            tail, edges = node
            v = self.residual(t,tail)
            if v not in edges:
                edges[v] = [len(self.reps)]
                self.reps.append(t)
            node = edges[v]
        return node

    def rebuild(self):
        start = self.read('')
        rows = []
        for p in self.reps:  # Include any newly encountered branch on this pass.
            row = []
            for a in ABC:
                step = self.residual(p,a)
                row.append([self.route(p+a)[0],step])
            rows.append(row)
        return dict(start=start, reps=self.reps[:], tests=self.tests[:], rows=rows)

    def revise(self, model, word):
        states, costs = [0],[model['start']]
        for c in word:
            z,d = model['rows'][states[-1]][int(c)]
            states.append(z)
            costs.append(costs[-1]+d)
        def estimate(j):
            return costs[j]+self.residual(self.reps[states[j]],word[j:])
        i,j = 0,len(word)
        value = estimate(i)
        assert value!=costs[-1]
        while i+1<j:
            h = (i+j)//2
            if estimate(h)==value:
                i = h
            else:
                j = h
        u,v = self.reps[states[i]]+word[i],self.reps[states[j]]
        tail = word[j:]
        leaf = self.route(u)
        x,y = self.residual(u,tail),self.residual(v,tail)
        assert leaf==[states[j]] and x!=y and tail
        self.splits.append([word,i,u,v,tail,x,y,len(self.memo)])
        leaf[:] = [tail,{x:[len(self.reps)],y:[states[j]]}]
        self.reps.append(u)
        self.tests.append(tail)


def run(meter, arm):
    agent = Compass(meter)
    checkpoints = []
    rng = Random(500900)
    reason = 'round cap'
    model = None
    try:
        for _ in range(128):
            while True:
                model = agent.rebuild()
                missed = next((w for w,v in agent.memo.items() if predict(model,w)!=v),None)
                if missed is None:
                    break
                agent.revise(model,missed)
            check = dict(model=model, start=len(agent.memo), end=len(agent.memo), failure=None,
                         splits=len(agent.splits))
            checkpoints.append(check)
            for w in menu(model,arm,rng):
                if w in agent.memo:
                    continue
                v = agent.read(w)
                check['end'] += 1
                if predict(model,w)!=v:
                    check['failure'] = w
                    break
                if check['end']-check['start']==128:
                    break
            if check['failure'] is None:
                reason = 'unrefuted'
                break
    except Limit:
        reason = 'query limit'
    assert model is not None
    return dict(memo=[list(p) for p in agent.memo.items()], checkpoints=checkpoints,
                splits=agent.splits, model=model, reason=reason)
