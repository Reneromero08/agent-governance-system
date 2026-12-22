"""Induce order features using contextual contradictions and decision bits only.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_feedback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generating a measurement from whole-decision failures
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
from itertools import combinations,product
import numpy as np
from byte_induction import obstruction,sub,run

PORTS = list(combinations(range(4),2))
REST = {p:tuple(i for i in range(4) if i not in p) for p in PORTS}


def catalog():
    grid = np.array(list(product(range(0,256,15),repeat=2)),dtype=np.int16)
    levels = [[(p,run(p,grid.T)) for p in '01ab']]
    seen = {z.tobytes() for _,z in levels[0]}
    cost = 0
    for size in range(1,8):
        layer = []
        for i in range(size):
            for p,x in levels[i]:
                for q,y in levels[size-1-i]:
                    cost += 1
                    z = sub(x,y)
                    k = z.tobytes()
                    if k not in seen:
                        seen.add(k)
                        layer.append((p+q+'-',z))
        levels.append(layer)
    rows = [item for layer in levels for item in sorted(layer,key=lambda t:t[0])]
    return [p for p,_ in rows],np.stack([z for _,z in rows]),cost


def addr(row,p):
    return 18*(row[p[0]]//15)+row[p[1]]//15


def ask(grade,rows,prediction,flip):
    wire = grade(rows,prediction)
    assert len(wire)==len(rows) and all(b in (0,1) for b in wire)
    return [int(y) if bit!=flip else 1-int(y) for y,bit in zip(prediction,wire)]


class Space:
    def __init__(self,book):
        self.code,self.values,self.cost = book
        self.keep = {p:np.arange(len(self.code)) for p in PORTS}
        self.history = []
        self.tests = 0

    def update(self,rows,bits):
        for row,bit in zip(rows,bits,strict=True):
            for old,prev in self.history:
                if bit==prev:
                    continue
                pos,neg = (row,old) if bit else (old,row)
                for p,k in self.keep.items():
                    if len(k) and all(pos[i]==neg[i] for i in REST[p]):
                        self.tests += len(k)
                        self.keep[p] = k[self.values[k,addr(pos,p)]>self.values[k,addr(neg,p)]]
            self.history.append((row,bit))

    def best(self):
        item = min(((int(k[0]),p) for p,k in self.keep.items() if len(k)),default=None)
        return None if item is None else [self.code[item[0]],list(item[1])]

    def counts(self):
        return [len(self.keep[p]) for p in PORTS]

    def probe(self,rng,passive):
        seen = {tuple(r) for r,_ in self.history}
        options = []
        for p,k in self.keep.items():
            draws = rng.integers(0,18,(64,2,4))*15
            draws[:,1,list(REST[p])] = draws[:,0,list(REST[p])]
            pairs = [r for r in draws.tolist() if r[0]!=r[1] and
                     all(tuple(x) not in seen for x in r)]
            if not pairs:
                continue
            loc = np.array([[addr(r,p) for r in pair] for pair in pairs])
            vote = self.values[k[:,None],loc[:,0]]-self.values[k[:,None],loc[:,1]]
            self.tests += 2*vote.size
            score = (vote>0).sum(axis=0)*(vote<0).sum(axis=0)
            for j,pair in enumerate(pairs):
                delta = int(vote[0,j]) if len(k) else 0
                options.append((int(score[j]),bool(len(k)),p,pair,[int(delta>0),int(delta<0)]))
        if passive is not None:
            return options[int(passive.integers(len(options)))]
        return max(options,key=lambda t:t[:2])


def discover(mode,grade,live=None):
    flip = mode=='rename'
    x = [list(r) for r in product((0,255),repeat=4)]
    y = ask(grade,x,[0]*16,flip)
    assert obstruction(np.array(x),np.array(y))
    s = Space(catalog())
    s.update(x,y)
    record = dict(initial=y,distinct=len(s.code),setup=s.cost,first=s.best(),
                  counts=s.counts(),steps=[])
    rng = np.random.default_rng(86001)
    passive = np.random.default_rng(86003) if mode=='passive' else None
    if mode=='scramble':
        answers = [bit for t in live['steps'] for bit in t['observed']]
        answers = answers[1:]+answers[:1]
    for i in range(0 if mode=='corner' else 40):
        if mode=='scramble':
            t = live['steps'][i]
            rows,pred,p,votes = t['rows'],t['prediction'],t['ports'],t['votes']
            observed = answers[2*i:2*i+2]
        else:
            votes,_,p,rows,pred = s.probe(rng,passive)
            observed = ask(grade,rows,pred,flip)
        local = s.keep[tuple(p)]
        code = s.code[int(local[0])] if len(local) else None
        s.update(rows,observed)
        step = dict(ports=list(p),rows=rows,votes=votes,prediction=pred,observed=observed,
                    leader=code,best=s.best(),counts=s.counts())
        record['steps'].append(step)
    record.update(choice=s.best(),tests=s.tests,decisions=len(s.history))
    return record


def verify_choice(choice,grade,flip):
    if choice is None:
        return dict(installed=[],decisions=0,tests=0,cost=0)
    code,p = choice
    grid = np.array([i for i in range(256) if i%15],dtype=np.int16)
    rows = np.random.default_rng(86002).choice(grid,(80,2,4))
    other = list(REST[tuple(p)])
    rows[:,1,other] = rows[:,0,other]
    scores = run(code,rows[:,:,p].reshape(-1,2).T).reshape(80,2)
    pred = np.stack([scores[:,0]>scores[:,1],scores[:,1]>scores[:,0]],axis=1).astype(int)
    bits = ask(grade,rows.reshape(-1,4).tolist(),pred.ravel().tolist(),flip)
    direction = np.array(bits).reshape(80,2)
    gap = direction[:,0]-direction[:,1]
    diff = scores[:,0]-scores[:,1]
    count = int(np.count_nonzero(gap))
    bad = int(np.count_nonzero((gap!=0)&(diff*gap<=0)))
    ok = bad==0 and count>=12 and 'a' in code and 'b' in code and code.count('-')>=2
    return dict(installed=[code] if ok else [],decisions=160,tests=count,violations=bad,
                prediction=pred.ravel().tolist(),observed=bits,cost=code.count('-'))
