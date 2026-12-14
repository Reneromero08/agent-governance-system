"""Forecast both explanations on the purchased order. Select a policy before seeing each new reply.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from collections import deque
from functools import lru_cache
from itertools import product
from random import Random

import numpy as np

from records import check,digest,LIMIT,START
from induction import (INITIAL,CALIBRATION,SUBSETS,Filter,fit,rebuild,winner,select_orders)
from choose_search import compress,unpack

DURATIONS = tuple(product((1,3,6),(96,256,768)))
OLD = DURATIONS.index((6,768))
SHORT = DURATIONS.index((3,256))
GATES = ((0,0),*product((16,64,256,1024,4096),(-1024,0,1024)))
MODELS = ("policy","fixed","immediate","stay")


def duration(key):
    passes,rounds = DURATIONS[key]
    return 390*passes+6*rounds


def shortlist(bits):
    passes,rem = divmod(len(bits),390)
    check(rem==0 and passes in (1,3,6),"Malformed burst")
    h = [0]*65
    s = [0]*65
    for i in range(0,len(bits),6):
        j = INITIAL[i]
        x = sum(bits[i:i+6])
        h[j] += x
        s[j] += x*x
    pair = sorted(range(65),key=lambda j:-h[j])[:2]
    return pair+sorted((j for j in range(65) if j not in pair),
                       key=lambda j:h[j]**2-2*passes*s[j])[:4]


@lru_cache(maxsize=32)
def build(bits,rule):
    # Fitted structures are immutable. Every policy restores its own
    # posterior. Only identical paid strings can reuse a computed fit.
    split = len(bits)*3//4
    table = np.zeros((split//6,6),dtype=int)
    for j,b in enumerate(bits[:split]):
        table[j//6,CALIBRATION[j]] = b
    windows,k,penalty = rule
    check(penalty==0,"Unexpected complexity function")
    options = []
    for w,n in [(1,1),*product(SUBSETS[windows],range(2,k+1))]:
        model = fit(table,w,n)
        if model is not None:
            f = Filter(model)
            cost = f.predict(CALIBRATION[split:len(bits)],bits[split:])
            options.append(dict(model=model,cost=cost,end=f.p.tolist()))
    candidate = winner(options,rule)
    rival = 1+winner(options[1:],rule) if len(options)>1 else 0
    check(candidate in (0,rival),"Inconsistent comparison")
    return options,candidate,rival


def propose(history):
    # The d-th choice can only read entries [d-window,d). A positive
    # difference means the constant forecast had larger squared error.
    h = np.frombuffer(history,dtype=np.uint8).reshape(-1,4).astype(np.int64)
    temporal,constant,bits,original = h.T
    t = (temporal-255*bits)**2
    c = (constant-255*bits)**2
    n = np.arange(len(bits))
    cumul = np.r_[0,np.cumsum(c-t)]
    risks = [int(np.where(original,t,c).sum())]
    for width,bias in GATES[1:]:
        lo = np.maximum(0,n-width)
        margin = cumul[n]-cumul[lo]-bias*(n-lo)
        gate = np.where(margin==0,original,margin>0)
        risks.append(int(np.where(gate,t,c).sum()))
    return risks


class Trust:
    def __init__(self,gate,original):
        self.width,self.bias = GATES[gate]
        self.history = deque()
        self.advantage = 0
        self.initial = original

    def trusts(self):
        return self.advantage>0 if self.advantage else self.initial

    def observe(self,h,c,y):
        if not self.width:
            return
        d = (c-255*y)**2-(h-255*y)**2-self.bias
        self.advantage += d
        self.history.append(d)
        if len(self.history)>self.width:
            self.advantage -= self.history.popleft()


def flight(rule,legacy,key,gate,mode,trace,collect):
    rng = Random(922445)
    if mode=="online":
        a = legacy
        for _ in range(LIMIT):
            if not (yield a):
                a = (a+rng.randrange(1,65))%65
        return
    check(mode in MODELS and 0<=gate<len(GATES) and 0<=key<len(DURATIONS),"Unknown plan")
    passes,rounds = DURATIONS[key]
    survey = bytearray()
    for i in INITIAL[:390*passes]:
        survey.append((yield i))
    arms = shortlist(survey)
    if passes==6:
        check(arms==select_orders(survey),"Lost survey rule")
    cal = bytearray()
    for j in CALIBRATION[:6*rounds]:
        cal.append((yield arms[j]))
    trace.update(orders=arms)
    if mode=="stay":
        j = 0
        for _ in range(LIMIT-duration(key)):
            if not (yield arms[j]):
                j = (j+rng.randrange(1,6))%6
        return

    options,idx,rival = build(bytes(cal),tuple(rule))
    temporal = rebuild(options[rival])
    constant = rebuild(options[0])
    use = bool(idx)
    fixed = constant.act()[0]
    gatepath = Trust(gate,use)
    forecast,decisions = bytearray(),bytearray()
    for _ in range(LIMIT-duration(key)):
        choose = gatepath.trusts() and mode!="fixed" and rival!=0
        if choose:
            j,now = temporal.act(two=mode!="immediate")
        else:
            j = fixed
            now = float(temporal.p@temporal.yes[j])
        h,c = round(255*now),round(255*float(constant.E[0,j]))
        y = yield arms[j]
        forecast.extend((h,c,y,int(use)))
        decisions.append(int(choose))
        temporal.update(j,y)
        gatepath.observe(h,c,y)
    trace.update(options=options,idx=idx,rival=rival,final=temporal.p.tolist(),
                 votes=compress(decisions),shadow=digest(forecast))
    if collect:
        trace.update(risks=propose(forecast))
    else:
        trace.update(predictions=compress(forecast))


def experiment(rule,legacy,designs,collect=False):
    # The only yield from each independent policy is its order number.
    traces = [{} for _ in designs]
    policies = [flight(rule,legacy,*d,r,collect) for d,r in zip(designs,traces,strict=True)]
    logs = [bytearray() for _ in policies]
    orders = bytes(next(p) for p in policies)
    for step in range(LIMIT):
        feedback = yield orders
        check(len(feedback)==len(policies) and max(feedback)<2,"Unpaid or missing bit")
        future = bytearray()
        for p,log,a,b in zip(policies,logs,orders,feedback,strict=True):
            log.append(2*a+b)
            try:
                future.append(p.send(b))
            except StopIteration:
                check(step==LIMIT-1,"Early stop")
        orders = bytes(future)
    check(not orders,"Missing trial")
    for r,log in zip(traces,logs,strict=True):
        r.update(log=compress(log),prefix=sum(v&1 for v in log[:START]),
                 hits=sum(v&1 for v in log))
    return traces
