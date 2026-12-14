"""Induce and filter rival predictive states from a tape of the controller's own paid binary replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from itertools import product
from random import Random

import numpy as np

from apparatus import check,SURVEY,CAL,TRAIN,START,ORDERS

WINDOWS = (1,2,4,8)
# A rule restricts the window family, maximum partition count, and
# complexity charge per extra state, in millionths of Brier cost.
SUBSETS = (WINDOWS,(1,2),(2,4),(4,8),(1,),(2,),(4,),(8,))
PENALTY = (0,250,1000,3000)
RULES = list(product(range(len(SUBSETS)),range(2,5),range(len(PENALTY))))


def survey():
    rng = Random(656207)
    return [arm for _ in range(6) for arm in rng.sample(range(len(ORDERS)),len(ORDERS))
            for _ in range(6)]


def balanced(batches,seed):
    rng = Random(seed)
    return [x for _ in range(batches) for x in rng.sample(range(6),6)]


INITIAL = survey()
CALIBRATION = balanced(CAL//6,738512)
FUTURE = balanced((CAL-TRAIN)//6,629150)


def select_orders(bits):
    check(len(bits)==SURVEY and set(bits)<={0,1},"Unexpected survey")
    groups = [[] for _ in ORDERS]
    for pos in range(0,SURVEY,6):
        groups[INITIAL[pos]].append(sum(bits[pos:pos+6]))
    hits = [sum(z) for z in groups]
    # Leave room for bursty orders even when their overall hit
    # rate is lower. The first two are selected on frequency alone.
    useful = [12*sum(u*u for u in z)-h*h for h,z in zip(hits,groups,strict=True)]
    ids = sorted(range(len(groups)),key=lambda j:-hits[j])[:2]
    return ids+sorted((j for j in range(len(groups)) if j not in ids),key=lambda j:-useful[j])[:4]


def fit(blocks,w,k):
    # Cluster vectors of paid counts. No source identity, number of
    # sources or assumed change rate enters the clustering.
    samples = blocks.reshape(-1,w,6).sum(axis=1)
    centers = [samples[0]]
    for _ in range(1,k):
        d = ((samples[:,None,:]-np.array(centers))**2).sum(axis=2).min(axis=1)
        if not d.max():
            return None
        centers.append(samples[d.argmax()])
    previous = None
    for _ in range(24):
        dist = ((samples[:,None,:]-np.array(centers))**2).sum(axis=2)
        labels = dist.argmin(axis=1)
        counts = np.bincount(labels,minlength=k)
        if not counts.min():
            return None
        if np.array_equal(previous,labels):
            break
        totals = np.array([samples[labels==s].sum(axis=0) for s in range(k)])
        centers = totals/counts[:,None]
        previous = labels
    edges = np.ones((k,k),dtype=int)
    np.add.at(edges,(labels[:-1],labels[1:]),1)
    response = np.clip(np.rint(63*(totals+1)/(counts[:,None]*w+2)),1,62).astype(int)
    jumps = np.maximum(1,np.rint(127*edges/edges.sum(axis=1,keepdims=True))).astype(int)
    return dict(w=w,e=response.tolist(),q=jumps.tolist())


class Filter:
    def __init__(self,model):
        self.E = np.array(model["e"],dtype=float)/63.
        k = len(self.E)
        self.p = np.full(k,1./k)
        self.T = np.array(model["q"],dtype=float)
        self.T /= self.T.sum(axis=1,keepdims=True)
        self.T = np.eye(k)+(self.T-np.eye(k))/(6*model["w"])
        self.yes = self.E.T
        self.no = 1.-self.yes
        self.next = self.T@self.E
        self.step = np.stack((self.no,self.yes))[:,:,:,None]*self.T

    def act(self,two=True):
        current = self.p@self.E
        if two:
            # Joint masses already include the chance of each observation.
            first = (self.yes*self.p)@self.next
            second = (self.no*self.p)@self.next
            value = current+first.max(axis=1)+second.max(axis=1)
        else:
            value = current
        a = int(value.argmax())
        return a,float(current[a])

    def update(self,a,bit):
        nxt = self.p@self.step[bit,a]
        self.p = nxt/nxt.sum()

    def predict(self,actions,bits):
        error = 0.
        for a,bit in zip(actions,bits,strict=True):
            p = self.p@self.yes[a]
            error += (p-bit)**2
            self.update(a,bit)
        return round(10**9*float(error)/len(bits))


def candidates(bits):
    check(len(bits)==CAL and set(bits)<={0,1},"Bad calibration")
    table = np.zeros((TRAIN//6,6),dtype=int)
    for i,bit in enumerate(bits[:TRAIN]):
        table[i//6,CALIBRATION[i]] = bit
    options = []
    for w,k in [(1,1),*product(WINDOWS,(2,3,4))]:
        model = fit(table,w,k)
        if model is None:
            continue
        reader = Filter(model)
        score = reader.predict(CALIBRATION[TRAIN:],bits[TRAIN:])
        options.append(dict(model=model,cost=score,end=reader.p.tolist()))
    return options


def winner(options,rule):
    windows,limit,penalty = rule
    valid = []
    for i,r in enumerate(options):
        k = len(r["model"]["e"])
        if k==1 or (k<=limit and r["model"]["w"] in SUBSETS[windows]):
            valid.append((r["cost"]+1000*PENALTY[penalty]*(k-1),k,i))
    return min(valid)[-1]


def rebuild(candidate):
    r = Filter(candidate["model"])
    r.p = np.array(candidate["end"])
    check(abs(r.p.sum()-1)<1e-10 and r.p.min()>=0,"Invalid posterior")
    return r


def score_rules(dev):
    values = []
    for rule in RULES:
        chosen = [winner(r["models"],rule) for r in dev]
        loss = sum(r["later"][i] for r,i in zip(dev,chosen,strict=True))
        values.append([loss,list(rule),chosen])
    return min(values),values
