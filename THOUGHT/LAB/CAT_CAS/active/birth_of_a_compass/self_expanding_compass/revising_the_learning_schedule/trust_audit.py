"""Independently reconstruct the shadow forecasts, loss windows and choices in each test.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from copy import deepcopy
from math import isclose
import sys

import numpy as np

from records import check,read,LEARN,digest,LIMIT
from plans import duration,GATES,unpack,compress,CALIBRATION
from receipt_audit import inspect,verify_trial,physical,generate,tasks


def switches(predictions,original,gate):
    H,C,bits,initial = predictions.T.astype(np.int64)
    check(np.all(initial==int(original)),"Wrong fallback model")
    # Factorized paired squared error from Revision.difference.
    net = (C-H)*(C+H-510*bits)
    n,bias = GATES[gate]
    if n:
        # Use an exclusive prefix with a shifted copy for expirations.
        path = np.cumsum(net-bias)
        trail = np.r_[0,path[:-1]]
        trail[n:] -= np.r_[0,path[:-n-1]]
        return np.where(trail==0,initial,trail>0)
    return initial


def check_gate(row,design,logs):
    key,gate,mode = design
    if mode in ("stay","online"):
        return None
    raw = unpack(row["predictions"])
    check(digest(raw)==row["shadow"],"Changed forecast")
    pred = np.frombuffer(raw,dtype=np.uint8).reshape(-1,4)
    start = duration(key)
    check(len(pred)==LIMIT-start and np.array_equal(pred[:,2],logs[1][start:]),"Different observations")
    vote = switches(pred,bool(row["idx"]),gate)
    if mode=="fixed" or not row["rival"]:
        vote.fill(0)
    check(np.array_equal(vote,np.frombuffer(unpack(row["votes"]),dtype=np.uint8)),"Invalid switch")
    return vote


def confirm(row,design,log,training=False):
    # Independent scalar propagation. Never use the filter implementation.
    key,gate,mode = design
    start = duration(key)
    arms = row["orders"]
    rival = row["options"][row["rival"]]
    m = rival["model"]
    z = m["w"]*6
    E = [[x/63 for x in r] for r in m["e"]]
    C = [x/63 for x in row["options"][0]["model"]["e"][0]]
    k = len(E)
    T = [[((z-1)*(i==j)+a/sum(r))/z for j,a in enumerate(r)] for i,r in enumerate(m["q"])]
    rates = list(zip(*E,strict=True))

    def observe(p,j,b):
        weighted = [x*(q if b else 1-q) for x,q in zip(p,rates[j],strict=True)]
        total = sum(weighted)
        return [sum(x*t[i] for x,t in zip(weighted,T,strict=True))/total for i in range(k)]

    def score(p,j):
        return sum(x*q for x,q in zip(p,rates[j],strict=True))

    def value(p,j):
        h = score(p,j)
        if mode=="immediate":
            return h
        v = h
        for b,a in ((1,h),(0,1-h)):
            q = observe(p,j,b)
            v += a*max(score(q,i) for i in range(6))
        return v

    n = start-390*(1,3,6)[key//3]
    p = [1/k]*k
    for a,b in zip(CALIBRATION[n*3//4:n],log[1][start-n//4:start],strict=True):
        p = observe(p,a,int(b))
    check(max(abs(x-y) for x,y in zip(p,rival["end"],strict=True))<1e-10,"Changed calibration")
    votes = unpack(row["votes"])
    seen = bytearray()
    decisions = 0
    stationary = max(range(6),key=C.__getitem__)
    for i,(a,b) in enumerate(zip(log[0][start:].tolist(),log[1][start:].tolist(),strict=True)):
        j = arms.index(a)
        seen.extend((round(255*score(p,j)),round(255*C[j]),b,int(bool(row["idx"]))))
        if i<24 or i%257==0:
            if votes[i]:
                values = [value(p,u) for u in range(6)]
                check(values[j]+1e-10>=max(values),"Incorrect temporal choice")
            else:
                check(C[j]==C[stationary],"Incorrect constant choice")
            decisions += 1
        p = observe(p,j,b)
    check(max(abs(x-y) for x,y in zip(p,row["final"],strict=True))<1e-10,"Changed terminal state")
    check(row["shadow"]==digest(seen),"Different forecasts")
    pred = np.frombuffer(seen,dtype=np.uint8).reshape(-1,4)
    if training:
        h,c,y,_ = pred.T.astype(np.int64)
        errors = []
        for r in range(len(GATES)):
            vote = switches(pred,bool(row["idx"]),r)
            errors.append(int(np.sum((np.where(vote,h,c)-255*y)**2)))
        check(errors==row["risks"],"Incorrect trial prediction scores")
    return len(pred),decisions


def development(pin):
    result = read("experience.holo",pin,LEARN)
    d = result["data"]
    n = actions = 0
    key,gate = d["selection"]["proposal"]
    # Reproduce every input to the trust search on the selected duration.
    tests = d["selection"]["diagnosis"]["tests"]
    j = next((j for j,x in enumerate(tests) if x[0]==key),None)
    trial = [r[j] for r in d["more"]] if j is not None else [r[0] for r in d["initial"]]
    for r in trial:
        design = [key,0,"policy"]
        log = inspect(r,design,result["reader"])
        f,a = confirm(r,design,log,training=True)
        n += f
        actions += a
    return dict(forecasts=n,decisions=actions)


def attacks(source,bill,task,plans,spec):
    world = generate(*task)
    rows = [source[k] for k in plans]
    designs = list(plans.values())
    real = rows[0]
    design = designs[0]
    log = inspect(real,design,spec)
    count = 0

    def reject(action,*args):
        nonlocal count
        try:
            action(*args)
        except ValueError:
            count += 1
            return
        raise ValueError("Accepted corrupted record")

    for key in ("charged","visits","width"):
        forged = dict(bill)
        forged[key] += 1
        reject(verify_trial,world,rows,designs,forged,spec)
    for key in ("votes","predictions","log"):
        bits = bytearray(unpack(real[key]))
        bits[-1] ^= 1
        forged = {**real,key:compress(bits)}
        if key=="log":
            reject(verify_trial,world,[forged,*rows[1:]],designs,bill,spec)
        else:
            reject(check_gate,forged,design,log)
    forged = deepcopy(real)
    forged["orders"][1] = forged["orders"][0]
    reject(inspect,forged,design,spec)
    t = world["placements"][0]
    world["mapping"][t] ^= 1
    reject(physical,world)
    return count


if __name__=="__main__":
    print(development(*sys.argv[1:]))
