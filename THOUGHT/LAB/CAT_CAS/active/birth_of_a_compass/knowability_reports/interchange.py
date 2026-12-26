"""Grow a telemetry language by net repairs, without access to the model or replay service.

FRAME: readout
OFF-FRAME: cross-generation behavioral equivalence in software
CARRIER: catalytic_tape
REPRO: bash interchange.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an experiment for checking reversible model deployment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace interface, no hardware or general equivalence claim
"""
from itertools import combinations_with_replacement, product

import numpy as np

WIDTH = 24
EPS = 1e-12


def order(scores):
    return np.argsort(-scores, axis=1, kind='stable')


def truth(y, rank, count=1):
    return np.take_along_axis(y,rank[:,:count],axis=1).any(axis=1)


def priority(x):
    return np.abs(x).max(axis=2)


def assess(x,y):
    scores = priority(x)
    rows = np.arange(len(y))
    hit = y[rows, scores.argmax(axis=1)]
    # Twice the within-bundle rank sum above negatives, ignoring the
    # label-dependent but score-independent positive vs positive total.
    pairs = scores[:,:,None] - scores[:,None,:]
    wins = ((pairs>0).sum(axis=2)*2+(pairs==0).sum(axis=2))[y].sum()
    return (int(hit.sum()),int(wins)),hit


def compute(reg,expr):
    op,i,j,flip,top_i,top_j = expr
    a,b = reg[i],reg[j]
    if flip&1:
        a = top_i - np.abs(a)
    if flip&2:
        b = top_j - np.abs(b)
    if op==0:
        return a+b
    if op==1:
        return a-b
    if op==2:
        return a*b
    if op==4:
        a,b = b,a
    return a/np.maximum(np.abs(b),EPS)


def grow(columns,labels):
    reg = list(columns)
    counts = [assess(x,labels) for x in reg]
    raw = max(range(len(reg)),key=lambda i:counts[i][0])
    (hits,_),chosen = counts[raw]
    log = dict(raw=raw,raw_hits=hits,attempts=0,steps=[],code=[])
    for depth in range(3):
        maxima = [float(np.abs(x).max()) for x in reg]
        best = (-1,-1)
        for i,j in combinations_with_replacement(range(len(reg)),2):
            if depth and j!=len(reg)-1:
                continue
            for op,flip in product(range(5),range(4)):
                expr = [op,i,j,flip,maxima[i] if flip&1 else 0.,maxima[j] if flip&2 else 0.]
                x = compute(reg,expr)
                log['attempts'] += 1
                score,mask = assess(x,labels)
                if score>best:
                    best,body,pick = score,expr,mask
        log['steps'].append(dict(candidate=body,hits=best[0],
                recovered=int((~chosen & pick).sum()),lost=int((chosen & ~pick).sum())))
        if best[0]<=hits:
            break
        hits,chosen = best[0],pick
        reg.append(compute(reg,body))
        log['code'].append(body)
    if log['attempts']>1000:
        raise ValueError('exhausted search cap')
    return log


def layers(columns,model):
    reg = list(columns)
    out = [priority(reg[model['raw']])]
    for expr in model['code']:
        reg.append(compute(reg,expr))
        out.append(priority(reg[-1]))
    return out


def select(a,y,b,v):
    result = grow(a,y)
    result['validation'] = [int(truth(v,order(z)).sum()) for z in layers(b,result)]
    result['depth'] = int(np.argmax(result['validation']))
    return result


def features(columns,model):
    ranks = layers(columns,model)
    z = ranks[model['depth']]
    def fractional(x):
        return 1.-np.argsort(order(x),axis=1)/(WIDTH-1)
    return np.stack((fractional(z),z/np.maximum(EPS,z.max(axis=1,keepdims=True)),
                     fractional(ranks[0])),axis=-1).reshape(-1,3)


def expert(columns):
    z,_,norm,_,cond,weight = columns
    gap = np.maximum(EPS, .5-np.abs(z-np.rint(z)))
    return dict(near=priority(1/gap),scaled=priority(norm/gap),
                condition=priority(norm*cond/gap),column=priority(norm*weight/gap))


def calibrate(a,y,b,v):
    prod,valid = expert(a),expert(b)
    scores = {k:int(truth(y,order(prod[k])).sum()+truth(v,order(valid[k])).sum()) for k in prod}
    return max(scores,key=scores.get),scores


def wire(model,use_head):
    codes = model['code'][:model['depth']]
    # Fixed-point float transport by splitting arbitrary IEEE doubles
    # into their four unsigned 16-bit words would exceed the wire.
    # Use two uint32 halves per scale. Pack operator and indices in one word.
    fields = [model['raw'],len(codes),int(use_head)]
    for op,i,j,flip,s,t in codes:
        fields.append(op+8*i+128*j+2048*flip)
        fields.extend(np.array([s,t],dtype='<f8').view('<u4').tolist())
    return fields


def decode(fields):
    raw,n,flag = fields[:3]
    codes = []
    for pos in range(3,3+5*n,5):
        k = fields[pos]
        s,t = np.array(fields[pos+1:pos+5],dtype='<u4').view('<f8').tolist()
        codes.append([k%8,(k//8)%16,(k//128)%16,k//2048,s,t])
    return dict(raw=raw,code=codes,depth=n),bool(flag)
