"""Exact response polynomials, support-preserving switches and a decision bound.

FRAME: readout
OFF-FRAME: retrospective measurement bounds on anonymous binary records
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_filament.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test whether aggregate discoveries survive every shallower experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference on fixed training trajectories
"""
from collections import defaultdict
from fractions import Fraction
from functools import cache

import numpy as np
from latticework import compile_layer,terminal
from verify_latticework import count,walk


@cache
def corners(mask):
    positions = [0]
    signs = [1]
    for bit in range(16):
        if mask>>bit & 1:
            positions += [v|(1<<bit) for v in positions]
            signs += [-v for v in signs]
    return np.array(positions),np.array(signs)


def expand(polys,layer):
    out = [defaultdict(int) for _ in range(16)]
    for terms,(j,a,b) in zip(polys,layer,strict=True):
        # Low branch times (1-x_j), high branch times x_j. Boolean x_j^2=x_j.
        for m,c in terms.items():
            out[a][m] += c
            out[a][m|(1<<j)] -= c
            out[b][m|(1<<j)] += c
    return [{m:v for m,v in q.items() if v} for q in out]


def leading(terms):
    return max((m.bit_count(),m,v) for m,v in terms.items() if v)


def degrees(program,answers):
    polys = [{0:1}]+[{} for _ in range(15)]
    history = []
    for t,layer in enumerate(program['layers'],1):
        polys = expand(polys,layer)
        d,mask,c,s = max((*leading(q),s) for s,q in enumerate(polys) if q)
        assert d<=t
        # A fresh coordinate raises the degree by one.
        j = next(j for j in range(16) if not mask>>j & 1)
        values = terminal(answers[t])
        pred = defaultdict(int)
        for q,v in zip(polys,values,strict=True):
            for m,a in q.items():
                pred[m] += a*v
        f,fm,fc = leading(pred)
        assert f<=d
        for subset,kind,target in [(mask,0,c),(mask|(1<<j),1,c),(fm,2,fc)]:
            ids,signs = corners(subset)
            x = (ids[:,None]>>np.arange(16))&1
            state = np.zeros(len(ids),dtype=int)
            for op in program['layers'][:t]:
                state = walk(state,x,op)
            data = [(state==s),(state==s)*x[:,j],np.array(values)[state]][kind]
            assert int(data@signs)*(-1)**subset.bit_count()==target
        history.append(dict(address=d,readout=d+1,forecast=f,
                            cell=[s,mask,c,j],forecast_term=[fm,fc]))
    return history


def faces(x,y):
    # All alternating faces. Copies with the same word and outcome are
    # interchangeable, so keep the lowest row number per corner.
    words = x@(1<<np.arange(16))
    result = defaultdict(list)
    def extend(bank,items,mask,start):
        for k in range(start,16):
            bit = 1<<k
            joined = {}
            for (base,b),rows in items.items():
                if base & bit:
                    continue
                high = items.get((base+bit,1-b))
                if high:
                    joined[base,b] = rows+high
            if not joined:
                continue
            free = mask+bit
            size = free.bit_count()
            if size>=2:
                for (base,b),rows in joined.items():
                    result[size].append(((bank,free,base,b),rows))
            if size<8 and len(joined)>=2:
                extend(bank,joined,free,k+1)
    for shard in range(2):
        sites = {}
        for i in range(3854*shard,3854*(shard+1)):
            sites.setdefault((int(words[i]),int(y[i])),(i,))
        extend(shard,sites,0,0)
    return result


def inspect(group,x,y,state,pred):
    if not group:
        return dict(total=0,separating=0,priced=0),None
    ids = np.array([indices for _,indices in group])
    change = 1-2*y[ids]
    assert (change.sum(1)==0).all()
    sep = np.zeros(len(group),dtype=bool)
    for a in np.unique(state):
        signed = change*(state[ids]==a)
        sep |= np.any((signed[:,None,:]@x[ids])[:,0,:]!=0,axis=1)
    # A changed Brier sum needs only the moment against the fixed forecast.
    delta = ((4096**2-8192*pred[ids])*change).sum(1)
    assert not np.any((delta!=0)&~sep)
    stats = dict(total=len(group),separating=int(sep.sum()),priced=int((delta!=0).sum()))
    if not sep.any():
        return stats,None
    r = min(np.flatnonzero(sep),key=lambda i:(-abs(int(delta[i])),group[i][0]))
    spec,rows = group[r]
    bank,mask,base,bit = spec
    pos,signs = corners(mask)
    ix = list(rows)
    assert np.array_equal(x[ix]@(1<<np.arange(16)),base+pos)
    assert np.array_equal(1-2*y[ix],(1-2*bit)*signs)
    assert all(i//3854==bank for i in ix)
    stats.update(face=spec,rows=ix,delta=int(delta[r]))
    return stats,ix


def oracle(table):
    # A common next coordinate per address. After committing it, the
    # decoder can use separate, exact fitted child probabilities.
    return [[sum((Fraction(int(z)*int(o),int(z+o)) if z+o else Fraction(0))
                 for z,o in split) for split in state] for state in table.sum(0)]


def decision(x,y,state,record,t,alt,mode):
    informed = []
    relaxed = []
    trial = []
    for labels in (y,alt):
        obs = count(x,labels,state)
        next_op = compile_layer(obs,mode,t)
        if labels is y:
            assert next_op==record['program']['layers'][t]
        route = walk(state,x,next_op)
        q = np.array(terminal(count(x,labels,route)))
        predicted = q[route]
        # Independent check from branch sums alone, even without the next read.
        totals = np.zeros((16,2),dtype=int)
        for a,(j,b,c) in enumerate(next_op):
            totals[b] += obs[:,a,j,0].sum(0)
            totals[c] += obs[:,a,j,1].sum(0)
        assert [round(Fraction(4096*(int(o)+1),int(z+o)+2)) for z,o in totals]==q.tolist()
        cost = int(((predicted-4096*labels)**2).sum())
        assert cost==int((totals[:,0]*q**2+totals[:,1]*(4096-q)**2).sum())
        informed.append(Fraction(cost,4096**2))
        relaxed.append(oracle(obs))
        trial.append(predicted)
    blind = Fraction()
    known = Fraction()
    forced = []
    for a,(u,v) in enumerate(zip(*relaxed,strict=True)):
        lower = min(r+s for r,s in zip(u,v,strict=True))
        blind += lower
        known += min(u)+min(v)
        if lower>min(u)+min(v):
            forced.append(a)
    assert known<=sum(informed) and known<=blind
    old,other = trial
    delta = int(((old-4096*alt)**2).sum()-((old-4096*y)**2).sum())
    assert delta==int((((4096-old)-4096*(1-alt))**2).sum()-(((4096-old)-4096*(1-y))**2).sum())
    return dict(oracle=str(known),blind=str(blind),informed=list(map(str,informed)),
                strict=bool(blind>sum(informed)),forced=forced,delta=delta,
                different_predictions=int((old!=other).sum()))
