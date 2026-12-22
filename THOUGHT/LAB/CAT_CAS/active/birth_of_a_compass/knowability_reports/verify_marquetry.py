"""Independent exact tree search on the full banks after the experiment.

FRAME: readout
OFF-FRAME: aggregate acquisition for bounded binary prediction
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_marquetry.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize observations whose absence excludes every common optimal decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived bits and anonymous aggregate access in software
"""
from fractions import Fraction as F
from functools import cache
from math import lcm

import numpy as np
from marquetry import choose,LOW,COVER,alternate


def direct(bank):
    return {m:sum(n for i,n in enumerate(bank) if i&m==m)
            for m in range(256) if m.bit_count()<=3}


def bound(inventory,banks):
    # Compute full optimal trees from counts by direct recursion on arbitrary
    # partial assignments. A joint search shares decisions but refits each leaf.
    scale = lcm(*(F(v).denominator for b in banks for v in b))
    target = [[int(v*scale) for v in b] for b in banks]
    @cache
    def solve(mask,ones):
        if mask.bit_count()==3:
            items = [i for i in range(256) if i&mask==ones]
            n = sum(inventory[i] for i in items)*scale
            positives = [sum(v[i] for i in items) for v in target]
            single = tuple(F(p*(n-p),(n or 1)*scale) for p in positives)
            return (*single,sum(single))
        opts = []
        for j in range(8):
            b = 1<<j
            if mask&b:
                continue
            a,c = solve(mask+b,ones),solve(mask+b,ones+b)
            opts.append(tuple(i+k for i,k in zip(a,c,strict=True)))
        return tuple(map(min,zip(*opts,strict=True)))
    return solve(0,0)


def price(decision,x,y,invert):
    i,j,k = decision['prefix']
    s = 2*x[:,i]+np.where(x[:,i],x[:,k],x[:,j])
    total = F(0)
    for a,(b,l,h) in enumerate(decision['leaves']):
        take = s==a
        bit = np.zeros(len(x),dtype=int) if b==-1 else x[:,b]
        for v,p in enumerate((l,h)):
            forecasts = F(p)
            if invert:
                forecasts = 1-forecasts
            sub = y[take&(bit==v)]
            pos = int(sub.sum())
            if len(sub):
                assert forecasts==F(pos,len(sub))
            total += pos*(1-forecasts)**2+(len(sub)-pos)*forecasts**2
    return total


def challenge(inventory,total,known,q,w,grant,weights):
    fresh = COVER[q]-known.keys()
    if grant and not fresh-COVER[grant]:
        grant = None
    assert w['grant']==(list(grant) if grant else None)
    match = COVER[grant] if grant else set()
    pivot = min(fresh-match,key=lambda m:(-weights[m],m))
    assert w['focus']==pivot
    if w['status']!='verified':
        assert not w['strict']
        return False
    banks = [list(map(F,b)) for b in w['banks']]
    assert len(banks)==2 and all(len(b)==256 for b in banks)
    assert all(0<=v<=inventory[i] for b in banks for i,v in enumerate(b))
    laws = [direct(b) for b in banks]
    assert all(law[m]==v for law in laws for m,v in known.items())
    assert all(laws[0][m]==laws[1][m] for m in match)
    assert laws[0][pivot]>laws[1][pivot]
    a,b,c = bound(inventory,banks)
    assert [str(a),str(b)]==w['prices'] and str(c)==w['common']
    assert c>=a+b and str(c-a-b)==w['gap'] and w['strict']==(c>a+b)
    for law,after in zip(laws,w['following'],strict=True):
        history = known|{m:law[m] for m in COVER[q]}
        planned = choose(total,history,'live')[0]
        assert planned==(tuple(after) if after else None)
    return w['strict']


def verify(panel,x,y):
    inventory = np.bincount(x@(1<<np.arange(8)),minlength=256).tolist()
    positives = np.bincount(x[y==1]@(1<<np.arange(8)),minlength=256).tolist()
    actual,total = direct(positives),direct(inventory)
    assert panel['inventory']==inventory
    initial = {m:actual[m] for m in LOW}
    assert panel['initial']=={str(k):v for k,v in initial.items()}
    true,mirror,common = bound(inventory,[positives,[n-p for n,p in zip(inventory,positives,strict=True)]])
    assert true==mirror and common==2*true
    links,depth,peak,noise = 0,0,0,0
    scans = {}
    for mode,arm in panel['arms'].items():
        known = initial.copy()
        grant = None
        previous = None
        for item in arm['trace']:
            q,weights,_ = choose(total,known,mode)
            assert list(q)==item['q']
            if mode=='live':
                if previous:
                    grant = alternate(previous,q,known)
                w = item['before']
                valid = challenge(inventory,total,known,q,w,grant,weights)
                links += valid
                depth = (depth+1 if w['grant'] else 1) if valid else 0
                peak = max(peak,depth)
                previous = w
            else:
                assert item['before'] is None
            assert item['reply']=={str(m):actual[m] for m in COVER[q]}
            known.update({m:actual[m] for m in COVER[q]})
        terminal = arm['decision']
        assert choose(total,known,mode)[2]==terminal
        assert F(terminal['price'])==price(terminal,x,y,False)==true
        noise += int(price(terminal,x,1-y,True)!=true)
        scans[mode] = 8+len(arm['trace'])
    return dict(scans=scans,verified=links,depth=peak,noise=noise,optimum=str(true))
