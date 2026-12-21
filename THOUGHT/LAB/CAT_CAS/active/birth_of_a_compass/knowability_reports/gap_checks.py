"""Audit the hypothetical twins, real returns, shortest splits and causal reruns.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_gap.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, filling missing proof cells by generating rivals and new detectors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation columns of unknown size
"""
from copy import deepcopy
from itertools import product
from audit_reference import Lab,value,sid
from gap import discover
from growth import readout,mix


def execute(word,table,twist=None):
    # A missing key rejects an unproved operation. The right sheet is ignored.
    stack = []
    for token in reversed(word):
        if token!='+':
            stack.append((sid(token),0))
        else:
            x,b = stack.pop()
            y,_ = stack.pop()
            stack.append((table[x,y],b^int(twist==(x,y))))
    assert len(stack)==1
    return stack[0]


def audit(lab,r,states):
    m = r['model']
    assert m and r['status']=='certified'
    assert r['activated']==lab.active==list(lab.stocks)
    assert len(lab.answers)==r['reads']<=25000
    assert sum(2*q.count('+') for _,q in lab.answers)==r['operations']<=2000000
    assert max(q.count('+') for _,q in lab.answers)<=128
    n,s = len(states),len(lab.stocks)
    rows = r['steps']
    ids = [value(lab.w,row['sample']) for row in rows]
    assert sorted(ids)==states and ids[:s]==list(range(s))
    assert m['stocks']==list(range(s)) and m['samples']==[row['sample'] for row in rows]
    assert m['lamp']==[int(i==0) for i in ids]
    table = {}
    cursor = 0
    tape = list(lab.answers.items())
    known = s
    for batch,(x,y,i,z,size,lo,hi,mask) in enumerate(r['log'],1):
        assert cursor==lo<hi and max(x,y,i,z)<known and (x,y) not in table
        assert i not in {t for (a,b),t in table.items() if b==y}
        # Negative tests may internally traverse open cells. Replay the whole
        # prefix in both total extensions instead of evaluating on a partial map.
        candidate = {**table,(x,y):i}
        for col in range(known):
            missing = [a for a in range(known) if (a,col) not in candidate]
            used = {candidate[a,col] for a in range(known) if (a,col) in candidate}
            free = sorted(set(range(known))-used)
            for a,b in zip(missing,free,strict=True):
                candidate[a,col] = b
        for (lamp,word),answer in tape[:lo]:
            for twist in (None,(x,y)):
                assert int(execute(word,candidate,twist)==(sid(lamp),0))==answer
        (c,q),bit = tape[lo]
        assert execute(q,{**table,(x,y):i})==(sid(c),0)
        assert execute(q,{**table,(x,y):i},(x,y))==(sid(c),1)
        assert bit==int(size==0 and z==i)
        assert sum(b for _,b in tape[lo:hi])==1 and tape[hi-1][1]
        chain = [x]+list(reversed(range(known,known+size)))+[z]
        for u,v in zip(chain,chain[1:]):
            assert (u,y) not in table and lab.w[ids[y]][ids[u]]==ids[v]
            table[u,y] = v
        for j in range(known,known+size):
            assert rows[j]['batch']==batch and rows[j]['parent']==table[j,y]
        known += size
        assert len(table)==known-s+batch
        (c,q),b = tape[hi-1]
        assert execute(q,table)==(sid(c),0) and b
        cursor = hi
    assert cursor==len(tape) and known==n
    assert len(r['log'])==sum(lab.answers.values())==n*n-n+s
    for i,row in enumerate(rows):
        c,p = row['probe']
        assert {v for v in states if value(lab.w,p,v)==sid(c)}=={ids[i]}
        if i>=s:
            assert lab.answers[c,readout(p,row['sample'])]
        for j,target in enumerate(m['table'][i]):
            assert target==table[i,j]
            a,b = rows[target]['probe']
            assert lab.answers[a,readout(b,mix(row['sample'],rows[j]['sample']))]


def depths(w,states,active):
    # Refine by both argument positions with every reachable partner.
    color = {x:x+1 if x in active else 0 for x in states}
    d = {}
    for k in range(len(states)+1):
        for x,y in product(states,repeat=2):
            if color[x]!=color[y]:
                d.setdefault((x,y),k)
        ids = {}
        new = {}
        for x in states:
            key = (color[x],tuple((color[w[y][x]],color[w[x][y]]) for y in states))
            new[x] = ids.setdefault(key,len(ids))
        if len(ids)==len(set(color.values())):
            break
        color = new
    return d


def causal(w,stocks,states,r,prior,legacy=None):
    active = set(map(sid,stocks))
    dist = depths(w,states,active)
    known,passes,rounds = set(active),{},{}
    ablations,certs = {},[]
    def meaning(probe):
        c,p = probe
        return {x for x in states if value(w,p,x)==sid(c)}
    for i,row in enumerate(r['steps']):
        j = row['parent']
        if j is None:
            passes[i] = rounds[i] = 0
            continue
        x = value(w,row['sample'])
        k = row['probe'][1].index('?')
        assert row['probe'][1].startswith('+'*k) and k>0
        choices = [y for y in states if y not in known and dist.get((x,y))==k]
        known.add(x)
        if not choices or passes.get(j)!=k-1:
            continue
        if k>1:
            if j not in ablations:
                banned = meaning(r['steps'][j]['probe'])
                def deny(probe):
                    return meaning(probe) in (banned,set(states)-banned)
                lab = Lab(w,stocks)
                if legacy is None:
                    alt = discover(lab,stocks,deepcopy(prior),deny=deny)
                else:
                    alt = legacy(lab,deny)
                assert not any(deny(t['probe']) for t in alt['steps'])
                ablations[j] = alt
            alt = ablations[j]
            if alt['status']=='cap':
                continue
            for t in alt['steps']:
                seen = meaning(t['probe'])
                choices = [y for y in choices if (x in seen)==(y in seen)]
            if not choices:
                continue
        passes[i] = k
        rounds[i] = rounds[j]+int(row['batch']!=r['steps'][j]['batch'])
        certs.append([i,j,k,x,choices[0],rounds[i]])
    return dict(depth=max(passes.values()),rounds=max(rounds.values()),certs=certs,
                ablations=[[j,a['status'],a['reads'],a['operations']]
                           for j,a in ablations.items()])
