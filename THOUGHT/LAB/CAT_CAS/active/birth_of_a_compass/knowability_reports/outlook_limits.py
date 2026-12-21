"""Inspect delayed credit, transfer semantics and the fixed-corpus ceiling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_outlook.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing delayed credit for self-generated string programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline tasks on real file names, no hardware claim
"""
from collections import Counter
from hashlib import sha256
from fractions import Fraction
import json
from pathlib import Path
from pathlib import PurePosixPath

HERE=Path(__file__).resolve().parent


def apply(op,s):
    # Independent decoder of the installed button order on ASCII file strings.
    if op==0:
        return s.lower()
    if op==1:
        return s.replace('/','.')
    if op==2:
        return s.replace('_',' ')
    if op==3:
        return s.replace('-','_')
    if op==4:
        return s.replace('_','-')
    if op==5:
        return s[:s.rfind('.')] if s.rfind('.')>s.rfind('/') else s
    if op==6:
        return '/'.join(s.split('/')[:-1])
    if op==7:
        return s.upper()
    if op==8:
        return s.split('/')[-1]
    assert op==9
    return s.title()


def program(s,word):
    for op in word:
        s=apply(op,s)
    return s


def verify(row):
    states=[row['source']]
    for i,a,j in row['actions']:
        value=apply(a,states[i])
        if j==len(states):
            assert value not in states
            states.append(value)
        assert states[j]==value
    assert len(states)==row['nodes']
    assert (row['target'] in states)==row['hit']
    assert (program(states[0],row['path'])==row['target'])==row['hit']
    assert row['calls']==len(row['actions'])<=40 and len(row['path'])<=40
    if row['stored']:
        assert program(states[0],row['stored']['word']) in states


def labels(rows):
    counts=Counter()
    for r in rows:
        s=r['similarity']
        p=r['parents']
        if not r['expanded']:
            counts['no expansion']+=1
        for u,delta in zip(r['expanded'],r['credit']):
            counts['expanded']+=1
            if not r['hit']:
                counts['failed labels']+=1
            if delta<=0:
                continue
            counts['positive']+=1
            if not r['hit']:
                counts['failed positive']+=1
            best_child=max(s[i] for i,k in enumerate(p) if k==u)
            counts['longer better']+=int(best_child-s[u]<delta)
            v=r['witness'][u]
            while p[v]!=u:
                v=p[v]
            counts['first step up']+=int(s[v]>s[u])
            counts['first step down']+=int(s[v]<s[u])
            counts['first step flat']+=int(s[v]==s[u])
    return counts


def apparent_barriers(train):
    # Retrospective, restricted to the live training graphs. Never a fit.
    def similarity(x,y):
        def part(a,b):
            n=sum((Counter(a)&Counter(b)).values())
            return Fraction(n,max(1,len(a)+len(b)))
        return (part(x,y)+part(list(zip(x,x[1:])),list(zip(y,y[1:])))) if x!=y else Fraction(1)

    c=Counter()
    for r in train:
        names=[r['source']]
        edges={}
        for i,a,j in r['actions']:
            if j==len(names):
                names.append(apply(a,names[i]))
            edges.setdefault(i,set()).add(j)
        for i,neighbors in edges.items():
            goals={}
            for k in neighbors:
                for j in edges.get(k,()):
                    if i!=j and j not in neighbors:
                        goals.setdefault(j,set()).add(k)
            for j,mids in goals.items():
                c['two steps']+=1
                x,z=names[i],names[j]
                initial=similarity(x,z)
                if max(similarity(names[k],z) for k in mids)>=initial:
                    continue
                c['apparent']+=1
                direct=[apply(a,x) for a in range(10)]
                c['checks']+=10
                if z in direct:
                    c['direct']+=1
                    continue
                possible=[v for v in direct if z in [apply(a,v) for a in range(10)]]
                c['checks']+=100
                if max(similarity(v,z) for v in possible)>=initial:
                    c['bypass']+=1
                else:
                    c['required']+=1
    print('alternate goals',c)
    assert c['apparent']==22 and c['direct']==16 and c['bypass']==6 and not c['required']


def main():
    assert __debug__
    raw=(HERE/'outlook_stream.jsonl').read_bytes()
    assert sha256(raw).hexdigest()=='6fe6dd531cfee0c6ac12e2d507e1720f4783347fcf09fb59f9f7a83fe6f70ec2'
    rows=list(map(json.loads,raw.splitlines()))
    for r in rows:
        verify(r)
    def subset(arm,stage):
        return [r for r in rows if (r['arm'],r['stage'])==(arm,stage)]
    train=subset('live','learn')
    held=subset('live','held')
    pool=[r['source'] for r in train+held]
    assert len(set(pool))==384 and len(rows)==2703
    assert labels(train)['first step up']==labels(train)['positive']==172
    apparent_barriers(train)
    print('train',labels(train),'held',labels(held))
    for name in sorted({r['arm'] for r in rows}):
        a,b=subset(name,'learn'),subset(name,'held')
        print(name,'totals train and held',[[sum(r[k] for r in items)
            for k in ('hit','calls','execution','restored','embeddings')] for items in (a,b)])
        assert [r['source'] for r in a+b]==pool
        print('same hits / same traces',sum(x['hit']==y['hit'] for x,y in zip(b,held)),
              sum(x['trace']==y['trace'] for x,y in zip(b,held)))
    expanded=subset('live','ablate')
    print('controls',len(expanded),sum(r['calls']+r['execution'] for r in expanded))
    for r in expanded:
        if not r['survive']:
            continue
        i,j=r['line']
        first=train[j]['stored']['word']
        other=r['stored']['word']
        assert train[j]['prior']==i
        original=train[i]['stored']['word']
        assert len(first)>len(original) and first[:len(original)]==original
        differences=sum(program(s,first)!=program(s,other) for s in pool)
        uses=[b['index'] for b in train if b['prior']==j]
        print('edge',i,j,'programs',first,other,'differ',differences,'later uses',uses)
    # A missed goal for each of the three exact held-out failures has a short witness.
    for r in held:
        if r['hit']:
            continue
        p=PurePosixPath(r['source'])
        word=[8,5,7] if p.stem.upper()==r['target'] else [8,5,0]
        assert program(r['source'],word)==r['target']
        print('miss',p,word,'reused',train[r['prior']]['stored']['word'])


if __name__=='__main__':
    main()
