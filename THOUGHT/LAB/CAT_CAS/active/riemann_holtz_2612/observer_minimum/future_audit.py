"""Explicit tuple paths, state sets and independent trace accounting.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B future.py --verify
"""
from itertools import product
from discover_audit import minimum
from source_silence import alternatives
from future_cases import run,witness

WORDS=[[w[::-1] for w in product(range(4),repeat=d)] for d in range(6)]


def check_limits():
    # An exact-word lamp at each possible missing word. Only that
    # word can finish in the accepting state, which has no return.
    count=steps=0
    for layer in WORDS:
        for w in layer:
            sink=len(w)+1
            g=[[sink]*4 for _ in range(sink+1)]
            for j,a in enumerate(w):
                g[j][a]=j+1
            b=[0]*len(g)
            b[len(w)]=1
            assert minimum(g,b)[0]==len(g)<=7
            assert run(g,w)==len(w) and run(g,(0,)+w)!=len(w)
            for j,a in enumerate(w):
                assert [(s,k) for s,row in enumerate(g) for k,t in enumerate(row) if t==j+1]==[(j,a)]
            count+=1
            steps+=len(w)
    assert (count,steps)==(1365,6372)
    # Also force the 1024 distinct six-letter endings that start
    # with the second history. One terminal observation covers at
    # most one such ending even if arbitrarily long probes are legal.
    required={w for layer in WORDS for w in layer}
    for w in WORDS[5]:
        target=(0,)+w
        g=alternatives(target)
        assert len(g)==7 and run(g,target)==6 and run(g,w)!=6
        for i,row in enumerate(g):
            for a,v in enumerate(row):
                overlap=target[:i]+(a,)
                while not target[:len(overlap)]==overlap:
                    overlap=overlap[1:]
                assert v==len(overlap)
        required.add(target)
    assert required=={p+w for p in ((),(0,)) for layer in WORDS for w in layer}
    assert len(required)==2389 and sum(map(len,required))==12516


def verdict(device):
    g,b,p,q=device
    reached={0}
    for _ in g:
        reached.update(v for s in list(reached) for v in g[s])
    assert len(reached)==len(g)<=21
    x,y=run(g,p),run(g,q)
    n,dist=minimum(g,b)
    w=witness(device)
    assert (w is None)==(tuple(sorted((x,y))) not in dist)
    # Refine the entire table simultaneously. Track the first separation.
    labels=b
    d=0
    while True:
        if labels[x]!=labels[y]:
            assert w is not None and len(w)==d
            break
        rows=[(b[i],*(labels[v] for v in row)) for i,row in enumerate(g)]
        if len(set(rows))==len(set(labels)):
            assert w is None and len(set(labels))==n
            break
        labels=list(map(rows.index,rows))
        d+=1
    return -1 if w is None else len(w),n,x==y


def audit(device,m):
    g,b,p,q=device
    t=[0,0,0,0,2166136261]
    ref=None
    fallback=False

    def record(kind,k,z):
        t[0]+=1
        for v in [kind*2**28+k,z]:
            t[4]=((t[4]^v)*16777619)%2**32
        return z

    def ask(path,kind=0):
        nonlocal ref
        x=run(g,path)
        key=1
        for a in reversed(path):
            key=key*4+a
        t[1]+=len(path)
        if kind==7:
            return record(kind,key,x)
        if kind==4:
            t[3]+=1
            return record(kind,key,x==ref)
        t[2]+=1
        if kind==3:
            ref=x
        return record(kind,key,b[x])

    def sweep(layers):
        return all(ask(p+w)==ask(q+w) for layer in layers for w in layer)

    def dfs(w):
        if len(w)==5:
            return sweep([[w]])
        z=ask(p+w,3)
        return ask(q+w,4) or (z==ask(q+w) and all(dfs(w+(a,)) for a in range(4)))

    def diversity():
        root=ask(p)
        if root!=ask(q):
            return False
        vals={():root}
        profiles=set()
        for d in range(1,5):
            for w in WORDS[d-1]:
                profile=[vals[w]]
                for a in range(4):
                    v=w+(a,)
                    vals[v]=ask(p+v)
                    if vals[v]!=ask(q+v):
                        return False
                    profile.append(vals[v])
                profiles.add(tuple(profile))
            if len(profiles)+d>=8:
                return True
        return sweep([WORDS[5]])

    def closure(indexed):
        nonlocal fallback
        groups=[{v} for v in range(len(g))]
        seen=[]
        todo=[()]
        for w in todo:
            if indexed:
                if not w:
                    x,y=ask(p,7),ask(q,7)
                else:
                    x,y=[record(6,4*v+w[-1],g[v][w[-1]]) for v in (run(g,p+w[:-1]),run(g,q+w[:-1]))]
                    t[1]+=2
                t[3]+=1
                if y in groups[x]:
                    continue
                t[2]+=2
                if record(5,x,b[x])!=record(5,y,b[y]):
                    return False
            else:
                if len(w)==5:
                    if not sweep([[w]]):
                        return False
                    continue
                z=ask(p+w,3)
                if ask(q+w,4):
                    continue
                for j,path in enumerate([p+w,q+w]):
                    if j and ask(path,3)!=z:
                        return False
                    if not any(ask(prev,4) for prev in seen):
                        if len(seen)==16:
                            fallback=True
                            return sweep(WORDS)
                        seen.append(path)
                x,y=run(g,p+w),run(g,q+w)
                if y in groups[x]:
                    continue
            merged=groups[x]|groups[y]
            for v in merged:
                groups[v]=merged
            todo.extend(w+(a,) for a in range(4))
        return True

    if m in (0,4):
        ask(p,3)
        ok=ask(q,4) or (m==4 and sweep(WORDS))
    elif m==1:
        ok=ask(p)==ask(q)
    elif m in (2,3):
        ok=sweep(WORDS if m==2 else WORDS[::-1])
    elif m==5:
        ok=dfs(())
    elif m==7:
        ok=diversity()
    else:
        ok=closure(m==8)
    return int(ok),t,fallback
