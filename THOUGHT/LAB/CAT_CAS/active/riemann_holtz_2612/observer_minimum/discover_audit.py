"""Audit from raw model bytes, reachable products and independent split paths.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B discover.py --verify
"""
from itertools import combinations
from bend_audit import generator
from discover_cases import N


def run(graph,s,w):
    for a in w:
        s=graph[s][a]
    return s


def minimum(graph,bits):
    # Reverse distinguishability from all output conflicts. Nothing
    # in this check uses the learner's test vocabulary or handles.
    pairs=list(combinations(range(len(graph)),2))
    witness={(i,j):() for i,j in pairs if bits[i]!=bits[j]}
    while True:
        before=len(witness)
        for i,j in pairs:
            if (i,j) in witness:
                continue
            for a,(u,v) in enumerate(zip(graph[i],graph[j])):
                key=tuple(sorted((u,v)))
                if key in witness:
                    witness[i,j]=(a,)+witness[key]
                    break
        if before==len(witness):
            break
    for (i,j),w in witness.items():
        assert bits[run(graph,i,w)]!=bits[run(graph,j,w)]
    classes=sum(all((j,i) in witness for j in range(i)) for i in range(len(graph)))
    return classes,witness


def decode(row):
    def unpack(start,n):
        data=b''.join(x.to_bytes(4,'little') for x in row[start:start+(n+3)//4])
        assert not any(data[n:])
        return list(data[:n])
    assert len(row)==47 and row[7]==1105
    return unpack(15,85),unpack(37,N),unpack(42,N)


def replay(graph,bits,reset,local):
    # Use explicit decision paths, finding the first divergence of
    # two paths instead of ascending the compact parent array.
    items=[w+ext for w in reset for ext in [[],[0],[1],[2],[3]]]
    states=[run(graph,0,w) for w in items]
    cost=[0,0,2166136261]
    def read(i,word,code):
        v=bits[run(graph,states[i],word)]
        cost[0]+=1
        cost[1]+=len(items[i])+len(word)
        for k in (256*i+code,v):
            cost[2]=((cost[2]^k)*16777619)&0xffffffff
        return v
    ids=[read(i,(),0) for i in range(85)]
    paths=[[(1,v)] for v in (0,1)]
    words=[None,()]
    events=[]
    while True:
        conflict=next(((i,j,a) for i in range(0,85,5) for j in range(0,i,5)
                       if ids[i]==ids[j] for a in range(4) if ids[i+a+1]!=ids[j+a+1]),None)
        if not conflict:
            break
        i,j,a=conflict
        x,y=ids[i+1+a],ids[j+1+a]
        (t,b),(u,c)=next((v,w) for v,w in zip(paths[x],paths[y]) if v!=w)
        assert t==u and b!=c
        word=(a,)+words[t]
        values={k:read(k,word,t*4+a) for k,f in enumerate(ids) if not local or f==ids[i]}
        assert values[i]!=values[j]
        hits=0
        for f in range(len(paths)):
            group=[k for k in values if ids[k]==f]
            if len({values[k] for k in group})<2:
                continue
            p,q=[next(k for k in group if k%5==0 and values[k]==v) for v in (0,1)]
            assert ids[p]==ids[q] and bits[states[p]]==bits[states[q]]
            # Removing this discriminator at this cut leaves one
            # representation with two incompatible future outputs.
            assert all(bits[run(graph,states[z],words[r])]==v for r,v in paths[f] for z in (p,q))
            new=len(paths)
            assert new<N
            paths.append(paths[f]+[(new,1)])
            paths[f]=paths[f]+[(new,0)]
            words.append(word)
            for k in group:
                if values[k]:
                    ids[k]=new
            hits+=1
            events.append([p//5,q//5,''.join(map(str,word))])
        assert hits
    rep=[0]*N
    for i in range(0,85,5):
        rep[ids[i]]=i
    for i in range(0,85,5):
        if rep[ids[i]]!=i:
            ids[i+1:i+5]=[0]*4
    out=[path[0][1] for path in paths]+[0]*(N-len(paths))
    return (ids,rep,out),cost,events


def audit(device,rows,rng,broken):
    graph,bits,reset=device
    starts=[run(graph,0,w) for w in reset]
    assert (set(starts)==set(range(len(graph))))!=broken
    size,diff=minimum(graph,bits)
    streams=[[next(rng)&3 for _ in range(64)] for _ in range(N)]
    stats=[]
    for row in rows:
        d,order,local,n,reads,letters,digest,outputs,errors=row[:9]
        flip=order==2
        paths=reset[::-1] if flip else reset
        model,cost,events=replay(graph,bits,paths,local)
        assert decode(row)==model and [reads,letters,digest]==cost and n==len(events)+2
        labels,rep,out=model
        start=starts[::-1] if flip else starts
        mismatches=0
        if not broken:
            assert n==size and set(labels[::5])==set(range(n))
            physical={s:labels[5*i] for i,s in enumerate(start)}
            assert all(labels[5*i]==physical[s] for i,s in enumerate(start))
            for s,r in physical.items():
                assert out[r]==bits[s]
                assert labels[rep[r]+1:rep[r]+5]==[physical[t] for t in graph[s]]
            for i,j in combinations(range(len(graph)),2):
                assert (physical[i]!=physical[j])==((i,j) in diff)
        else:
            assert n==2 and size==7 and set(start)=={0,1}
        for h,s in enumerate(start):
            k=labels[5*h]
            mismatches+=bits[s]!=out[k]
            for a in streams[16-h if flip else h]:
                s=graph[s][a]
                k=labels[rep[k]+a+1]
                mismatches+=bits[s]!=out[k]
        assert mismatches==errors and bool(errors)==broken
        times=[(a<<32)+b for a,b in zip(row[9:15:2],row[10:15:2])]
        assert min(times)>0
        stats.append(dict(order=order,local=local,reads=reads,letters=letters,ticks=times,
                          errors=errors,splits=events))
    assert len(stats)==6 and {(r['order'],r['local']) for r in stats}=={(i,j) for i in range(3) for j in range(2)}
    return dict(states=len(graph),classes=size,collapsed=size>len(set(bits)),runs=stats)
