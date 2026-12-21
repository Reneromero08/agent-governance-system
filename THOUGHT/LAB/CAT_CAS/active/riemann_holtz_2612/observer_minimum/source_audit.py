"""Reconstruct the experiments from explicit words. Verify all continuations.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B source.py --verify
"""
from itertools import product
from functools import lru_cache
from discover_audit import run,minimum

LETTERS=range(4)


def code(w):
    return 4**len(w)+sum(a*4**i for i,a in enumerate(w))


@lru_cache(None)
def order(length,mode,prefer):
    # Numeric order in the guest varies the first action fastest.
    words=[w[::-1] for w in product(LETTERS,repeat=length)]
    if mode==1:
        return words[::-1]
    if mode==2:
        return sorted(words,key=lambda w:len(set(w))!=1)
    if mode==3:
        return [tuple(a^prefer for a in w) for w in words]
    return words


def replay(graph,bits,mode,transcript=None):
    # No hidden data enters the choice of probes. Reconstruct decisions
    # with explicit root-to-leaf paths instead of split-parent arithmetic.
    calls=actions=0
    digest=2166136261
    def ask(p,q=()):
        nonlocal calls,actions,digest
        answer=bits[run(graph,0,p+q)]
        assert len(p)<=15 and len(q)<=15
        calls+=1
        actions+=len(p)+len(q)
        for v in (code(p),code(q),answer):
            digest=((digest^v)*16777619)&0xffffffff
        if transcript is not None:
            transcript.append((p,q,answer))
        return answer
    records=[]
    logs=[]
    def record(w,detail):
        records.extend([code(w) if w else 0,detail,calls,actions])
    p0=ask(())
    first=next((w for depth in range(1,7) for w in order(depth,mode,0) if ask(w)!=p0),())
    record(first,0)
    if not first:
        return [1,calls,actions,digest],[p0*4096]+[0]*6,records,logs
    prefer=first[0] if mode==3 else 0
    access=[(),first]
    paths=[[(1,p0)],[(1,1-p0)]]
    tests=[(),()]
    edges=[]
    def classify(w):
        k=0
        for j in range(2,len(paths)+1):
            # Tests introduced sequentially only refine the current leaf.
            f,bit=owners[j-1]
            if k==f and ask(w,tests[j-1])==bit:
                k=j-1
        return k
    owners=[None,(0,1-p0)]
    def advance(i,w):
        for a in w:
            i=edges[4*i+a]
        return i
    def find(n):
        for depth in range(2,9-n):
            for i in (reversed(range(n)) if mode else range(n)):
                for w in order(depth,mode,prefer):
                    pos=4*i+w[0]
                    if access[edges[pos]]==access[i]+w[:1]:
                        continue
                    pred=advance(i,w)
                    actual=classify(access[i]+w)
                    if pred!=actual:
                        (s,x),(t,y)=next((a,b) for a,b in zip(paths[pred],paths[actual]) if a!=b)
                        assert s==t and x!=y
                        return w,pos,s
    while True:
        n=len(access)
        for i in range(len(edges),n*4):
            edges.append(classify(access[i//4]+(i%4,)))
        found=find(n)
        if not found:
            record((),0)
            break
        w,pos,s=found
        record(w,s*32+pos)
        p=access[pos//4]+w[:1]
        f=edges[pos]
        q=w[1:]+tests[s]
        value=ask(p,q)
        # Independent deletion test: the old leaf agrees on all its
        # installed tests, but its proposed transition fails this suffix.
        for word in (p,access[f]):
            assert all(bits[run(graph,0,word+tests[t])]==v for t,v in paths[f])
        assert bits[run(graph,0,access[f]+q)]!=value
        logs.append(dict(leaf=f,new=''.join(map(str,p)),old=''.join(map(str,access[f])),
                         test=''.join(map(str,q)),bit=value,reads=records[-2],actions=records[-1]))
        access.append(p)
        tests.append(q)
        owners.append((f,value))
        paths.append(paths[f]+[(n,value)])
        paths[f]=paths[f]+[(n,1-value)]
        if mode==3:
            prefer=w[0]
        for i,k in enumerate(edges):
            if k==f and ask(access[i//4]+(i%4,),q)==value:
                edges[i]=n
    rows=[path[0][1]*4096+sum(edges[i*4+j]*8**(3-j) for j in LETTERS)
          for i,path in enumerate(paths)]
    return [n,calls,actions,digest],rows+[0]*(7-n),records,logs


def check_model(graph,bits,encoded,n,broken):
    table=[[x//8**k%8 for k in (3,2,1,0)] for x in encoded[:n]]
    out=[x//4096 for x in encoded[:n]]
    assert all(max(row)<n for row in table) and max(out)<=1 and not any(encoded[n:])
    # Explore synchronized pairs from the sole start, not a list of
    # privileged starts. The first output conflict is a shortest witness.
    frontier=[(0,0,())]
    seen=set()
    first=None
    for i,j,w in frontier:
        if (i,j) in seen:
            continue
        seen.add((i,j))
        if bits[i]!=out[j] and first is None:
            first=w
        for a in LETTERS:
            frontier.append((graph[i][a],table[j][a],w+(a,)))
    assert len(set(i for i,_ in seen))==len(graph)
    assert len(set(j for _,j in seen))==n
    size,_=minimum(graph,bits)
    if broken:
        assert size==8 and n==2 and first==(0,)*8
    else:
        assert first is None and n==size
    return table,out,size
