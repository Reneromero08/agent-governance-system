"""Count replays independently with explicit paths and reached endpoints.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B silence.py --verify
"""
from functools import lru_cache
from itertools import product
from silence_cases import distances
from discover_audit import minimum
from source_silence import alternatives

WORDS=[[(w[::-1],4**n+i) for i,w in enumerate(product(range(4),repeat=n))] for n in range(7)]


def check_limits():
    # At horizon six a length-six suffix detector lights only on
    # its own complete path. All shorter witnesses are prefixes.
    prefixes=set()
    for w,_ in WORDS[6]:
        prefixes.update(w[:i] for i in range(7))
    assert len(prefixes)==5461
    for layer in WORDS:
        for w,_ in layer:
            graph=alternatives(w)
            # shortest paths to the target are unique on both families
            layer={0:1}
            for _ in w:
                assert len(w) not in layer
                nxt={}
                for v,n in layer.items():
                    for s in graph[v]:
                        nxt[s]=nxt.get(s,0)+n
                layer=nxt
            assert layer[len(w)]==1
            i=0
            for a in w:
                i=graph[i][a]
            assert i==len(w) and w in prefixes
    print('All 5461 distinguishing devices checked')


def verdict(device):
    graph,bits=device
    level=distances(graph)
    depth=min((level[i] for i,v in enumerate(bits) if v),default=-1)
    return depth,minimum(graph,bits)[0]


def record(t,kind,key,answer):
    t[0]+=1
    for z in (65536*kind+key,answer):
        t[4]=((t[4]^z)*16777619)&0xffffffff


@lru_cache(None)
def sweep(mode,graph,bits):
    t=[0,0,0,0,2166136261]
    layers=WORDS if mode==0 else WORDS[::-1] if mode==1 else [WORDS[6]]
    for layer in layers:
        for word,code in layer:
            v=0
            b=bits[0]
            steps=0
            for a in word:
                if mode==3 and b:
                    break
                v=graph[v][a]
                b|=bits[v]
                steps+=1
            if mode<2:
                b=bits[v]
            t[1]+=steps
            t[2]+=1 if mode<2 else steps+1
            record(t,max(0,mode-1),code,b)
            if b:
                return b,t
    return 0,t


def code(path):
    return 4**len(path)+sum(v*4**i for i,v in enumerate(path))


def audit(device,mode,depth):
    graph,bits=device
    t=[0,0,0,0,2166136261]
    dark=depth<0 or depth>6
    # All dark trees through level six give identical sweep records.
    inputs=(((0,)*4,),(0,)) if dark else (tuple(map(tuple,graph)),tuple(bits))
    if mode<4:
        b,t=sweep(mode,*inputs)
        if dark:
            assert t[:4]==([5461,30948,5461,0] if mode<2 else [4096,24576,28672,0])
        return b,t,False
    if mode==7:
        seen={0}
        todo={0}
        while todo:
            v=min(todo)
            todo.remove(v)
            record(t,5,v,bits[v])
            t[2]+=1
            if bits[v]:
                return 1,t,False
            for a,u in enumerate(graph[v]):
                record(t,6,4*v+a,u)
                t[1]+=1
                if u not in seen:
                    todo.add(u)
                    seen.add(u)
        return 0,t,False
    # Keep true endpoints in the grader, absent from the solver.
    queue=[(0,())]
    recent=[0]
    t[2]+=1
    record(t,0,1,bits[0])
    if bits[0]:
        return 1,t,False
    for v,p in queue:
        if len(p)>=6:
            break
        for a,u in enumerate(graph[v]):
            child=p+(a,)
            t[1]+=len(child)
            t[2]+=1
            record(t,3,code(child),bits[u])
            if bits[u]:
                return 1,t,False
            if len(child)==6:
                continue
            order=list(range(len(queue)))
            if mode==5:
                order.reverse()
            if mode==6:
                order=recent.copy()
            for j in order:
                dest,path=queue[j]
                t[1]+=len(path)
                t[3]+=1
                if mode==8:
                    t[2]+=2
                hit=bits[u]==bits[dest] if mode==8 else u==dest
                record(t,4,code(path),int(hit))
                if hit:
                    if mode==6:
                        recent.remove(j)
                        recent.insert(0,j)
                    break
            else:
                if len(queue)==16:
                    assert dark
                    for word,key in WORDS[6]:
                        t[1]+=len(word)
                        t[2]+=len(word)+1
                        record(t,2,key,0)
                    return 0,t,True
                recent.append(len(queue))
                queue.append((u,child))
    return 0,t,False
