"""Matched paths, randomized action names and hidden physical relabelings.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B future.py --verify
"""
from random import Random

FAMILIES=('identity','rich','sparse','delayed','mixed')
ARMS=('physical','present','short','long','shortcut','dfs','closure','diversity','indexed')


def code(w):
    return 4**len(w)+sum(a*4**i for i,a in enumerate(w))


def run(g,w):
    v=0
    for a in w:
        v=g[v][a]
    return v


def witness(device):
    g,b,p,q=device
    queue=[(run(g,p),run(g,q),())]
    seen=set()
    for x,y,w in queue:
        if b[x]!=b[y]:
            return w
        if (x,y) not in seen:
            seen.add((x,y))
            queue.extend((u,v,w+(a,)) for a,(u,v) in enumerate(zip(g[x],g[y])))
    return None


def cases(seed):
    rng=Random(seed)
    for i in range(61):
        band,k=divmod(i,12)
        if band in (3,5):
            n=(3,4,5,6,7,7)[k%6] if band==3 else 8
            g=[[min(j+1,n-1),j,j,j] for j in range(n)]
            b=[0]*(n-1)+[1]
            p,q=(),(0,)
        else:
            n=(1+k%3) if band==2 else 7
            copies={0:1,1:2+k%2,2:4+k%4,4:1+k%3}[band]
            base=[[(j+1)%n,rng.randrange(n),rng.randrange(n),j] for j in range(n)]
            lamps=[rng.randrange(2) for _ in range(n)]
            lamps[0]=0
            if n>1:
                lamps[-1]=1
            g,b=[],[]
            for t in range(copies):
                for j,row in enumerate(base):
                    replica=[t,0 if k%4<2 else t,(t+j)%copies,(t+1)%copies]
                    g.append([v+n*h for v,h in zip(row,replica)])
                    b.append(lamps[j])
            p=(0,)*(k%6)
            q=p+(3,)
            if band==4:
                p,q=(tuple(rng.randrange(4) for _ in range(rng.randrange(7))) for _ in range(2))
        labels=list(range(4))
        rng.shuffle(labels)
        def rename(w):
            return tuple(labels[a] for a in w)
        def variant():
            ids=list(range(1,len(g)))
            rng.shuffle(ids)
            ids=[0]+ids
            rows=[[0]*4 for _ in g]
            bits=[0]*len(g)
            for j,row in enumerate(g):
                bits[ids[j]]=b[j]
                for a,v in enumerate(row):
                    rows[ids[j]][labels[a]]=ids[v]
            return rows,bits,rename(p),rename(q)
        yield variant(),variant()


def header(panels):
    def fixture(device):
        g,b,p,q=device
        w=witness(device)
        # Grader-only masks, including the expected failures of controls.
        expected=[run(g,p)==run(g,q),w!=()]+[w is None or len(w)>5]*6+[w is None]
        return g,b,code(p),code(q),sum(int(z)<<i for i,z in enumerate(expected))
    def encode(x):
        return '{'+','.join(map(encode,x))+'}' if isinstance(x,(list,tuple)) else str(x)
    return 'static const Device devices[61][2]={\n'+',\n'.join(
        encode(tuple(map(fixture,pair))) for pair in panels)+'\n};\n'
