"""Fresh binary-output devices and relabelings, with no access words.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B silence.py --verify
"""
from random import Random
from source_silence import alternatives

FAMILIES=('compact','aliases','overflow','positive')
ARMS=('short','long','latch','early','forward','reverse','recent','indexed','sham')


def distances(graph):
    seen={0:0}
    queue=[0]
    for i in queue:
        for v in graph[i]:
            if v not in seen:
                seen[v]=seen[i]+1
                queue.append(v)
    assert len(seen)==len(graph)
    return seen


def permute(rng,device):
    graph,bits=device
    ids=list(range(1,len(bits)))
    rng.shuffle(ids)
    ids=[0]+ids
    rows=[None]*len(bits)
    out=[0]*len(bits)
    for i,j in enumerate(ids):
        rows[j]=[ids[v] for v in graph[i]]
        out[j]=bits[i]
    return rows,out


def cases(seed):
    rng=Random(seed)
    panels=[]
    for band,counts in enumerate(((1,2,3,4,5,6,7,2,3,5,6,7),
                                 (8,9,10,11,12,13,14,15,16,9,13,16),
                                 (17,18,19,20)*3)):
        for n in counts:
            g=[[rng.randrange(n) for _ in range(4)] for _ in range(n)]
            # Randomize siblings in a spanning tree. For every dark
            # graph all reachable states have the same future output.
            for i,row in enumerate(g):
                for a in range(4):
                    if 4*i+a+1<n:
                        row[a]=4*i+a+1
                rng.shuffle(row)
            assert max(distances(g).values())<=3
            panels.append((g,[0]*n))
    for size in (2,3,4,5,6,6)*2:
        w=tuple(rng.randrange(4) for _ in range(size))
        g=alternatives(w)
        panels.append((g,[int(i==size) for i in range(len(g))]))
    panels.append(([[min(i+1,7)]*4 for i in range(8)],[0]*7+[1]))
    for device in panels:
        yield permute(rng,device),permute(rng,device)


def header(panels):
    def encode(x):
        return '{'+','.join(map(encode,x))+'}' if isinstance(x,(list,tuple)) else str(x)
    return 'static const Device devices[49][2]={\n'+',\n'.join(map(encode,panels))+'\n};\n'
