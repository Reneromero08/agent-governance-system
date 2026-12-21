"""Single-source devices. No supplier, access words or prepared paths.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B source.py --verify
"""
from random import Random
from discover_cases import compass

FAMILIES=('paths','rings','mixed','delayed')


def ring(n):
    return [[(i+1)%n]*4 for i in range(n)],[1]+[0]*(n-1)


def cases(seed):
    rng=Random(seed)
    fixtures=compass()
    def permute(pair):
        graph,bits=pair
        order=list(range(4))
        rng.shuffle(order)
        return [[row[i] for i in order] for row in graph],bits
    for i in (0,1):
        yield permute(fixtures[i][1])
    for n in (5,6):
        for flip in (0,1):
            rows=[[i+1,i-1 if i else n,i,i] for i in range(n)]
            if flip:
                rows=[r[1::-1]+r[2:] for r in rows]
            yield permute((rows+[[n]*4],[1]+[0]*n))
    assert fixtures[6][1]==ring(7)
    for n in range(2,8):
        yield permute(ring(n) if n!=7 else fixtures[6][1])
    for n in (4,5,6,7,6,7):
        yield permute(([[(i+1)%n]+[rng.randrange(n) for _ in range(3)] for i in range(n)],
                       [0,1]+[rng.randrange(2) for _ in range(n-2)]))
    for _ in range(6):
        word=[rng.randrange(4) for i in range(5)]
        rows=[[i+1 if a==word[i] else 6 for a in range(4)] for i in range(5)]
        yield permute((rows+[[6]*4,[6]*4],[0]*5+[1,0]))
    yield fixtures[7][1]
    yield [[0]*4],[0]
    yield permute(([[(i+1)%6,i,(i+3)%6,i%3] for i in range(6)],[0,0,1]*2))
    yield ring(8)


def header(devices):
    def encode(x):
        return '{'+','.join(map(encode,x))+'}' if isinstance(x,list) else str(x)
    return 'static const Device devices[]={\n'+',\n'.join(encode([s,b]) for s,b in devices)+'\n};\n'
