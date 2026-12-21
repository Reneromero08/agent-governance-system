"""Compile the actual Compass devices and supply opaque reset handles.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B discover.py --verify
"""
from pathlib import Path
from random import Random
import sys

COMPASS=Path(__file__).resolve().parents[2]/'birth_of_a_compass/knowability_reports'
sys.path.insert(0,str(COMPASS))
import echo
import echo_plant as plants

N=17
FAMILIES=('paths','rings','mixed','twins')


def project(world):
    # Enumerate reachable vectors, including the extinguished vector.
    # Only fixtures with a finite binary orbit are used here.
    queue=[world.source]
    step=[]
    for v in queue:
        assert len(queue)<=N
        row=[]
        for a in '0123':
            w=plants.act(world.ops[a],v)
            if w not in queue:
                queue.append(w)
            row.append(queue.index(w))
        step.append(row)
    assert all(v[0] in (plants.U,plants.Z) for v in queue)
    return step,[v[0][0] for v in queue]


def compass():
    paths=[(name,w) for name,t,w in plants.panels() if t==10]
    ring,zero=plants.violation()
    assert [w.n for _,w in paths]==[4,4,8,8,16,16]
    return [(name,project(w)) for name,w in paths+[('ring',ring),('zero',zero)]]


def replay_compass():
    evidence=[]
    for name,t,w in plants.panels():
        if t!=10:
            continue
        meter=plants.Meter(w)
        model=echo.learn(meter.read,name,{})
        assert model['status']=='certified' and len(model['prep'])==w.n
        last=model['log'][-1]
        evidence.append([name,w.n,len(meter.seen),last['p']+last['q']])
    pair=[]
    for w in plants.violation():
        meter=plants.Meter(w)
        model=echo.learn(meter.read,'blind',{})
        assert model['status']=='certified' and len(meter.seen)==21
        pair.append(meter.digest.hexdigest())
    assert len(set(pair))==1
    return dict(paths=evidence,blind_digest=pair[0])


def cover(step):
    words=[None]*len(step)
    words[0]=[]
    queue=[0]
    for s in queue:
        for a,d in enumerate(step[s]):
            if words[d] is None:
                words[d]=words[s]+[a]
                queue.append(d)
    assert len(queue)==len(step)<=N
    return words


def cases(seed):
    rng=Random(seed)
    paths=compass()
    panels=[v for _,v in paths[:6]]
    rings=[([[(i+1)%n]*4 for i in range(n)],[1]+[0]*(n-1)) for n in (5,7,9,11,13,17)]
    assert rings[1]==paths[-2][1]
    panels+=rings
    for doubled in (False,True):
        for n in range(6,17,2):
            m=n//2 if doubled else n
            bit=[0,1]+[rng.randrange(2) for _ in range(m-2)]
            graph=[[(i+1)%m]+[rng.randrange(m) for _ in range(3)] for i in range(m)]
            if doubled:
                # Both copies have identical futures. Action zero visits
                # all physical states before returning to the source.
                graph=[[(i+1)%n]+[u+m*rng.randrange(2) for u in graph[i%m][1:]] for i in range(n)]
                bit*=2
            panels.append((graph,bit))
    panels+=[paths[-1][1],rings[1]]
    for d,(step,bit) in enumerate(panels):
        reset=cover(step)
        if d==25:
            reset=reset[:2]  # intentionally incomplete
        reset=reset+[rng.choice(reset) for _ in range(N-len(reset))]
        rng.shuffle(reset)
        yield step,bit,reset


def header(devices):
    def encode(x):
        return '{'+','.join(map(encode,x))+'}' if isinstance(x,list) else str(x)
    rows=[encode([s,b,[[len(w)]+w for w in r]]) for s,b,r in devices]
    return 'static const Device devices[]={\n'+',\n'.join(rows)+'\n};\n'
