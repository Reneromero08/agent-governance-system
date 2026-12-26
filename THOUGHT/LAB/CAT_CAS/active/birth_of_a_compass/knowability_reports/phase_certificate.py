"""Standard library only. Verify exact rational classifications and combinatorial witnesses.

FRAME: readout
OFF-FRAME: retrospective numerical audit of archived CatOS precision interventions
CARRIER: software_orbit
REPRO: bash phase_slabs.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether a discovered probe gives a coordinate of a shared decision region
BRANCH_STATUS: OPEN
OFF_MOONSHOT: model access for an external audit, no new controller or installed changes
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import gcd
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent


def read(name,stamp):
    data = (HOME/name).read_bytes()
    assert sha256(data).hexdigest()==stamp
    return json.loads(data)


def load():
    maps = read('phase_normals.json','79e21cc2fc9286f1d21898ba7257222cb9db6fd83e20f6f874b5079c03cfd3b2')
    raw = read('recast_records.json','2a19e754a6e421ceaf482ca1ab2edc2d96ade036000b6707591da828d84554ee')
    return [(c,maps[str(c['seed'])]) for p in raw['panels'].values() for c in p['cases']]


def axis(data):
    # Every binary64 coefficient and offset is an exact dyadic rational.
    weights = [x.as_integer_ratio() for x in data['weights']]
    offsets = [(i,*x.as_integer_ratio(),round(x)) for i,x in data['offsets']]
    scale = max(2,max(y for x,y in weights),max(y for i,x,y,r in offsets))
    direction = [x*(scale//y) for x,y in weights]
    intervals = []
    for i,x,y,r in offsets:
        center = scale*r-x*(scale//y)
        # Exclude half-integer ties when the reference integer is odd.
        a = center-scale//2+(r%2)
        b = center+scale//2-(r%2)
        assert a<=0<=b
        intervals.append((i,a,b))
    return scale,direction,intervals


def rank(axes):
    basis = {}
    for scale,h,limits in axes:
        v = h[:]
        for pivot,row in sorted(basis.items()):
            if v[pivot]:
                v = [x*row[pivot]-y*v[pivot] for x,y in zip(v,row,strict=True)]
                divisor = gcd(*v) or 1
                v = [x//divisor for x in v]
        if any(v):
            basis[next(i for i,x in enumerate(v) if x)] = v
    return len(basis)


def project(a,x):
    # x marks restored entries. All remaining rounding errors add.
    return sum(v for j,v in enumerate(a[1]) if not (x>>j)&1)


def check(maps,n,rows,actions):
    axes = [axis(m) for m in maps]
    assert sorted(i for _,_,g in axes for i,_,_ in g)==list(range(len(rows)))
    assert rank(axes)==len(axes)
    for _,h,limits in axes:
        assert len(h)==n
        # At most one side of any individual row can bind over the cube.
        assert sum(map(abs,h))<min(b-a for i,a,b in limits)
    total = Counter()
    for x,target in actions:
        result = 0
        for a in axes:
            pos = project(a,x)
            for i,l,r in a[2]:
                if not l<=pos<=r:
                    result |= 1<<i
        assert target==result
        total.update(dict(queries=1,rows=len(rows),failures=target.bit_count()))
    return total


def faces(c,maps,choices):
    # An existence certificate from responses alone. No geometric fit.
    obs = c['issued']['responses']
    idx = [i for i,(j,x,_) in enumerate(c['visible']['rows']) if x==maps[j]['anchor']]
    values = {obs[t]:t for t in choices}
    for k in range(len(idx),0,-1):
        for cols in combinations(idx,k):
            table = {sum(((u>>i)&1)<<j for j,i in enumerate(cols)):t for u,t in values.items()}
            if len(table)==1<<k:
                assert set(table)==set(range(1<<k))
                return cols,[table[j] for j in range(1<<k)]
    raise AssertionError('constant answers')


def check_obstruction(c,r):
    outcomes = c['issued']['responses']
    a,b,d,e = r['masks']
    assert not outcomes[a] and not outcomes[b] and outcomes[d] and outcomes[e]
    x,y,z,w = [int(m,16) for m in (a,b,d,e)]
    for j in range(c['k']):
        assert ((x>>j)&1)+((y>>j)&1)==((z>>j)&1)+((w>>j)&1)
    if c['seed']==279102:
        assert x^z==y^w==1<<146
        assert x>>146&1 and not (y>>146&1)
        assert outcomes[d]==1<<19 and outcomes[e]==1<<26
        assert [c['issued']['outcomes'][method]['paid'].index(s)
                for method,s in zip(('learn','cold','learn','shuffle'),(a,b,d,e),strict=True)]==[52,62,42,62]


def main():
    assert __debug__
    audit = read('phase_slabs.json','f10500b2a880b3fbf8e3a98f5566bf33640aed5427c817b4c70784ce01b7639d')
    proofs = {s['seed']:s['certificate'] for p in audit['panels'].values()
              for s in p['details'] if 'certificate' in s}
    assert sorted(s for s,r in proofs.items() if r)==[278102,279102,282102]
    visible,late = Counter(),Counter()
    for c,maps in load():
        s = c['seed']
        z = c['issued']
        actions = [(int(t,16),v) for t,v in z['responses'].items()]
        later = [(int(v['solution'],16),c['held_back'][m]) for m,v in z['outcomes'].items()]
        assert len(later)==13
        visible.update(check(maps['visible'],c['k'],c['visible']['rows'],actions))
        late.update(check(maps['hidden'],c['k'],c['hidden']['rows'],later))
        if proofs[s]:
            check_obstruction(c,proofs[s])
        learned,_ = faces(c,maps['visible'],z['outcomes']['learn']['paid'])
        all_rows,witness = faces(c,maps['visible'],z['responses'])
        assert len(learned)>=3 and len(all_rows)>=4
        print(s,'policy rows',learned,'pooled rows',all_rows)
        if sys.argv[1:]==['witness'] and s==273102:
            print('32 witnesses by increasing little-endian failure pattern',witness)
    assert visible==dict(queries=11235,rows=343386,failures=35779)
    assert late==dict(queries=156,rows=2379,failures=203)
    print('Integer arithmetic verified',dict(visible),dict(late))


if __name__=='__main__':
    main()
