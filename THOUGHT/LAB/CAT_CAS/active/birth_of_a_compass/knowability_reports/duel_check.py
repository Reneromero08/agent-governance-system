"""Independent paid-record reconstruction and controller-side falsification.

FRAME: readout
OFF-FRAME: opaque sequential finite controllers and competing orders
CARRIER: catalytic_tape
REPRO: python3 -B duel_check.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, making experiments from rival explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software only, fixed-order streaming promise
"""
from itertools import combinations,permutations,product
from math import factorial
from pathlib import Path
import json
import numpy as np

from duel import accepts,legal,predict


def recipient(n,q,run):
    rows = {tuple(map(tuple,key)):v for key,v in run['paid']}
    assert len(rows)==len(run['paid'])<=100000
    used = set()
    def ask(*x):
        t = tuple(sorted((i,b) for i,b in x if b))
        used.add(t)
        return rows[t]
    zero = ask()
    def norm(y):
        return zero if y==0 else 0 if y==zero else y
    single = [[norm(ask((i,b))) for b in range(q)] for i in range(n)]
    def measure(*pairs):
        return norm(ask(*[(i,single[i].index(v)) for i,v in pairs]))
    refs = {(j,i):[measure((j,x),(i,y)) for x,y in product(range(q),repeat=2)]
            for j,i in permutations(range(n),2)}
    active = set(range(n))
    rules = []
    fixed = []
    for rec in run['trace']:
        candidates = {}
        for i in sorted(active):
            tables = {tuple(refs[j,i]) for j in active-{i}}
            if len(tables)==1:
                candidates[i] = list(tables.pop())
        assert sorted(candidates)==rec['candidates']
        def alternatives(i,j,k,x,a,b):
            return (candidates[i][measure((k,x),(j,b))*q+a],
                    candidates[j][measure((k,x),(i,a))*q+b])
        fixed_ok = True
        assert len(rec['events'])<=len(candidates)
        tied = False
        for event in rec['events']:
            assert not tied and len(active)>2
            i,j = sorted(candidates)[:2]
            k = min(active-{i,j})
            assert event[:2]==[i,j]
            if len(event)==2:
                for args in product(range(q),repeat=3):
                    u,v = alternatives(i,j,k,*args)
                    assert u==v
                tied = True
            else:
                _,_,ref,x,a,b,pi,pj,answer = event
                assert k==ref and pi!=pj and min(x,a,b)>0
                assert alternatives(i,j,k,x,a,b)==(pi,pj)
                assert measure((k,x),(i,a),(j,b))==answer
                u,v = alternatives(i,j,k,1,1,1)
                if u==v:
                    fixed_ok = False
                if pi!=answer:
                    del candidates[i]
                if pj!=answer:
                    del candidates[j]
        fixed.append(fixed_ok)
        assert tied or len(active)==2 or len(candidates)==1
        assert sorted(candidates)==rec['menu']
        last = min(candidates)
        rules.append([last,candidates[last]])
        active.remove(last)
    assert used==set(rows) and len(active)==1
    rules.append([active.pop(),list(range(q))*q])
    assert run['program']==dict(single=single,names=[norm(v) for v in range(q)],steps=rules[::-1])
    return fixed


def shadow(world,active):
    # Both runs share all raw readings except the proposed last input.
    q = len(world['names'])
    steps = [(i,t) for i,t in world['steps'] if i in active]
    options = []
    attempts = 0
    for index,(i,_) in enumerate(steps):
        for v in range(1,q):
            prior = range(q) if index else (0,)
            t = steps[index][1]
            reach = {(t[z*q],t[z*q+v]) for z in prior}
            for _,op in steps[index+1:]:
                attempts += q*len(reach)
                reach = {(op[x*q+b],op[y*q+b]) for x,y in reach for b in range(q)}
            if len(reach)>q:
                break
        else:
            options.append(i)
    return sorted(options),attempts


def exhaustive(n,q,raw,model):
    inputs = list(product(range(q),repeat=n))
    values = [raw(tuple(enumerate(x))) for x in inputs]
    assert all(predict(model,x)==z for x,z in zip(inputs,values))
    matrix = np.array(values,dtype=np.uint8).reshape([q]*n)
    sensors = set(range(n))
    fits = {}
    for k in range(1,n+1):
        for group in combinations(range(n),k):
            t = matrix.transpose(list(group)+sorted(sensors-set(group))).reshape(q**k,-1)
            fits[frozenset(group)] = len({row.tobytes() for row in t})<=q
    count = 0
    common = set(permutations(range(n),2))
    for order in permutations(range(n)):
        expected = all(fits[frozenset(order[:i])] for i in range(1,n+1))
        assert expected==accepts(model,order)
        if expected:
            count += 1
            common.intersection_update(combinations(order,2))
    pair_count = sum(all(o.index(i)<o.index(j) for i,j in common)
                     for o in permutations(range(n)))
    assert 0<count<=pair_count<=factorial(n)
    return [count,pair_count,len(common)]


def check():
    from audit_duel import worlds,reader
    rows = json.loads(Path(__file__).with_name('duel_stream.json').read_bytes())
    for w,row in zip(worlds(),rows,strict=True):
        n,q = row['n'],row['q']
        live = row['live']
        raw = reader(w)
        assert all(raw(key)==v for key,v in live['paid'])
        assert recipient(n,q,live)==row['fixed']
        active = set(range(n))
        for rec in live['trace']:
            options,_ = shadow(w,active)
            assert options==legal(live['program'],active)==rec['menu']
            active.remove(min(options))
        if n<=6:
            assert row['all']==exhaustive(n,q,raw,live['program'])
    print('independent replay',len(rows))


if __name__=='__main__':
    assert __debug__
    check()
