"""Rebuild the prediction space and check every paid decision and external grade.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_active_reads.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, choose observations from unresolved program behavior
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from itertools import product
from math import log2,fsum
import json
from time import process_time
import numpy as np

from audit_active_reads import preflight,PIN,KIND,ROOT,digest,open_record
from byte_examples import images,tests,grid
from verify_bytecode import independent


def rebuild(x):
    lib = ['ab-','1a1b---1a-b--','11ab--ba---']
    db = {}
    for mask in range(1,32):
        db[mask] = out = []
        if mask.bit_count()==1:
            i = mask.bit_length()-1
            out.append(('abcde'[i],x[:,i]))
            continue
        for left in range(1,mask):
            right = mask-left
            if left&right:
                continue
            for i in range(3 if left<right else 1):
                for (l,a),(r,b) in product(db[left],db[right]):
                    p = ''.join(l if c=='a' else r if c=='b' else c for c in lib[i])
                    if i==0:
                        v = (a-b).clip(min=0)
                    elif i==1:
                        v = np.minimum(a+b,510-a-b)
                    else:
                        v = np.maximum(a,b)-np.minimum(a,b)
                    out.append((p,v))
    assert len(db[31])==26880
    groups = {}
    for p,v in db[31]:
        groups.setdefault(v.astype('u1').tobytes(),[]).append(p)
    return np.array([list(k) for k in groups],dtype='u1'),list(groups.values())


def h(counts):
    n = int(sum(counts))
    return round(log2(n)-fsum(int(c)*log2(int(c)) for c in counts)/n,10)


def fixed(m):
    prefix = np.zeros(len(m),dtype=np.int64)
    path = []
    for _ in range(8):
        def key(i):
            counts = np.unique(prefix*256+m[:,i],return_counts=True)[1]
            return h(counts),-i
        q = max(set(range(128))-set(path),key=key)
        path.append(q)
        prefix = np.unique(prefix*256+m[:,q],return_inverse=True)[1].ravel()
    return path


def decision(z,used,rule):
    def key(q):
        a = z[:,q]
        vals,n = np.unique(a,return_counts=True)
        if rule=='live':
            score = 0
            for label,size in zip(vals.tolist(),n.tolist()):
                if size<3:
                    score += size
                elif size<=256:
                    block = z[a==label]
                    if any(len(set(col.tolist()))==size for col in block.T):
                        score += size
        elif rule=='collision':
            score = -sum(int(c)**2 for c in n)
        elif rule=='minimax':
            score = -max(n)
        else:
            assert rule=='entropy'
            score = 0
        return score,h(n),-q
    return max(set(range(128))-used,key=key)


def oracle(x,k,j):
    seed = int(k.split('_')[1])*100+j
    a,b,c,d,e = x.astype(np.int32)[:,np.random.default_rng(seed).permutation(5)].T
    s,r,q,p = map(int,np.base_repr(j,base=3).zfill(4))
    def apply(t,x,y):
        if t==0:
            return np.where(x>y,x-y,0)
        if t==1:
            return np.minimum(x+y,510-x-y)
        return np.maximum(x,y)-np.minimum(x,y)
    u = apply(p,a,b)
    if k.startswith('fork'):
        return apply(s,apply(r,u,apply(q,c,d)),e)
    return apply(s,u,apply(r,c,apply(q,d,e)))


def verify():
    start = process_time()
    plan = preflight()
    raw = (ROOT/'active_reads.holo').read_bytes()
    data = open_record(raw,digest(raw),KIND)
    ledger,pairs = [json.loads((ROOT/f'active_reads_{name}.json').read_bytes()) for name in ('ledger','pairs')]
    assert pairs['plan_sha256']==PIN and pairs['trials']==['two-read']
    menu = np.concatenate([np.array(list(product([0,255],repeat=5)),dtype='i2'),
                           np.random.default_rng(120240).integers(1,255,size=(96,5),dtype='i2')])
    m,groups = rebuild(menu)
    assert len(m)==data['behavior_count'] and data['menu_pin']==digest(menu.tobytes())
    assert data['behavior_pin']==digest(m.tobytes())
    static = fixed(m)
    random = np.random.default_rng(120243).permutation(128)[:8].tolist()
    assert static==data['static'] and random==data['random']
    files = images()
    cache,declared = {},{}
    rivals = ['entropy','collision','minimax','static','random','donor']
    arms = ['live',*rivals,'swap','rename']
    for k in plan['holdouts']:
        rows = ledger['trials'][k]
        assert len(rows)==len(data['trials'][k])==81
        witness = []
        for j,row in enumerate(rows):
            assert set(row)==set(arms) and row['live']==row['rename']
            donor = rows[(j+1)%81]['live']['trace']
            order = [q for q,_,_ in donor]
            paths = dict(random=random,static=static,donor=order+[q for q in static if q not in order])
            errors = {}
            for a,t in row.items():
                assert data['trials'][k][j][a]==dict(trace=t['trace'],answer=t['answer'])
                ids,used = np.arange(len(m)),set()
                assert 1<=len(t['trace'])<=8
                for i,(q,y,n) in enumerate(t['trace']):
                    assert len(ids)>1 and q not in used and 0<=q<128
                    if a in paths:
                        assert paths[a][i]==q
                    elif a=='swap' and i==1 and len(order)>1:
                        assert q==order[1]
                    else:
                        rule = 'live' if a in ('swap','rename') else a
                        key = (rule,tuple(sorted(used)),digest(ids.tobytes()))
                        if key not in cache:
                            cache[key] = decision(m[ids],used,rule)
                        assert cache[key]==q
                    assert int(oracle(menu[[q]],k,j)[0])==y
                    used.add(q)
                    ids = ids[m[ids,q]==y]
                    assert len(ids)==n>0
                b = t['answer']
                if b is None:
                    assert len(ids)>1 and len(used)==8
                else:
                    assert ids.tolist()==[b]
                    declared[str(b)] = dict(code=groups[b][0],aliases=len(groups[b]))
                    errors[b] = []
            seed = 100*int(k.split('_')[1])+j
            for _,x in [('corners',grid(5)),*tests(5,seed,files)]:
                y = oracle(x,k,j)
                for b in errors:
                    pred = independent(groups[b][0],x)
                    errors[b].append(int(np.count_nonzero(pred!=y)))
            for t in row.values():
                assert errors.get(t['answer'])==t['errors']
                good = t['answer'] is not None and not any(t['errors'])
                assert t['credit']==(9-len(t['trace']) if good else 0)
            live = row['live']['trace']
            if (min(len(live),len(donor))>1 and live[0][0]==donor[0][0] and live[0][1]!=donor[0][1]
                    and live[1][0]!=donor[1][0] and row['live']['credit']>row['donor']['credit']):
                witness.append(j)
        summary = ledger['summary'][k]
        scores = {}
        for a in arms:
            items = [r[a] for r in rows]
            lengths = [len(t['trace']) for t in items]
            count = sum(t['credit']>0 for t in items)
            false = sum(t['answer'] is not None and t['credit']==0 for t in items)
            value = sum(sum(1 for t in items if t['credit'] and len(t['trace'])<=d) for d in range(1,9))
            costs = dict(paid=sum(lengths),per_case=max(lengths),programs=26880,
                         simulated_cells=26880*128,decisions=sum(lengths))
            assert all(costs[q]<=c for q,c in plan['caps'].items())
            assert summary['arms'][a]==dict(success=count,wrong=false,value=value,costs=costs)
            scores[a] = value
        best = max(rivals,key=scores.get)
        deltas = {a:scores['live']-scores[a] for a in arms}
        live = summary['arms']['live']
        cap = bool(witness) and live['success']>=65 and live['wrong']==0 and min(deltas['static'],deltas['donor'])>=9
        assert summary['capability']==cap and summary['witnesses']==witness
        assert summary['best']==best and summary['delta']==deltas
        price = pairs['rows'][k]
        for key,a in [('candidate','live'),('baseline',best)]:
            assert price[key]=={p:summary['arms'][a][p] for p in ('costs','value')}
        assert price['valid']==(cap and not summary['arms'][best]['wrong'])
        assert price['signal']==max(0,deltas['donor']) and price['noise']==price['uncertainty']==0
        print(k,'verified',scores,flush=True)
    assert declared==data['answers']
    print('Independent verification CPU',process_time()-start)


if __name__=='__main__':
    verify()
