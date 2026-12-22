"""Reconstruct all eliminations, fresh order violations and transfer scores.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_feedback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generating a measurement from whole-decision failures
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
from itertools import combinations,product
from hashlib import sha256
import json
from time import process_time
import numpy as np
from byte_examples import ROOT,grid,random_rows,images,tests
from verify_bytecode import independent,expand,layers
from feedback_observer import catalog
from feedback_service import cases
from audit_feedback import ARMS,RIVALS,preflight,PIN


def score(x):
    total = np.asarray(x,dtype=np.int32).sum(axis=1)
    return np.minimum(total,510-total)


def decision(x):
    perm = np.random.default_rng(86000).permutation(4)
    return (score(x[:,perm[:2]])>score(x[:,perm[2:]])).astype(int)


def truth(k,j,x):
    seed = 100*int(k.split('_')[-1])+j+10000000
    data = x[:,np.random.default_rng(seed).permutation(x.shape[1])]
    u = score(data[:,:2])
    v = score(data[:,1+j%2:3+j%2])
    if k.startswith('gain'):
        return np.where(u>v,u-v,0)
    if k.startswith('overlap'):
        return u-np.minimum(u,255-v)
    return np.maximum(u,v)-np.minimum(u,v)


def replay(a,t,proof,table,live):
    code,vals,cost = table
    assert t['distinct']==len(code) and cost==t['setup']
    ports = list(combinations(range(4),2))
    remain = {p:np.arange(len(code)) for p in ports}
    history = []
    def consume(rows,answers):
        for row,y in zip(rows,answers,strict=True):
            for prev,b in history:
                if b==y:
                    continue
                different = {i for i in range(4) if row[i]!=prev[i]}
                for p,indices in remain.items():
                    if different.issubset(p):
                        def column(z):
                            return vals[indices,(z[p[0]]*18+z[p[1]])//15]
                        gap = column(row)-column(prev)
                        remain[p] = indices[gap>0 if y else gap<0]
            history.append((row,y))
        order = [(code[ids[0]],p) for p,ids in remain.items() if len(ids)]
        best = min(order,key=lambda t:(len(t[0]),t)) if order else None
        return [len(ids) for ids in remain.values()],([best[0],list(best[1])] if best else None)
    x = grid(4)
    y = decision(x)
    assert y.tolist()==t['initial']
    assert all(set(y[col==b])=={0,1} for col in x.T for b in (0,255))
    counts,best = consume(x.tolist(),y.tolist())
    assert counts==t['counts'] and best==t['first']
    changed = []
    real = [y for step in live['steps'] for y in step['observed']]
    shifted = real[1:]+real[:1]
    assert len(t['steps'])==(0 if a=='corner' else 40)
    for i,step in enumerate(t['steps']):
        p = tuple(step['ports'])
        rows = step['rows']
        assert p in ports and rows[0]!=rows[1]
        assert all(row not in (old for old,_ in history) for row in rows)
        assert all(rows[0][j]==rows[1][j] for j in range(4) if j not in p)
        expected = decision(np.asarray(rows)).tolist()
        if a=='scramble':
            assert rows==live['steps'][i]['rows']
            expected = shifted[2*i:2*i+2]
        assert step['observed']==expected
        leader = code[remain[p][0]] if len(remain[p]) else None
        assert leader==step['leader']
        if a!='scramble':
            if leader is not None:
                u,v = independent(leader,np.asarray(rows)[:,p])
                assert step['prediction']==[int(u>v),int(v>u)]
            else:
                assert step['prediction']==[0,0]
        before = best
        counts,best = consume(rows,expected)
        assert counts==step['counts'] and best==step['best']
        if before!=best and step['prediction']!=expected and a!='scramble':
            changed.append(i+1)
    assert best==t['choice'] and t['decisions']==len(history)
    if best is None:
        assert proof['installed']==[] and proof['decisions']==0
        return changed
    f,p = best
    other = sorted(set(range(4))-set(p))
    levels = np.array([i for i in range(256) if i%15],dtype=np.int16)
    rows = np.random.default_rng(86002).choice(levels,(80,2,4))
    for k in other:
        rows[:,1,k] = rows[:,0,k]
    x = rows.reshape(-1,4)
    fresh = decision(x)
    assert fresh.tolist()==proof['observed'] and proof['decisions']==160
    ys = independent(f,x[:,p]).reshape(-1,2)
    assert np.stack([ys[:,0]>ys[:,1],ys[:,0]<ys[:,1]],axis=1).astype(int).ravel().tolist()==proof['prediction']
    valid = [(s[0]-s[1])*(z[0]-z[1])>0 for s,z in zip(ys,fresh.reshape(-1,2)) if z[0]!=z[1]]
    assert len(valid)==proof['tests'] and valid.count(False)==proof['violations']
    approved = len(valid)>=12 and all(valid) and set('ab')<=set(f) and f.count('-')>=2
    assert proof['installed']==([f] if approved else [])
    return changed


def verify():
    start = process_time()
    plan = preflight()
    sel,audit,rows,ledger,pairs = [json.loads((ROOT/('feedback_'+k+'.json')).read_bytes())
                                 for k in ('selection','verification','programs','ledger','pairs')]
    assert pairs['plan_sha256']==PIN and sel['live']==sel['rename'] and audit['live']==audit['rename']
    table = catalog()
    raw = grid(2,range(0,256,15))
    for p,v in zip(*table[:2],strict=True):
        assert np.array_equal(independent(p,raw),v)
    libs = {'cold':[],'prior':json.loads((ROOT/'bytecode_library.json').read_bytes())['live']['macros']}
    for a in ARMS:
        t = sel[a]
        changed = replay(a,t,audit[a],table,sel['live'])
        libs[a] = audit[a]['installed']
        if t['choice']:
            x = grid(2,range(256))
            y = independent(t['choice'][0],x)
            assert ledger['diagnostic'][a]==dict(direct=int(sum(y==score(x))),
                                                 reverse=int(sum(y==255-score(x))))
        print(a,'interior best changes after error',changed,'installed',libs[a])
    files = images()
    for key,j,n,s in cases(plan['holdouts']):
        item = ledger['tasks'][key][j]
        assert rows[key][j]=={k:item[k] for k in rows[key][j]}
        corner = np.asarray(item['corner'])
        b = np.asarray(list(product([0,255],repeat=n)))
        assert np.array_equal(truth(key,j,b),corner)
        for col in b.T:
            for value in (0,255):
                assert set(corner[col==value])=={0,255}
        train = np.vstack((b,random_rows(n,128,s))).astype(np.int16)
        y = truth(key,j,train)
        assert sha256(train.tobytes()+y.astype(np.int16).tobytes()).hexdigest()==item['input_sha']
        assert item['ops']['live']==item['ops']['rename']
        programs = set()
        for a,r in item['ops'].items():
            assert r['blocked']
            p = r['code']
            if p is None:
                assert item['errors'][a] is None
                continue
            assert p==expand(r['expression'],libs[a]) and p.count('-')<=256
            assert np.array_equal(independent(p,train),y)
            programs.add(p)
        for name,x in [('corners',grid(n))]+list(tests(n,s,files)):
            assert item['lengths'][name]==len(x)
            y = truth(key,j,x)
            assert item['errors']['analytic'][name]==np.count_nonzero(layers(x,corner)!=255*y)
            for p in programs:
                errors = np.count_nonzero(independent(p,x)!=y)
                assert all(item['errors'][a][name]==errors for a,r in item['ops'].items() if r['code']==p)
    for key,data in ledger['tasks'].items():
        arms = ledger['scores'][key]['arms']
        for a in arms:
            assert arms[a]['value']==sum(r['errors'][a] is not None and sum(r['errors'][a].values())==0 for r in data)
            c = arms[a]['costs']
            init = sel[a]['setup']+audit[a]['cost'] if a in ARMS else (2225 if a=='prior' else 0)
            assert c['fit_subtractions']==init+sum(r['ops'][a]['cost'] for r in data if a!='analytic')
            assert c['source_decisions']==(sel[a]['decisions']+audit[a]['decisions'] if a in ARMS else 0)
            assert all(c[k]<=v for k,v in plan['caps'].items())
        entry = pairs['rows'][key]
        assert entry['candidate']==arms['live'] and entry['baseline']==max(
            (arms[a] for a in RIVALS),key=lambda d:d['value'])
        assert entry['signal']==max(0,arms['live']['value']-arms['cold']['value'])
        assert entry['noise']==0 and entry['valid']
    print('Verified feedback, selections, program expansion and all blind outputs. CPU',process_time()-start)


if __name__=='__main__':
    verify()
