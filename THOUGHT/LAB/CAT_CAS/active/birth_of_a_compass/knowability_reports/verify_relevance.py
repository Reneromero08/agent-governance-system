"""Reconstruct learned distinctions, intermediate roles and all predictions from sealed records.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_relevance.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize contextual measurements after a failed scalar search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from itertools import combinations,product
import json
from time import process_time
import numpy as np

from byte_examples import ROOT,grid,random_rows,images,tests
from verify_bytecode import independent,layers
from verify_archive import parse
from audit_relevance import preflight,PIN,KIND,OLD,RIVALS,open_record,digest


def truth(x,exposure,j,seed):
    a,b,c,d,e = x.astype(np.int32)[:,np.random.default_rng(10000000+seed).permutation(5)].T
    def f(u,v,bit):
        if j&bit:
            return np.minimum(u+v,510-u-v) if exposure else np.maximum(u,v)-np.minimum(u,v)
        return (u-v).clip(min=0)
    return f(a,f(f(b,f(c,d,1),2),e,4),8)


def index(row,axes):
    value = 0
    for i in axes:
        value = 4*value+row[i]
    return value


def check_packet(item,y,grid_x,lib):
    if not item['packet']:
        assert item['ops']['corr']['code'] and not item['witnesses']
        return
    assert item['ops']['corr']['code'] is None
    raw = item['packet'].encode('ascii')
    obj = open_record(raw,digest(raw),KIND)
    expected = [list(p) for n in (2,3,4) for p in combinations(range(5),n)]
    programs = obj['programs']
    assert [p['axes'] for p in programs]==expected
    work = 0
    for n,p in enumerate(programs):
        axes = p['axes']
        rest = [i for i in range(5) if i not in axes]
        ids = [index(r,axes) for r in product(range(4),repeat=5)]
        t = np.empty((4**len(axes),4**len(rest)),dtype=int)
        for i,key in enumerate(product(range(4),repeat=5)):
            t[ids[i],index(key,rest)] = y[i]
        state = [tuple(sorted(row)) for row in t.tolist()]
        for r in p['reads']:
            assert len(set(state))<=4
            u,v = r['pair']
            c = r['context']
            assert state[u]==state[v] and t[u,c]!=t[v,c]
            assert [t[u,c],t[v,c]]==r['responses']
            eq = np.array([state.index(z) for z in state])
            lo,hi = np.where(np.triu(eq[:,None]==eq[None,:],1))
            work += len(lo)*t.shape[1]
            splits = (t[lo]!=t[hi]).sum(axis=0)
            assert int(splits.argmax())==c and r['separates']==splits[c]
            state = [z+(t[i,c],) for i,z in enumerate(state)]
        assert len(set(state))==p['classes'] and len(p['reads'])<=3
        if p['classes']<=4 and len(p['reads'])<3:
            assert len(set(map(tuple,t.tolist())))==p['classes']
            # The last scan established that no additional split exists.
            from collections import Counter
            work += sum(m*(m-1)//2 for m in Counter(state).values())*t.shape[1]
        for w in item['witnesses']:
            if w['program']!=n:
                continue
            assert 2<=p['classes']<=4 and p['reads'] and w['path']
            node = item['ops']['live']['tree']
            for edge in w['path']:
                assert edge in (2,3)
                node = node[edge]
            assert parse(node,lib)==w['code']
            z = independent(w['code'],grid_x)
            name = {(state[ids[i]],int(a)) for i,a in enumerate(z)}
            assert len(name)==len(set(z))==p['classes']
            table = dict(name)
            assert [table[state[i]] for i in p['reads'][0]['pair']]==w['values']
            assert w['values'][0]!=w['values'][1]
    assert obj['comparisons']==work
    assert all(0<=w['program']<len(programs) for w in item['witnesses'])


def verify():
    plan = preflight()
    start = process_time()
    programs,ledger,pairs = [json.loads((ROOT/f'relevance_{n}.json').read_bytes())
                              for n in ('programs','ledger','pairs')]
    assert pairs['plan_sha256']==PIN
    files = images()
    for k in plan['holdouts']:
        flag = k.startswith('exposure')
        lib = ['ab-','1a1b---1a-b--' if flag else '11ab--ba---']
        group = ledger['tasks'][k]
        result = ledger['results'][k]
        assert len(group)==16
        novel,seen = [],[]
        for j,item in enumerate(group):
            before = programs[k][j]
            assert before=={q:item[q] for q in before}
            ops = item['ops']
            assert ops['live']==ops['reverse']
            s = 100*int(k.split('_')[1])+j
            x = np.vstack((grid(5,(0,85,170,255)),random_rows(5,128,s)))
            y = truth(x,flag,j,s)
            assert item['pin']==digest(x.tobytes()+y.astype(np.int16).tobytes())
            assert truth(grid(5),flag,j,s).tolist()==item['corner']
            check_packet(item,y[:1024],x[:1024],lib)
            codes = set()
            for op in ops.values():
                if op['code']:
                    p = parse(op['tree'],lib)
                    assert p==op['code'] and np.array_equal(independent(p,x),y)
                    codes.add(p)
                else:
                    assert op['tree'] is None
            assert codes==set(item['errors'])
            for ix,(name,x) in enumerate([('corners',grid(5)),*tests(5,s,files)]):
                assert item['lengths'][ix]==[name,len(x)]
                y = truth(x,flag,j,s)
                assert item['analytic'][ix]==np.count_nonzero(layers(x,np.asarray(item['corner']))!=255*y)
                for p in codes:
                    assert item['errors'][p][ix]==np.count_nonzero(independent(p,x)!=y)
            hits = {a for a,r in ops.items() if r['code'] and sum(item['errors'][r['code']])==0}
            assert hits==set(item['hits'])
            if 'live' in hits and not hits.intersection(OLD):
                novel.append(j)
                if item['witnesses'] and 'pooled' not in hits:
                    seen.append(j)
        assert novel==result['novel'] and seen==result['witnesses']
        arms = result['arms']
        for a,arm in arms.items():
            members = OLD if a=='oracle' else [a]
            expected = (sum(not any(t['analytic']) for t in group) if a=='analytic'
                        else sum(not set(t['hits']).isdisjoint(members) for t in group))
            assert arm['value']==expected
            assert all(arm['costs'][q]<=n for q,n in plan['caps'].items())
            for cost,op in [('vector_subtractions','cost'),('rank_evaluations','calls')]:
                count = sum(t['ops'][m][op] for t in group for m in members if m!='analytic')
                if a not in OLD+['analytic','oracle']:
                    count += sum(t['ops']['corr'][op] for t in group if not t['ops']['corr']['code'])
                assert count==arm['costs'][cost]
        price = pairs['rows'][k]
        assert price['candidate']==arms['live'] and price['valid']==bool(seen)
        assert price['baseline']==max((arms[a] for a in RIVALS),key=lambda r:r['value'])
        assert price['signal']==max(0,arms['live']['value']-arms['pooled']['value']) and not price['noise']
        print(k,'verified',novel,seen,flush=True)
    print('Independent verification CPU',process_time()-start)


if __name__=='__main__':
    verify()
