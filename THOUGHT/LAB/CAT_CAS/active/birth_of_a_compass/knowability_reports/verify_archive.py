"""Independently execute each returned program, each live intervention and the decision.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_archive.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve complementary heuristics and recombine surviving computations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import json
from time import process_time
import numpy as np

from byte_examples import ROOT,grid,random_rows,images,tests
from verify_bytecode import independent,layers
from audit_archive import preflight,PIN,KIND,SOLO,RIVALS,open_record,digest


def truth(x,fork,j,seed):
    cols = x.astype(np.int32)[:,np.random.default_rng(10000000+seed).permutation(5)]
    a,b,c,d,e = cols.T
    def op(u,v,bit):
        if j&bit:
            return np.minimum(u+v,510-u-v)
        return (u-v).clip(min=0)
    base = op(op(a,b,1),c,2)
    return op(base,op(d,e,4),8) if fork else op(op(base,d,4),e,8)


def parse(t,lib,path=(),patch=None):
    if patch and path==patch[0]:
        return patch[1]
    if isinstance(t,str):
        assert t in '01abcde' and len(t)==1
        return t
    m,o,u,v = t
    assert 0<=m<16 and (m>0 or not path)
    lhs = parse(u,lib,path+(2,),patch)
    rhs = parse(v,lib,path+(3,),patch)
    return ''.join({'a':lhs,'b':rhs}.get(ch,ch) for ch in lib[o])


def check_trace(item,x,y,lib):
    root = item['ops']['live']['tree']
    todo = [(root,())]
    rows = []
    while todo:
        t,p = todo.pop()
        if not isinstance(t,list):
            continue
        todo.extend([(t[3],p+(3,)),(t[2],p+(2,))])
        if not all(isinstance(q,list) for q in t[2:]):
            continue
        a,b = t[2][0],t[3][0]
        if a&b:
            continue
        changes = [[int((independent(parse(root,lib,patch=(p+(side,),c)),x)!=y).sum())
                    for c in '01'] for side in (2,3)]
        ok = (a in (2,4,6) or b in (2,4,6)) and all(map(any,changes))
        rows.append(dict(path=list(p),masks=[a,b],qualifies=ok,changes=changes))
    assert rows==item['trace']


def verify():
    plan = preflight()
    start = process_time()
    programs,data,pairs = [json.loads((ROOT/f'archive_{n}.json').read_bytes())
                           for n in ('programs','ledger','pairs')]
    raw = (ROOT/'archive.holo').read_bytes()
    memory = open_record(raw,digest(raw),KIND)
    source = json.loads((ROOT/'search_choice.json').read_bytes())
    slate = source['slate']
    assert memory['rules']==programs['rules']['live']==[source['live'],'e','*--vue~+sp','corr']
    assert set().union(*memory['coverage'])==set().union(*(r['hits'] for r in slate))
    assert [programs['rules'][s][0] for s in SOLO]==[t['rule'] for t in slate]+['corr']
    lib = ['ab-']+json.loads((ROOT/'feedback_verification.json').read_bytes())['live']['installed']
    assert pairs['plan_sha256']==PIN
    files = images()
    for k in plan['holdouts']:
        fork = k.startswith('fork')
        group = data['tasks'][k]
        scores = data['scores'][k]
        assert len(group)==16
        novel,witnesses = [],[]
        for j,item in enumerate(group):
            before = programs['tasks'][k][j]
            assert before=={q:item[q] for q in before}
            ops = item['ops']
            assert ops['live']==ops['reverse'] and set(ops)==set(programs['rules'])
            s = 100*int(k.split('_')[1])+j
            cal = np.vstack((grid(5),random_rows(5,128,s)))
            y = truth(cal,fork,j,s)
            assert item['pin']==digest(cal.tobytes()+y.astype(np.int16).tobytes())
            assert y[:32].tolist()==item['corner']
            check_trace(item,cal,y,lib)
            codes = set()
            for r in ops.values():
                if r['code']:
                    p = parse(r['tree'],lib)
                    assert p==r['code'] and np.array_equal(independent(p,cal),y)
                    codes.add(p)
                else:
                    assert r['tree'] is None
            assert codes==set(item['errors'])
            for ix,(name,x) in enumerate([('corners',grid(5)),*tests(5,s,files)]):
                assert item['lengths'][ix]==[name,len(x)]
                y = truth(x,fork,j,s)
                assert item['analytic'][ix]==np.count_nonzero(layers(x,np.asarray(item['corner']))!=255*y)
                for p in codes:
                    assert item['errors'][p][ix]==np.count_nonzero(independent(p,x)!=y)
            hits = {a for a,r in ops.items() if r['code'] and sum(item['errors'][r['code']])==0}
            if sum(item['analytic'])==0:
                hits.add('analytic')
            assert hits==set(item['hits'])
            if 'live' in hits and hits.isdisjoint(SOLO):
                novel.append(j)
                if hits.isdisjoint(['remove','cut']) and any(t['qualifies'] for t in item['trace']):
                    witnesses.append(j)
        assert novel==scores['novel'] and witnesses==scores['witnesses']
        arms = scores['arms']
        for a,entry in arms.items():
            members = SOLO if a=='oracle' else [a]
            assert entry['value']==sum(any(m in row['hits'] for m in members) for row in group)
            costs = entry['costs']
            for label,field in [('vector_subtractions','cost'),('priority_calls','calls')]:
                assert costs[label]==sum(row['ops'][m][field] for row in group
                                         for m in members if m!='analytic')
            assert all(costs[q]<=limit for q,limit in plan['caps'].items())
        row = pairs['rows'][k]
        assert row['candidate']==arms['live'] and row['valid']==bool(witnesses)
        assert row['baseline']==max((arms[a] for a in RIVALS),key=lambda r:r['value'])
        assert row['signal']==max(0,arms['live']['value']-arms['cut']['value']) and row['noise']==0
        print(k,'verified',novel,witnesses,flush=True)
    print('Blind execution, traces and margins verified. CPU',process_time()-start)


if __name__=='__main__':
    verify()
