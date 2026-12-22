"""Independently check nominations, all routing decisions and blind outputs.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_priority_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve evaluation diversity before future tasks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from itertools import combinations
import json
from time import process_time
import numpy as np

from byte_examples import ROOT,grid,random_rows,images,tests
from verify_bytecode import independent,layers
from verify_archive import parse
from audit_priority_memory import preflight,PIN,KIND,open_record,digest,RIVALS


def truth(x,exposure,j,seed):
    u,v,w,z,_ = x.astype(np.int32)[:,np.random.default_rng(10000000+seed).permutation(5)].T
    def f(a,b,bit):
        if j&bit:
            return np.minimum(a+b,510-a-b) if exposure else np.maximum(a,b)-np.minimum(a,b)
        return (a-b).clip(min=0)
    first = f(255-u,v,1)
    if j&8:
        return f(f(first,w,2),z,4)
    return f(first,f(w,z,2),4)


def check_panels(bank,teams):
    votes = [[set(row) for row in panel] for panel in bank.get('train',bank)['votes']]
    assert len(votes)==64 and all(len(v)==42 for v in votes)
    assert all(len(s)==8 and min(s)>=0 and max(s)<64 for v in votes for s in v)
    counts = [sum(len(v[a]|v[b]|v[c]|v[41]) for v in votes) for a,b,c,_ in teams]
    assert counts==bank['counts']
    return counts


def verify():
    start = process_time()
    plan = preflight()
    sel,val,programs,ledger,pairs = [json.loads((ROOT/f'priority_{n}.json').read_bytes())
                                  for n in ('selection','validation','programs','ledger','pairs')]
    raw = (ROOT/'priority_memory.holo').read_bytes()
    packet = open_record(raw,digest(raw),KIND)
    teams = [list(t)+[41] for t in combinations(range(41),3)]
    assert len(teams)==10660 and pairs['plan_sha256']==PIN
    first,second = (check_panels(bank,teams) for bank in (sel,val))
    best = first.index(max(first))
    assert packet['ids']==teams[best]==sel['ids']['live']
    assert packet['priorities']==[sel['rules'][m] for m in teams[best]]
    coverage = sel['ids']['coverage']
    assert coverage==[0,8,37,41]
    assert ledger['confirmed']==(second[best]-second[teams.index(coverage)]>=64)
    files = images()
    for k in plan['holdouts']:
        flag = k.startswith('exposure')
        macro = '1a1b---1a-b--' if flag else '11ab--ba---'
        group = ledger['tasks'][k]
        result = ledger['results'][k]
        assert len(group)==16
        scores = np.zeros(len(teams),dtype=int)
        seen = []
        for j,item in enumerate(group):
            before = programs[k][j]
            assert before=={q:item[q] for q in before}
            ops = item['ops']
            assert len(ops)==42
            s = 100*int(k.split('_')[1])+j
            x = np.vstack((grid(5),random_rows(5,128,s)))
            y = truth(x,flag,j,s)
            assert item['pin']==digest(x.tobytes()+y.astype(np.int16).tobytes())
            assert y[:32].tolist()==item['corner']
            codes = set()
            for op in ops:
                if op['code']:
                    p = parse(op['tree'],['ab-',macro])
                    assert p==op['code'] and np.array_equal(independent(p,x),y)
                    codes.add(p)
                else:
                    assert op['tree'] is None
            assert codes==set(item['errors'])
            routes = bytes.fromhex(item['routes'])
            assert len(routes)==len(teams)
            for i,members in enumerate(teams):
                options = [(ops[n]['code'].count('-'),ops[n]['code'],n)
                           for n in members if ops[n]['code']]
                assert routes[i]==(min(options)[2] if options else 255)
            for ix,(name,x) in enumerate([('corners',grid(5)),*tests(5,s,files)]):
                assert item['lengths'][ix]==[name,len(x)]
                y = truth(x,flag,j,s)
                assert item['analytic'][ix]==np.count_nonzero(layers(x,np.asarray(item['corner']))!=255*y)
                for p in codes:
                    assert item['errors'][p][ix]==np.count_nonzero(independent(p,x)!=y)
            hits = [i for i,r in enumerate(ops) if r['code'] and sum(item['errors'][r['code']])==0]
            assert hits==item['hits']
            scores += np.isin(np.frombuffer(routes,dtype=np.uint8),hits)
            if routes[best] in hits and not set(coverage)&set(hits):
                seen.append([j,routes[best]])
        assert seen==result['witnesses'] and scores.tolist()==result['scores']
        arms = result['arms']
        assert arms['q95']['value']==sorted(scores)[10126]
        for a,arm in arms.items():
            members = result['ids'][a]
            if len(members)==4:
                assert arm['value']==scores[teams.index(members)]
            elif members:
                assert arm['value']==sum(members[0] in t['hits'] for t in group)
            else:
                assert arm['value']==sum(sum(t['analytic'])==0 for t in group)
            assert all(arm['costs'][q]<=n for q,n in plan['caps'].items())
            for metric,field,setup in [('vector_subtractions','cost','vectors'),('priority_calls','calls','calls')]:
                charge = sum(t['ops'][m][field] for t in group for m in members)
                if a in ('live','sham'):
                    charge += sel['train'][setup]+val[setup]
                assert arm['costs'][metric]==charge
        price = pairs['rows'][k]
        assert price['candidate']==arms['live'] and price['valid']==(bool(seen) and ledger['confirmed'])
        assert price['baseline']==max((arms[a] for a in RIVALS),key=lambda r:r['value'])
        assert price['signal']==max(0,arms['live']['value']-arms['coverage']['value']) and not price['noise']
        print(k,'verified',len(teams)*16,'routes',flush=True)
    print('Independent verification CPU',process_time()-start)


if __name__=='__main__':
    verify()
