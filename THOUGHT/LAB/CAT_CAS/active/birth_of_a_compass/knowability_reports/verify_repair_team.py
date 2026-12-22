"""Recompute rehearsal edges, interventions and blind program execution independently.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_repair_team.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn directed rescue from prior execution failures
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
from audit_repair_team import preflight,PIN,KIND,open_record,digest,RIVALS


def op(a,b,label,exposure):
    if label:
        return np.minimum(a+b,510-a-b) if exposure else np.maximum(a,b)-np.minimum(a,b)
    return (a-b).clip(min=0)


def truth(x,exposure,j,seed):
    a,b,c,d,e = x.astype(np.int32)[:,np.random.default_rng(10000000+seed).permutation(5)].T
    left = op(a,b,j&1,exposure)
    right = op(c,d,j&2,exposure)
    return op(op(left,right,j&4,exposure),e,j&8,exposure)


def replay(tree,x,flag):
    if isinstance(tree,str):
        return independent(tree,x)
    i,l,r = tree
    return op(replay(l,x,flag),replay(r,x,flag),i,flag)


def verify():
    start = process_time()
    plan = preflight()
    practice,sel,programs,ledger,pairs = [json.loads((ROOT/f'repair_{n}.json').read_bytes())
                             for n in ('practice','selection','programs','ledger','pairs')]
    raw = (ROOT/'repair_team.holo').read_bytes()
    packet = open_record(raw,digest(raw),KIND)
    teams = [list(t)+[41] for t in combinations(range(41),3)]
    assert len(teams)==10660 and pairs['plan_sha256']==PIN
    wins = [set() for _ in range(42)]
    work = dict(vectors=practice['counts']['screen'],calls=0)
    assert len(practice['rows'])==64
    for j,t in enumerate(practice['rows']):
        s = (100031+j//32)*100+j%32
        assert s==t['seed']
        x = np.vstack((grid(4),random_rows(4,128,s),grid(4,(0,1,127,254,255)),random_rows(4,1024,s+50000000)))
        y = replay(t['tree'],x,j<32)
        def size(tree):
            if isinstance(tree,str):
                return 0
            return (1 if not tree[0] else 6 if j<32 else 5)+size(tree[1])+size(tree[2])
        work['vectors'] += 2*size(t['tree'])
        for i,r in enumerate(t['ops']):
            work['vectors'] += r['cost']+(r['code'] or '').count('-')
            work['calls'] += r['calls']
            good = False
            if r['code']:
                pred = independent(r['code'],x)
                assert np.array_equal(pred[:144],y[:144])
                good = np.array_equal(pred,y)
            assert good==(i in t['hits'])
            if good:
                wins[i].add(j)
    for i,x in enumerate(wins):
        for m,y in enumerate(wins):
            assert sum(1<<j for j in y-x)==sel['edges'][i][m]
    def merit(team):
        a,b,c = [wins[i]-wins[41] for i in team[:3]]
        return len(a|b|c),min(len(a-b-c),len(b-a-c),len(c-a-b)),sum(map(len,(a,b,c)))
    best = max(range(len(teams)),key=lambda i:merit(teams[i]))
    assert packet['ids']==teams[best]==sel['ids']['live']
    rules = [r['rule'] for r in json.loads((ROOT/'search_choice.json').read_bytes())['slate']]+['corr']
    assert packet['priorities']==[rules[i] for i in teams[best]]
    print('All practice predictions and directed sets verified',flush=True)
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
                assert routes[i]==(41 if ops[41]['code'] else min(options)[2] if options else 255)
            for ix,(name,x) in enumerate([('corners',grid(5)),*tests(5,s,files)]):
                assert item['lengths'][ix]==[name,len(x)]
                y = truth(x,flag,j,s)
                assert item['analytic'][ix]==np.count_nonzero(layers(x,np.asarray(item['corner']))!=255*y)
                for p in codes:
                    assert item['errors'][p][ix]==np.count_nonzero(independent(p,x)!=y)
            hits = [i for i,r in enumerate(ops) if r['code'] and sum(item['errors'][r['code']])==0]
            assert hits==item['hits']
            scores += np.isin(np.frombuffer(routes,dtype=np.uint8),hits)
            if (not ops[41]['code'] and routes[best] in hits and
                    len(set(teams[best])&set(hits))==1):
                seen.append([j,routes[best]])
        assert seen==result['witnesses'] and scores.tolist()==result['scores']
        arms = result['arms']
        assert arms['q95']['value']==sorted(scores)[10126]
        assert arms['sham95']['value']==sorted(scores[teams.index(t)] for t in sel['shams'])[189]
        for m in teams[best][:3]:
            outcomes = []
            for j,t in enumerate(group):
                ops = t['ops']
                opts = [(ops[n]['code'].count('-'),ops[n]['code'],n) for n in teams[best]
                        if n!=m and ops[n]['code']]
                returned = 41 if ops[41]['code'] else min(opts)[2] if opts else 255
                if returned in t['hits']:
                    outcomes.append(j)
            assert outcomes==result['cuts'][str(m)]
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
                if a in ('live','greedy','strength','single','sham95'):
                    charge += work[setup]
                assert arm['costs'][metric]==charge
        price = pairs['rows'][k]
        assert price['candidate']==arms['live'] and price['valid']==bool(seen)
        assert price['baseline']==max((arms[a] for a in RIVALS),key=lambda r:r['value'])
        assert price['signal']==max(0,arms['live']['value']-arms['primary']['value']) and not price['noise']
        print(k,'verified',len(teams)*16,'routes',flush=True)
    print('Independent verification CPU',process_time()-start)


if __name__=='__main__':
    verify()
