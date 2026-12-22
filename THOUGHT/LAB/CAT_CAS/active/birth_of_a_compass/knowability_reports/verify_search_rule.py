"""Check choice, costs, syntax and every blind prediction by independent execution.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_search_rule.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a beam priority from failed self-reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
from itertools import product
from hashlib import sha256
import json
from time import process_time
import numpy as np
from byte_examples import ROOT,grid,random_rows,images,tests
from verify_bytecode import independent,expand,layers
from feedback_service import cases
from audit_search_rule import RIVALS,RETAIN,preflight,PIN
from verify_feedback import truth as old_truth,score


def truth(key,j,x):
    if key.startswith('accumulation'):
        seed = 100*int(key.split('_')[-1])+j+10000000
        data = x[:,np.random.default_rng(seed).permutation(x.shape[1])]
        return 255-np.maximum(0,255-score(data[:,:2])-score(data[:,1+j%2:3+j%2]))
    return old_truth(key,j,x)


def verify():
    assert __debug__
    start = process_time()
    plan = preflight()
    sel,setup,rows,ledger,pairs = [json.loads((ROOT/f'search_{k}.json').read_bytes())
                                   for k in ('choice','setup','programs','ledger','pairs')]
    library = json.loads((ROOT/'feedback_verification.json').read_bytes())['live']['installed']
    assert pairs['plan_sha256']==PIN
    slate = sel['slate']
    assert len(set(t['rule'] for t in slate))==len(slate)==41
    winner = min(slate,key=lambda t:(20-len(t['hits']),t['error'],t['cost'],len(t['rule']),t['rule']))
    assert sel['live']==winner['rule']
    assert sel['sham']==slate[(slate.index(winner)+sel['offset'])%41]['rule']
    assert sel['sham']!=sel['live']
    practice = slate+list(setup['scores'].values())
    assert setup['calls']==len(practice)*20==880
    assert setup['scalar']==sel['train']['scalar']+setup['test']['scalar']+sum(
        t['cost']*32+sum((p or '').count('-')*96 for p in t['programs']) for t in practice)
    files = images()
    inverse = []
    for key,j,n,s in cases(plan['holdouts']+RETAIN):
        item = ledger['tasks'][key][j]
        assert rows[key][j]=={k:item[k] for k in rows[key][j]}
        corner = np.asarray(item['corner'])
        b = np.asarray(list(product([0,255],repeat=n)))
        assert np.array_equal(truth(key,j,b),corner)
        train = np.vstack((b,random_rows(n,128,s))).astype(np.int16)
        y = truth(key,j,train)
        # Post-score inspection only. No fitting or changed pass conditions.
        if key in plan['holdouts']:
            expression = item['ops']['corr']['expression']
            term = expression[2] if key.startswith('overlap') else expression[2][1]
            assert term[:2]==[0,'1'] and term[2][0]==1
            z = independent(expand(term,library),train)
            inverse.append(float(np.corrcoef(z,y)[0,1]))
        assert sha256(train.tobytes()+y.astype(np.int16).tobytes()).hexdigest()==item['input_sha']
        assert item['ops']['live']==item['ops']['reverse']
        programs = set()
        for a,r in item['ops'].items():
            p = r['code']
            if p is None:
                assert item['errors'][a] is None
                continue
            assert p==expand(r['expression'],library) and p.count('-')<=256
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
            paid = a in ('live','sham','reverse')
            assert c['fit_scalar_subtractions']==(setup['scalar'] if paid else 0)+sum(
                r['ops'][a]['cost']*r['rows'] for r in data if a!='analytic')
            assert all(c[k]<=v for k,v in plan['caps'].items())
        if key in plan['holdouts']:
            entry = pairs['rows'][key]
            assert entry['candidate']==arms['live'] and entry['baseline']==max(
                (arms[a] for a in RIVALS),key=lambda d:d['value'])
            assert entry['signal']==max(0,arms['live']['value']-arms['old']['value'])
            assert entry['noise']==0
    print('Post-score correlations of complemented intermediates',inverse)
    print('Verified winner, credit shift, costs and all blind predictions. CPU',process_time()-start)


if __name__=='__main__':
    verify()
