"""Independent corner certificates, syntax expansion and held-out scoring.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bytecode.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer of a learned language across anonymous image operators
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
import json
from itertools import product
from time import process_time
import numpy as np
from byte_examples import ROOT,images,cases,tests,grid,source,random_rows
from audit_bytecode import PLAN,PIN
from hashlib import sha256


def expand(expr,library):
    if isinstance(expr,str):
        assert len(expr)==1 and expr in '01abcdef'
        return expr
    i,u,v = expr
    body = (['ab-']+library)[i]
    return body.translate(str.maketrans({'a':expand(u,library),'b':expand(v,library)}))


def independent(code,x):
    # Recursive right-to-left parser, with signed widening before each clip.
    def parse(i):
        op = code[i]
        if op=='-':
            r,j = parse(i-1)
            l,j = parse(j)
            return (l-r).clip(min=0),j
        if op in '01':
            return np.full(len(x),255*int(op),dtype=np.int32),i-1
        return x[:,ord(op)-97].astype(np.int32),i-1
    y,end = parse(len(code)-1)
    assert end==-1
    return y


def truth(key,j,x):
    x = x.astype(np.int32)
    mid = x.shape[1]//2
    def take(z):
        return np.sort(z,axis=1)[:,(-1 if j%2 else 0)]
    if key.startswith('extrema'):
        return abs(take(x[:,:mid])-take(x[:,mid:]))
    if key.startswith('channel'):
        return take(abs(x[:,:mid]-x[:,mid:]))
    return take(abs(x[:,1:]-x[:,:-1]))


def layers(x,corner):
    x = x.astype(np.int32)
    weights = 2**np.arange(x.shape[1]-1,-1,-1)
    last = np.zeros(len(x),dtype=np.int32)
    out = np.zeros(len(x),dtype=np.int32)
    for level in np.sort(x,axis=1).T:
        out += (level-last)*corner[(x>=level[:,None])@weights]
        last = level
    return out+(255-last)*corner[0]


def verify():
    start = process_time()
    assert __debug__ and sha256(PLAN.read_bytes()).hexdigest()==PIN
    libs,rows,ledger,pairs = [json.loads((ROOT/('bytecode_'+name+'.json')).read_bytes())
                              for name in ('library','programs','ledger','pairs')]
    assert pairs['plan_sha256']==PIN and libs['live']==libs['rename']
    m = libs['live']['macros']
    source_x,source_y = source(grid(2,range(256)))
    for code in m:
        assert code.count('-')<=5 and any(np.array_equal(independent(code,source_x),y) for y in source_y)
    assert libs['cold']['macros']==[]
    for i in range(len(m)):
        assert libs['omit'+str(i)]['macros']==m[:i]+m[i+1:]
    files = images()
    for key,j,n,s in cases(json.loads(PLAN.read_bytes())['holdouts']):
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
            assert p==expand(r['expression'],libs[a]['macros']) and p.count('-')<=256
            assert np.array_equal(independent(p,train),y)
            programs.add(p)
        for name,x in tests(n,s,files):
            assert item['lengths'][name]==len(x)
            y = truth(key,j,x)
            assert item['errors']['analytic'][name]==np.count_nonzero(layers(x,corner)!=255*y)
            for p in programs:
                errors = np.count_nonzero(independent(p,x)!=y)
                assert all(item['errors'][a][name]==errors for a,r in item['ops'].items() if r['code']==p)
    for key,data in ledger['tasks'].items():
        t = ledger['scores'][key]['arms']
        for a in t:
            assert t[a]['value']==sum(r['errors'][a] is not None and sum(r['errors'][a].values())==0 for r in data)
            c = t[a]['costs']
            assert c['fit_subtractions']==(libs[a]['cost']+sum(r['ops'][a]['cost'] for r in data)
                                            if a!='analytic' else 0)
            assert all(c[k]<=v for k,v in json.loads(PLAN.read_bytes())['caps'].items())
        entry = pairs['rows'][key]
        assert entry['candidate']==t['live'] and entry['baseline']==max(
            (t[a] for a in ('cold','short','analytic')),key=lambda d:d['value'])
        assert entry['signal']==max(0,t['live']['value']-t['cold']['value'])
        assert entry['noise']==0 and entry['valid']
    print('Checked all programs, omissions, blind outputs and forcing certificates. CPU',process_time()-start)


if __name__=='__main__':
    verify()
