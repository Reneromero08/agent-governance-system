"""Independently refit the expressions, reconstruct decisions and grade every emitted answer.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_aftermath.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce a measurement strategy from the cost of earlier decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import fsum
from time import process_time
import json
import numpy as np

from audit_aftermath import ROOT,OLD,PIN,ARCHIVE,preflight,open_record,digest
from verify_active_reads import rebuild,decision,h,independent,grid,tests,images


def describe(z):
    n = len(z)
    if n<=10:
        # Each row sees its own multiplicity. The first such row names a bucket.
        same = z[:,None,:]==z[None,:,:]
        multiplicity = same.sum(axis=1)
        first = np.arange(n)[:,None]==same.argmax(axis=1)
        metrics = (first.sum(0),(multiplicity==1).sum(0),(multiplicity-1).sum(0))
    else:
        a = z+256*np.arange(128)
        counts = np.bincount(a.ravel(),minlength=32768).reshape(128,256)
        metrics = ((counts>0).sum(1),(counts==1).sum(1),(counts**2).sum(1)-n)
    return [n]+[int(v) for u in metrics for v in (u.min(),u.sum(),u.max())]


def refit(records,depth=0):
    n = len(records)
    total = sum(y for _,y in records)
    best = Fraction(total**2,n)
    chosen = None
    if depth<4:
        for j in range(len(records[0][0])):
            for cut in sorted({x[j] for x,_ in records}):
                left = [y for x,y in records if x[j]<=cut]
                m = len(left)
                if min(m,n-m)<6:
                    continue
                a = sum(left)
                score = Fraction(a*a,m)+Fraction((total-a)**2,n-m)
                if score>best:
                    chosen,best = (j,cut),score
    if chosen is None:
        return [total,n]
    j,t = chosen
    return [j,t,*[refit([(x,y) for x,y in records if (x[j]<=t)==b],depth+1) for b in (True,False)]]


def rebuild_menu(f):
    x = np.concatenate([np.array(list(product([0,255],repeat=5)),dtype='i2'),
                        np.random.default_rng(f).integers(1,255,size=(96,5),dtype='i2')])
    return x,*rebuild(x)


def refit_all():
    old = open_record((ROOT/'active_reads.holo').read_bytes(),ARCHIVE,OLD)
    x,m,_ = rebuild_menu(120240)
    assert digest(x.tobytes())==old['menu_pin'] and digest(m.tobytes())==old['behavior_pin']
    records,success = [],[]
    paid = 0
    for k in sorted(old['trials']):
        for r in old['trials'][k]:
            live = r['live']
            mask = np.ones(len(m),dtype=bool)
            for i,(q,y,n) in enumerate(live['trace']):
                mask &= m[:,q]==y
                paid += 1
                assert int(mask.sum())==n
                if i==7 or n==1:
                    continue
                cost = (len(live['trace'])-1-i if live['answer'] is not None else 8-i)
                pair = describe(m[mask]),cost
                records.append(pair)
                if live['answer'] is not None:
                    success.append(pair)
            assert (np.where(mask)[0].tolist()==[live['answer']] if live['answer'] is not None else mask.sum()>1)
    assert paid==697
    rng = np.random.default_rng(130240)
    mixed = list(records)
    for b in range(16):
        ids = [i for i,(x,_) in enumerate(records) if 2**b<=x[0]<2**(b+1)]
        if ids:
            for i,j in zip(ids,rng.permutation(ids)):
                mixed[i] = records[i][0],records[j][1]
    rules = dict(live=refit(records),erased=refit(success),size=refit([(x[:1],y) for x,y in records]),
                 shuffled=refit(mixed))
    return dict(archive=ARCHIVE,visits=len(records),misses=len(records)-len(success),rules=rules)


def evaluate(x,k,j):
    a,b,c,d,e = x.astype(np.int32)[:,np.random.default_rng(100*int(k.split('_')[1])+j).permutation(5)].T
    s,r,q,p = map(int,np.base_repr(j,base=3).zfill(4))
    def op(t,u,v):
        if t==0:
            return np.where(u>v,u-v,0)
        if t==1:
            return np.minimum(u+v,510-u-v)
        return np.maximum(u,v)-np.minimum(u,v)
    u,v = op(p,b,c),op(q,d,e)
    return op(s,op(r,a,u),v) if k.startswith('canopy') else op(s,a,op(r,u,v))


def paths(tree,f):
    if len(tree)==2:
        return tree[0]/tree[1]
    return paths(tree[2+int(f[tree[0]]>tree[1])],f)


def verifier(m,rules):
    @lru_cache(maxsize=65536)
    def stats(b):
        return describe(m[np.frombuffer(b,dtype=np.int64)])

    @lru_cache(maxsize=None)
    def pick(b,used,rule):
        ids = np.frombuffer(b,dtype=np.int64)
        z = m[ids]
        if rule in ('parent','entropy','minimax','collision'):
            return decision(z,set(used),'live' if rule=='parent' else rule)
        def rank(q):
            labels,n = np.unique(z[:,q],return_counts=True)
            if rule=='single':
                cost = -int((n==1).sum())
            else:
                costs = []
                for y,c in zip(labels.tolist(),n.tolist()):
                    if c==1:
                        continue
                    f = [c] if rule=='size' else stats(ids[z[:,q]==y].tobytes())
                    costs.append(f[7] if rule=='project' else c*paths(rules[rule],f))
                cost = round(fsum(costs),8)
            return cost,-h(n),q
        return min(set(range(128))-set(used),key=rank)
    return pick


def load(name):
    raw = (ROOT/('aftermath_'+name+'.holo')).read_bytes()
    return open_record(raw,digest(raw),'compass.aftermath.'+name)


def check_scores(k,rows,summary,rules,price,plan):
    def size(tree):
        return 1 if len(tree)==2 else 1+sum(map(size,tree[2:]))
    def wider(tree):
        return len(tree)==4 and (tree[0]>0 or any(map(wider,tree[2:])))
    rivals = ['parent','entropy','collision','minimax','single','project','size','shuffled','erased']
    scores = {}
    for a in ['live','rename',*rivals]:
        items = [r[a] for r in rows]
        lengths = [len(t['trace']) for t in items]
        good = [t for t in items if t['credit']]
        value = sum(sum(len(t['trace'])<=d for d in range(1,9)) for t in good)
        wrong = sum(t['answer'] is not None for t in items)-len(good)
        tree = rules.get('live' if a=='rename' else a)
        cost = dict(paid=sum(lengths),per_case=max(lengths),programs=26880,simulated_cells=3440640,
                    decisions=sum(lengths),archive_reads=697 if tree else 0,tree_nodes=size(tree) if tree else 0)
        assert all(cost[c]<=n for c,n in plan['caps'].items())
        assert summary['arms'][a]==dict(success=len(good),value=value,wrong=wrong,costs=cost)
        scores[a] = value
    best = max(rivals,key=scores.get)
    diff = {a:scores['live']-s for a,s in scores.items()}
    repair = [i for i,r in enumerate(rows) if r['live']['credit'] and r['parent']['answer'] is None]
    loss = [i for i in repair if rows[i]['erased']['credit']==0]
    live = summary['arms']['live']
    gain = bool(repair) and diff['parent']>=9 and live['success']>=65 and not live['wrong']
    signal = max(0,min(diff[a] for a in ['erased','parent','shuffled','size']))
    specific = gain and bool(loss) and signal>=9 and wider(rules['live'])
    assert summary['delta']==diff and best==summary['best'] and repair==summary['rescued']
    assert loss==summary['lost'] and gain==summary['improved'] and specific==summary['specific']
    for name,a in [('candidate','live'),('baseline',best)]:
        assert price[name]=={p:summary['arms'][a][p] for p in ('value','costs')}
    assert price['signal']==signal and price['noise']==price['uncertainty']==0
    assert price['valid']==(specific and summary['arms'][best]['wrong']==0)
    print(k,'verified',scores,flush=True)


def verify():
    start = process_time()
    plan = preflight()
    policy = refit_all()
    assert policy==load('policy')
    rules = policy['rules']
    print('Independent fit verified',flush=True)
    decisions = load('decisions')
    ledger,pairs = [json.loads((ROOT/f'aftermath_{n}.json').read_bytes()) for n in ('ledger','pairs')]
    assert pairs['plan_sha256']==PIN and pairs['trials']==['induced-cost']
    files = images()
    for k in plan['holdouts']:
        key = int(k.split('_')[1])
        x,m,groups = rebuild_menu(key)
        saved = decisions[k]
        assert saved['menu']==digest(x.tobytes()) and saved['matrix']==digest(m.tobytes()) and saved['n']==len(m)
        pick = verifier(m,rules)
        rows = ledger['trials'][k]
        assert len(rows)==len(saved['rows'])==81
        answers = {}
        for j,row in enumerate(rows):
            assert row['live']==row['rename'] and set(row)==set(saved['rows'][j])
            errors = {}
            for a,t in row.items():
                assert saved['rows'][j][a]==dict(trace=t['trace'],answer=t['answer'])
                ids = np.arange(len(m),dtype=np.int64)
                used = set()
                assert 1<=len(t['trace'])<=8
                for q,y,n in t['trace']:
                    assert q not in used and len(ids)>1
                    assert q==pick(ids.tobytes(),tuple(sorted(used)),'live' if a=='rename' else a)
                    assert int(evaluate(x[[q]],k,j)[0])==y
                    ids = ids[m[ids,q]==y]
                    assert len(ids)==n>0
                    used.add(q)
                b = t['answer']
                if b is not None:
                    assert ids.tolist()==[b]
                    answers[str(b)] = groups[b][0]
                    errors[b] = []
                else:
                    assert len(ids)>1 and len(used)==8
            for _,batch in [('corners',grid(5)),*tests(5,100*key+j,files)]:
                truth = evaluate(batch,k,j)
                for b in errors:
                    errors[b].append(int(np.count_nonzero(independent(groups[b][0],batch)!=truth)))
            for t in row.values():
                assert errors.get(t['answer'])==t['errors']
                assert t['credit']==(9-len(t['trace']) if t['answer'] is not None and not any(t['errors']) else 0)
        assert saved['answers']==answers
        check_scores(k,rows,ledger['summary'][k],rules,pairs['rows'][k],plan)
    print('Independent verification CPU',process_time()-start)


if __name__=='__main__':
    verify()
