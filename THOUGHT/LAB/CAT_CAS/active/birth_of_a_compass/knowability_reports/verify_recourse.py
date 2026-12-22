"""Independent guard enumeration, transition witnesses and external grades.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_recourse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover and reuse certified substitutions of the observer's own experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
import json
from time import process_time
import numpy as np

from audit_recourse import preflight,open_record,digest,ROOT,check
from verify_aftermath import rebuild_menu,verifier,evaluate,images,grid,tests,independent
from verify_active_reads import h


def load(name):
    raw = (ROOT/f'recourse_{name}.holo').read_bytes()
    return open_record(raw,digest(raw),'compass.recourse.'+name)


def partition_bank():
    # Generate by insertion into existing blocks or a new block.
    bank = [()]
    tally = Counter()
    for n in range(1,7):
        bank = [r+(b,) for r in bank for b in range(len(set(r))+1)]
        for u,v in product(bank,repeat=2):
            a,b,j = len(set(u)),len(set(v)),len(set(zip(u,v)))
            tally[((1,n,a,b,j),b==j and a<b)] += 1
    return sorted(tally.items())


def test(l,x):
    a,b = list(combinations(x,2))[l//3]
    return (a==b,a<b,a>b)[l%3]


def derive(bank):
    choices = []
    for n in (1,2):
        for rule in combinations(range(30),n):
            ids = [i for i,((x,_),_) in enumerate(bank) if all(test(l,x) for l in rule)]
            if ids and all(bank[i][0][1] for i in ids):
                support = sum(1<<i for i in ids)
                joint = sum(l//3 in (3,6,8,9) for l in rule)
                choices.append((n+joint,-sum(bank[i][1] for i in ids),rule,support))
    return {r:s for _,_,r,s in sorted(choices)}


def fresh(x,k,j):
    seed = int(k.split('_')[1])*100+j
    cols = np.random.default_rng(seed).permutation(5)
    vals = list(x.astype(np.int32)[:,cols].T)
    if k.startswith('spire'):
        vals.reverse()
    v = vals[0]
    for i,u in enumerate(vals[1:]):
        left,right = (v,u) if k.startswith('ladder') else (u,v)
        op = j//3**i%3
        if op==0:
            v = np.where(left>right,left-right,0)
        elif op==1:
            v = np.minimum(left+right,510-left-right)
        else:
            v = np.maximum(left,right)-np.minimum(left,right)
    return v


def inspect(k,tree,masks):
    x,m,g = rebuild_menu(int(k.split('_')[1]))
    select = verifier(m,{'live':tree})

    @lru_cache(maxsize=4096)
    def choices(raw,q):
        z = m[np.frombuffer(raw,dtype=np.int64)]
        a = len(set(z[:,q].tolist()))
        options = []
        for i,col in enumerate(z.T):
            values,n = np.unique(col,return_counts=True)
            f = (1,len(z),a,len(values),len(set((z[:,q].astype(int)+256*col.astype(int)).tolist())))
            options.append((-h(n),i,f))
        return [(i,f) for _,i,f in sorted(options)]

    def replay(j,t,mode,book,block,learning):
        ids = np.arange(len(m),dtype=np.int64)
        used = set()
        assert len(t['steps'])==len(t['trace']) and 1<=len(t['trace'])<=8
        for (q,y,n),(start,moves,pre,post,pin) in zip(t['trace'],t['steps']):
            assert len(ids)>1 and pre==len(book)
            raw = ids.tobytes()
            args = raw,tuple(sorted(used))
            rule = mode if mode in ('entropy','collision') else 'live'
            assert start==select(*args,rule)
            p = start
            if mode=='filter' and len(set(m[ids,p].tolist()))==1:
                p = select(*args,'entropy')
            expected = []
            while mode in ('live','direct'):
                options = [(i,f) for i,f in choices(raw,p) if i not in used]
                hit = None
                seen = False
                if mode=='live':
                    for l,r in enumerate(book):
                        candidates = [(i,f) for i,f in options if all(test(t,f) for t in r)]
                        if candidates:
                            seen = True
                            if masks[r] not in block:
                                hit = l,*candidates[0]
                                break
                if hit is None and (mode=='direct' or (learning and not seen and len(book)<12)):
                    targets = [(i,f) for i,f in options if f[3]==f[4] and f[3]>f[2]]
                    if targets:
                        i,f = targets[0]
                        if mode=='direct':
                            hit = -1,i,f
                        else:
                            r = next((r for r in masks if all(test(l,f) for l in r)),None)
                            if r:
                                assert masks[r] not in [masks[b] for b in book]
                                book.append(r)
                                if masks[r] not in block:
                                    hit = len(book)-1,i,f
                if hit is None:
                    break
                l,i,f = hit
                assert f[2]<f[3]==f[4]
                expected.append([l,p,i,list(f)])
                p = i
            assert post==len(book) and expected==moves and p==q and q not in used
            fn = evaluate if learning else fresh
            assert int(fn(x[[q]],k,j)[0])==y
            ids = ids[m[ids,q]==y]
            assert len(ids)==n and digest(ids.tobytes())==pin
            used.add(q)
        if len(ids)==1:
            assert t['answer']==ids[0]
        else:
            assert len(used)==8 and t['answer'] is None
    return x,m,g,replay


def verify():
    start = process_time()
    plan,old,tree = preflight()
    result = load('discovery')
    bank = partition_bank()
    masks = derive(bank)
    assert sum(w for _,w in bank)==result['comparisons']
    runs = result['runs']
    book = list(map(tuple,runs['live']['book']))
    proof = list(dict.fromkeys(tuple(t) for run in runs.values() for t in run['book']))
    assert set(proof)==set(map(tuple,result['proof_order']))
    assert check(result['proof_order'])==result['certificate']
    blocks = {'live':set(),'off':set(masks.values())}
    blocks.update({'drop'+str(i):{masks[t]} for i,t in enumerate(book)})
    assert set(runs)==set(blocks)
    books = {a:[] for a in runs}
    for k in old:
        _,_,_,replay = inspect(k,tree,masks)
        for name,run in runs.items():
            assert len(run['rows'][k])==81
            for j,t in enumerate(run['rows'][k]):
                replay(j,t,'live',books[name],blocks[name],True)
        print('rehearsal verified',k,flush=True)
    for name,run in runs.items():
        assert run['book']==list(map(list,books[name]))
        assert run['masks']==[masks[t] for t in books[name]]
        assert run['paid']==sum(len(t['trace']) for g in run['rows'].values() for t in g)<=1296
    events = result['relations']['events']
    assert len(events)==len(book)
    for b,event in enumerate(events):
        k,j,i = event['key'],event['case'],event['step']
        _,changes,pre,post,_ = runs['live']['rows'][k][j]['steps'][i]
        assert pre<=b<post and event['trigger'] in [v for l,_,_,v in changes if l==b]
        assert tuple(event['alone'])==book[b]==next(r for r in masks if all(test(l,event['trigger']) for l in r))
    edges = result['relations']['edges']
    assert {(e['a'],e['b']) for e in edges}==set(combinations(range(len(book)),2))
    eligible = []
    for e in edges:
        a,b = e['a'],e['b']
        ma,mb = masks[book[a]],masks[book[b]]
        event = events[b]
        k,j,h = event['key'],event['case'],event['step']
        ko = runs['drop'+str(a)]
        r,t = runs['live']['rows'][k][j],ko['rows'][k][j]
        gone = not any(x & mb==mb for x in ko['masks']+runs['off']['masks'])
        different = h>0 and all(r['steps'][h-1][-1]!=s[-1] for s in t['steps'])
        independent_masks = ma & mb not in (ma,mb)
        changed = [i for i,(s,v) in enumerate(zip(r['steps'][:h],t['steps']))
                   if a in [m[0] for m in s[1]] and r['trace'][i][0]!=t['trace'][i][0] and s[-1]!=v[-1]]
        assert (gone,different,independent_masks,changed)==tuple(e[z] for z in ('gone','different','incomparable','changed'))
        assert e['passed']==bool(gone and different and independent_masks and changed)
        if e['passed']:
            eligible.append([a,b])
    verify_transfer(plan,tree,masks,book,runs['live']['paid'],eligible)
    print('verification CPU',process_time()-start)


def verify_transfer(plan,tree,masks,book,paid,eligible):
    saved = load('transfer')
    ledger,pairs = [json.loads((ROOT/f'recourse_{n}.json').read_bytes()) for n in ('ledger','pairs')]
    assert pairs['trials']==['recourse'] and pairs['plan_sha256']==digest((ROOT.parents[3]/'_research/gates/compass-counterfactual/044.plan.json').read_bytes())
    rivals = ['parent','filter','direct','entropy','collision']
    files = images()
    for k in plan['holdouts']:
        x,m,g,replay = inspect(k,tree,masks)
        d = saved[k]
        assert d['matrix']==digest(m.tobytes()) and d['n']==len(m)
        rows = ledger['trials'][k]['rows']
        assert len(rows)==len(d['rows'])==81
        answers = {}
        for j,row in enumerate(rows):
            assert row['live']==row['rename']
            assert set(row)==set(['live','rename',*rivals]+['drop'+str(i) for i in range(len(book))])
            errors = {}
            for name,t in row.items():
                assert d['rows'][j][name]=={key:t[key] for key in ('trace','steps','answer')}
                block = {masks[book[int(name[4:])]]} if name.startswith('drop') else set()
                replay(j,t,name if name in rivals else 'live',book,block,False)
                if t['answer'] is not None:
                    a = t['answer']
                    answers[str(a)] = g[a][0]
                    errors[a] = []
            seed = 100*int(k.split('_')[1])+j
            for _,batch in [('corners',grid(5)),*tests(5,seed,files)]:
                y = fresh(batch,k,j)
                for a in errors:
                    errors[a].append(int(np.count_nonzero(independent(g[a][0],batch)!=y)))
            for t in row.values():
                assert t['errors']==errors.get(t['answer'])
                assert t['credit']==(9-len(t['trace']) if t['answer'] is not None and not any(t['errors']) else 0)
        assert answers==d['answers']
        summary = ledger['summary'][k]
        for name,arm in summary['arms'].items():
            ts = [r[name] for r in rows]
            ns = [len(t['trace']) for t in ts]
            assert sum(t['credit'] for t in ts)==arm['value']
            assert sum(t['credit']>0 for t in ts)==arm['exact']
            assert sum(t['answer'] is not None and not t['credit'] for t in ts)==arm['wrong']
            assert sum(len(s[1]) for t in ts for s in t['steps'])==arm['edits']
            costs = dict(paid=sum(ns),per_case=max(ns),programs=26880,simulated_cells=3440640,
                         rehearsal_reads=0 if name in rivals else paid,laws=0 if name in rivals else len(book))
            assert costs==arm['costs'] and all(costs[q]<=v for q,v in plan['caps'].items())
        arms = summary['arms']
        best = max(rivals,key=lambda a:arms[a]['value'])
        delta = {a:arms['live']['value']-r['value'] for a,r in arms.items()}
        assert summary['best']==best and delta==summary['delta']
        eligible = [[a,b] for a,b in eligible if delta['drop'+str(b)]>0]
        price = pairs['rows'][k]
        assert price['noise']==price['uncertainty']==0 and price['signal']==max(0,delta['parent'])
        for which,a in [('candidate','live'),('baseline',best)]:
            assert price[which]=={key:arms[a][key] for key in ('value','costs')}
        print(k,'verified',flush=True)
    assert sorted(eligible)==sorted(ledger['chains'])
    for k,d in ledger['summary'].items():
        r = d['arms']['live']
        assert pairs['rows'][k]['valid']==bool(eligible and r['edits'] and not r['wrong'] and not d['arms'][d['best']]['wrong'])


if __name__=='__main__':
    verify()
