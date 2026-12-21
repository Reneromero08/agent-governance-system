"""Check the intervention ledger against regenerated firmware and the parity proof.

FRAME: readout
OFF-FRAME: anonymous joint dispatcher tests learned from local measurements
CARRIER: catalytic_tape
REPRO: python3 -B audit_protocol_induction.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing whether a retained observation causes a second language expansion
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
import json
from itertools import product
from random import Random
from time import process_time
from audit_vantage import ROOT,pack,digest,open_record
from audit_protocol_induction import read_plan
from verify_recursive_protocol import profile,decode,encode,match,load


def forms(tree):
    assert set(tree)=={'recipe'}
    return tree['recipe']


def verify_fit(logs,tree,devices,erase=False):
    tables = []
    cursor = [32]*len(logs)
    for log,(sensitive,flip) in zip(logs,devices,strict=True):
        table = [[1+int(not erase and j==sensitive[i]) for j in range(8)]
                 for i in range(4)]
        assert log['p']==[[i,j,table[i][j]] for i in range(4) for j in range(8)]
        assert log['q'][:32]==[encode([(1,i,None)],[j]*4)+'?'
                               for i in range(4) for j in range(8)]
        tables.append(table)

    def lookup(k,seq):
        view = [None]*4
        for _,i,j in seq:
            assert view[i] in (None,j)
            view[i] = j
        outcome = match(view,seq,*devices[k])
        assert logs[k]['q'][cursor[k]]==encode(seq,view)+outcome
        cursor[k] += 1
        return None if outcome=='?' else int(outcome)

    meta = dict(scores=[],interventions=[],best=0)
    rng = Random(482399)
    tried = set()
    def rev(v):
        return [(-s,i,j) for s,i,j in reversed(v)]
    for _ in range(6400):
        n = rng.randrange(2,5)
        stations = rng.sample(range(4),n)
        terms = []
        for i in stations:
            labels = tables[0][i]
            h = rng.choice(sorted(set(labels)))
            terms.append([(1,i,labels.index(h))])
        v = terms.pop(0)
        while terms:
            u = terms.pop(0)
            room = 4-len(terms)
            alternatives = [v+u,v+rev(u)]
            if 2*len(v)+1<=room:
                alternatives.append(v+u+rev(v))
            if 2*len(v)+2<=room:
                alternatives.append(v+u+rev(v)+rev(u))
            v = rng.choice(alternatives)
        if tuple(v) in tried:
            continue
        tried.add(tuple(v))
        answer = lookup(0,v)
        meta['scores'].append(answer)
        if answer is not None:
            break
        if len(tried)==320:
            assert tree is None
            return meta,cursor
    else:
        assert tree is None
        return meta,cursor

    assert sorted(i for s,i,j in v)==[0,1,2,3]
    selectors = {}
    valid = True
    for site in range(4):
        cut = lookup(0,[entry for entry in v if entry[1]!=site])
        assert cut is None
        good = set()
        bad = set()
        for u,h in enumerate(tables[0][site]):
            test = [(s,i,u if i==site else j) for s,i,j in v]
            (bad if lookup(0,test) is None else good).add(h)
        valid &= bool(good) and not (good & bad)
        selectors[site] = sorted(good)
        meta['interventions'].append([site,cut,[[h,h in good] for h in sorted(good|bad)]])
    if valid:
        meta['best'] = 1
        for k,row in enumerate(tables[1:],1):
            test = []
            for s,i,_ in v:
                j = next((j for j,h in enumerate(row[i]) if h in selectors[i]),None)
                if j is None:
                    break
                test.append((s,i,j))
            if len(test)!=len(v) or lookup(k,test) is None:
                valid = False
                break
            meta['best'] += 1
    assert tree==(dict(recipe=[[s,i,selectors[i]] for s,i,_ in v]) if valid else None)
    return meta,cursor


def check_arm(arm,log,dev,seed,j,tree,erased):
    sensitive,flip = dev
    order = [list(range(8)) for i in range(4)]
    if arm=='shuffle':
        rng = Random(1000000000+seed*1000+j)
        for v in order:
            rng.shuffle(v)
    for i,u,v in log['p']:
        assert v==1+int(arm!='erase' and order[i][u]==sensitive[i])
    offset = 0
    scan = False
    if arm=='blind':
        options = list(product(range(8),repeat=4))
        Random(2000000000+seed*1000+j).shuffle(options)
        term = [(1,i,0) for i in range(4)]
        assert not log['p']
        for k,v in enumerate(options[:640]):
            verdict = match(list(v),term,sensitive,flip)
            assert log['q'][k]==encode(term,v)+verdict
            if verdict!='?':
                break
        assert len(log['q'])==k+1
        assert log['guess']==(None if verdict=='?' else flip)
        return
    if arm=='deletion':
        assert log['q']==[encode([(1,i,0)],[u]*4)+'?' for i,u in product(range(4),range(8))]
        assert log['guess'] is None
        return
    if arm=='cold':
        tree = log['tree']
        s,offsets = verify_fit([log],tree,[dev])
        assert digest(pack(s))==log['trace'] and len(s['scores'])==log['programs']
        offset = offsets[0]
    elif arm=='training_cut':
        tree = erased
    if arm=='direct':
        term = [(1,i,[2]) for i in range(4)]
    else:
        term = forms(tree) if tree else []
    table = {(i,u):v for i,u,v in log['p']}
    views = [None]*4
    asked = []
    for sign,i,h in term:
        if views[i] is None:
            for u in range(8):
                asked.append([i,u,table[i,u]])
                if table[i,u] in h:
                    views[i] = u
                    break
            else:
                break
    else:
        scan = bool(term)
    if arm!='cold':
        assert log['p']==asked
    expected = match(views,term,sensitive,flip) if scan else '?'
    assert log['q'][offset:]==([encode(term,views)+expected] if scan else [])
    assert log['guess']==(None if expected=='?' else flip)


def verify():
    start = process_time()
    plan,rules,parent = read_plan()
    word = decode(parent)[0]
    train = load('induction_acquisition.json')
    assert train['live']==train['rename']
    t = [profile('training',rules['train_seed'],j,word) for j in range(8)]
    for name in ('live','erase'):
        d = train[name]
        checked,offsets = verify_fit(d['logs'],d['op'],t,name=='erase')
        assert checked==d['search'] and offsets==[len(v['q']) for v in d['logs']]
    tree = train['live']['op']
    packet = open_record((ROOT/'protocol_induction.holo').read_bytes(),train['pin'],
                         'compass.protocol-induction.v1')
    assert packet==dict(operation=tree,parent=rules['parent_sha256'])
    cap = load('induction_capability.result.json')
    costs = load('protocol_induction_pairs.json')
    data = list(map(json.loads,(ROOT/'protocol_induction_stream.jsonl').read_bytes().splitlines()))
    assert len(data)==288
    # A proper subset leaves at least one bit free, so every projected
    # assignment has the same multiplicity under both parity choices.
    for mask in range(15):
        assert Counter(i&mask for i in range(16) if i.bit_count()%2)==Counter(
            i&mask for i in range(16) if not i.bit_count()%2)
    ok = train['live']['search']['best']==8 and train['erase']['search']['best']==0
    ok &= bool(tree) and {i for s,i,h in forms(tree)}==set(range(4))
    assert plan['holdouts']==rules['holdouts']
    assert set(cap['strata'])==set(costs['rows'])
    assert {'joint_'+key for key in costs['rows']}==set(plan['holdouts'])
    assert load('protocol_induction_registered.json')==dict(
        costs,rows={'joint_'+key:v for key,v in costs['rows'].items()})
    for index,name in enumerate(plan['holdouts']):
        key = name.removeprefix('joint_')
        kind,seed = key.split('_')
        seed = int(seed)
        counts = Counter()
        bills = {}
        for j,(k,idx,items) in enumerate(data[96*index:96*(index+1)]):
            assert (k,idx)==(key,j) and items['live']==items['rename']
            assert items['live']['p']==items['deletion']['p']
            dev = profile(kind,seed,j,word)
            for a,log in items.items():
                check_arm(a,log,dev,seed,j,tree,train['erase']['op'])
                counts[a] += log['guess'] is not None
                bills.setdefault(a,[]).append(log)
        for a,logs in bills.items():
            orig = train['erase' if a=='training_cut' else 'live']
            if a not in ('direct','cold'):
                logs = logs+orig['logs']
            p = sum(len(e['p']) for e in logs)
            q = sum(len(e['q']) for e in logs)
            z = cap['strata'][key]['bills'][a]
            assert p==z['pilots'] and q==z['joint'] and p+q==z['calls']
            assert z['members']==p*8+q*32
            assert z['raw_letters']==6*(p+sum(len(w)-1 for e in logs for w in e['q']))
            ok &= all(z[u]<=limit for u,limit in plan['caps'].items())
        assert counts==cap['strata'][key]['counts']
        ok &= counts['live']==96 and counts['deletion']==counts['training_cut']==0
        ok &= max(counts[a] for a in ('shuffle','blind','erase'))<=24
        row = costs['rows'][key]
        assert row['candidate']['value']==cap['strata'][key]['bills']['live']['calls']
        rivals = [cap['strata'][key]['bills'][a]['calls'] for a in ('direct','cold') if counts[a]==96]
        if rivals:
            assert row['baseline']['value']==min(rivals)
        print(key,counts)
    assert bool(ok)==cap['capability_pass']
    print('independent capability',ok,'seconds',process_time()-start)


if __name__=='__main__':
    assert __debug__
    verify()
