"""Maple experimental harness, challengers and offline replay.

FRAME: readout
OFF-FRAME: balanced software word verification with common reference ordering
CARRIER: catalytic_tape
REPRO: bash maple.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 joint acquisition across unseen encoders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: known interventions, finite fresh word bundles
"""
from time import monotonic, process_time
START = (process_time(),monotonic())
import itertools
import json
from pathlib import Path
import re
import resource
import sys
import numpy as np
import maple as M
from audit_kauri import (ROOT,LAB,digest,pack,envelope,open_record,transition,
                         vocabulary,embeddings,retain)

PLAN = LAB/'_research/gates/compass-counterfactual/084.plan.json'
PIN = digest(PLAN.read_bytes())
assert PIN == '4544a0fa44fd66ecab383f599daa134a1fae5ecf0ffd4341e094442fcb74282b'
assert digest((ROOT/'MAPLE_TEST.md').read_bytes()) == 'af2d483643011e69dee8fa71164e292046ed4d69c42712189017ffb51fe6ff96'
NAMES = json.loads(PLAN.read_bytes())['holdouts']
KIND = 'compass.maple.v1'
BITS = np.array(list(itertools.product(range(2),repeat=8)))
ORDER = np.random.default_rng(94081).permutation(8)
KEYS = ['s'+str(i) for i in range(8)]
SOURCE = [KEYS[i] for i in np.argsort(ORDER)]
METHODS = ['cosine','center','corrected','euclidean','absolute','ridge']


def meter():
    return dict(cpu=process_time()-START[0], wall=monotonic()-START[1],
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def read(name):
    return json.loads((ROOT/name).read_bytes())


def words(write):
    if write:
        path = Path('/usr/share/dict/american-english')
        assert digest(path.read_bytes())=='9e66281f7e51445eab6857488ff6e3d768afffadb7fb1adbef5e4617bee4a53b'
        excluded = {s.casefold() for s in vocabulary()}
        pool = sorted({s for s in path.read_text().splitlines()
                       if re.fullmatch('[a-z]{4,9}',s)}-excluded)
        ids = np.random.default_rng(94080).permutation(len(pool))
        retain('maple_words.json',[pool[j] for j in ids[:2368]],True)
    w = read('maple_words.json')
    assert len(w)==len(set(w))==2368
    return w


def prepare(pair,w,start,count,write):
    samples = w[:128]+w[128+14*start:128+14*(start+count)]
    bank = embeddings('maple_'+pair+'.json',pair,samples,write)
    # Each source has exactly two settings per bundle. Both frames see the same
    # reference identities. Non-target channels have disjoint repertoires.
    raw = [a[128:].reshape(count,7,2,128) for a in bank]
    profiles = [raw[i%2][:,max(0,i-1)] for i in range(8)]
    assert all((v[:,0]!=v[:,1]).any(axis=1).all() for v in profiles)
    return profiles


def rows(profiles,choices,order,want):
    cols = {}
    for i,k in enumerate(SOURCE):
        if k in want:
            cols[k] = profiles[i][:,choices[:,i]].reshape(-1,128)[order]
    return cols


def labels(n,order):
    return np.tile(BITS[:,0]==BITS[:,1],n)[order]


def neutral(x,y):
    t = M.Table(x)
    for ix in t.ids.values():
        assert np.array_equal(np.bincount(ix[y]),np.bincount(ix[~y]))


def controls(x,y,bit):
    out = {}
    for name,inds in [('unary',[4]),('ternary',[2,5,7]),('main',[0,1])]:
        target = y if name=='main' else bit[:,inds].sum(1)%2
        perm = np.random.default_rng(94085).permutation(KEYS).tolist()
        table = M.Table({k:x[p] for k,p in zip(KEYS,perm)})
        ids,_ = M.support(table,target)
        assert sorted(perm[KEYS.index(k)] for k in ids)==sorted(SOURCE[i] for i in inds)
        out[name] = ids
    return out


def measurements(table, pair, method, means, y=None, param=None):
    data, back = table.view(pair)
    a,b = [data[k] for k in pair]
    if method in ('ridge','corrected'):
        a,b = [data[k]-means[k] for k in pair]
    if method == 'ridge':
        features = np.column_stack((a*b,abs(a-b)))
        if param is None:
            counts = np.bincount(back)
            gram = features.T@(features*counts[:,None])
            rhs = features.T@np.bincount(back,weights=y.astype(float)-.5)
            # Center the features to leave the intercept unpenalized.
            mean = counts@features/len(back)
            assert y.mean()==.5
            beta = np.linalg.solve(gram-len(back)*np.outer(mean,mean)+np.eye(len(mean)),rhs)
            param = [beta.tolist(),float(.5-mean@beta)]
        values = features@np.array(param[0])+param[1]
    elif method=='absolute':
        values = abs(a-b).sum(1)
    elif method=='euclidean':
        values = np.linalg.norm(a-b,axis=1)
    else:
        if method=='center':
            a,b = [v-v.mean(1,keepdims=True) for v in (a,b)]
        values = (M.K.norm(a)*M.K.norm(b)).sum(1)
    return values[back],param


def rivals(train,valid,y,v):
    fit,val = M.Table(train),M.Table(valid)
    means = {k:x.mean(axis=0) for k,x in train.items()}
    flat,ledger = M.search(fit,val,y,v,means,fit.keys)
    flat['means'] = {k:means[k].tolist() for k in flat['reads']}
    bank = {'flat':flat}
    for method in METHODS:
        trials = []
        for pair in itertools.combinations(fit.keys,2):
            a,param = measurements(fit,pair,method,means,y)
            b,_ = measurements(val,pair,method,means,param=param)
            rank,cut = M.grade(a,b,y,v)
            trials.append(dict(rank=rank,cut=cut,reads=list(pair),params=param,
                               means={k:means[k].tolist() for k in pair}))
        bank[method] = max(trials,key=lambda r:r['rank'])
    return bank,ledger


def develop(w,write):
    profiles = prepare('AB',w,0,32,write)
    rng = np.random.default_rng(94081)
    assert np.array_equal(ORDER,rng.permutation(8))
    order = np.r_[rng.permutation(6144),6144+rng.permutation(2048)]
    x,y = rows(profiles,BITS,order,KEYS),labels(32,order)
    train = {k:a[:6144] for k,a in x.items()}
    valid = {k:a[6144:] for k,a in x.items()}
    neutral(train,y[:6144])
    neutral(valid,y[6144:])
    policy,history = M.learn(train,valid,y[:6144],y[6144:])
    guard = controls(train,y[:6144],np.tile(BITS,(32,1))[order[:6144]])
    challengers,flat = rivals(train,valid,y[:6144],y[6144:])
    ledger = retain('maple_search.json',dict(live=history,flat=flat),write)
    bank = dict(live=policy,**challengers)
    obj = dict(plan=PIN,ledger=ledger,policy=bank,controls=guard,
               inputs={k:digest((ROOT/k).read_bytes()) for k in
                       ['maple_words.json','maple_AB.json','maple.py','kauri.py','audit_maple.py']})
    blob = envelope(KIND,obj,[transition({},obj,'fit',0)],'freeze column set and statistic')
    pin = retain('maple.holo',blob,write)
    return open_record(blob,pin,KIND)['policy'],pin


def evaluate(bank,profiles,order):
    predictions = {}
    for name,d in bank.items():
        x = rows(profiles,BITS,order,d['reads'])
        if name in ('live','flat'):
            pred = M.execute(d,x)
        else:
            z,_ = measurements(M.Table(x),d['reads'],name,d['means'],param=d['params'])
            pred = M.predict(z,d['cut'])
        predictions[name] = pred
    predictions['majority'] = np.zeros(len(order),dtype=bool)
    return predictions


def test(bank,w,n,write):
    pair = ('CB','DA')[n]
    profiles = prepare(pair,w,32+64*n,64,write)
    order = np.random.default_rng(94082+n).permutation(16384)
    predictions = evaluate(bank,profiles,order)
    # The evaluator alone sees this table. No re-fitting after deployment.
    label = labels(64,order)
    neutral(rows(profiles,BITS,order,KEYS),label)
    d = bank['live']
    pred = predictions['live']
    scores = {k:int((p==label).sum())/64 for k,p in predictions.items()}
    correct = {k:p==label for k,p in predictions.items()}
    changes = {k:[int((correct['live'] & ~m).sum())/64,
                  int((m & ~correct['live']).sum())/64] for k,m in correct.items()}
    best = max((k for k in scores if k!='live'),key=scores.get)
    active = set(d['reads'])==set(d['support'])==set(SOURCE[:2])
    invariant = bool((np.ptp(pred[np.argsort(order)].reshape(-1,64).astype(int),axis=1)==0).all())
    def altered(bits):
        changed = rows(profiles,bits,order,d['reads'])
        for j in range(8):
            assert np.array_equal(np.sort(bits[:,j]),np.sort(BITS[:,j]))
        return M.execute(d,changed)
    replacements = []
    for j in (0,1):
        flipped = BITS.copy()
        flipped[:,j] ^= 1
        cf = altered(flipped)
        # Fair redraw = equal mixture of keeping and flipping, fixed truth.
        replacements.append(float(((cf==label).sum()+(pred==label).sum())/128))
    rewired = BITS.copy()
    rewired[:,1] = BITS[:,2]
    sham = altered(rewired)
    sham_hits = float((sham==label).sum()/64)
    assert replacements==[128,128] and sham_hits==128
    return dict(scores=scores,delta=changes,independent=replacements,sham=sham_hits,
                active=active,invariant=invariant,best=best,
                archive=digest((ROOT/('maple_'+pair+'.json')).read_bytes()),
                packed={k:np.packbits(a).tobytes().hex() for k,a in
                        dict(predictions,truth=label,sham=sham).items()})


def main(mode):
    assert mode in ('learn','run','check') and __debug__
    w = words(mode=='learn')
    bank,pin = develop(w,mode=='learn')
    print('sealed',pin,bank['live']['support'],bank['live']['best'],flush=True)
    if mode=='learn':
        retain('maple_setup.json',meter(),True)
        return
    write = mode=='run'
    reports = {name:test(bank,w,i,write) for i,name in enumerate(NAMES)}
    retain('maple_results.json',dict(seal=pin,banks=reports),write)
    elapsed = meter()
    if write:
        retain('maple_cost.json',elapsed,True)
    cpu = sum(read(f)['cpu'] for f in ('maple_setup.json','maple_cost.json'))
    evidence = {}
    for name,r in reports.items():
        s = r['scores']
        def arm(k):
            costs = {'training rows':8192,'reads per decision':len(bank.get(k,{}).get('reads',[])),
                     'CPU seconds':cpu,'expression proposals':2048 if k in ('live','flat') else 0}
            return dict(value=s[k],costs=costs)
        evidence[name] = dict(candidate=arm('live'),baseline=arm(r['best']),
                              valid=r['active'] and r['invariant'] and s['live']>=192,
                              signal=max(0,s['live']-max(r['independent'])),noise=abs(r['sham']-128),
                              uncertainty=0)
        print(name,s,r['independent'],r['sham'],r['active'],r['invariant'])
    retain('maple_pairs.json',dict(plan_sha256=PIN,trials=['maple-94080'],rows=evidence),write)
    print(mode,elapsed,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
