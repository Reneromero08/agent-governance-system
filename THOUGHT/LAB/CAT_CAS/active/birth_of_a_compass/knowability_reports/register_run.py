"""Seal generated arithmetic programs before the seed and forecasts before native judgment.

FRAME: readout
OFF-FRAME: prediction on real archived precision interventions, no installed changes
CARRIER: software_orbit
REPRO: bash register.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a common representation from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed experimental software models and inputs
"""
import section_run as prior
from section_run import HOME, LAB, dump, put, history, read, sha, usage, matrix, encode
import itertools
import json
import secrets
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

TRIAL = 'register-104-once'
PLAN = LAB/'_research/gates/compass-counterfactual/104.plan.json'
SOURCES = ('register.sh','register_reader.py','register_run.py','REGISTER_TEST.md')
BINDINGS = ('register_ledger.json','register_programs.json','register_draw.json',
            'register_forecasts.json','register_cost.json')
BASE = ('old','private','modal','nearest','forest','dense','sparse','dense_shared',
        'sparse_shared','unshared','zero')
CONTROLS = ('private','delete','rotate')


def seal():
    old = prior.seals()
    assert old==read('section_ledger.json')['seal']
    paths = [PLAN]+[HOME/name for name in (*SOURCES,*prior.BINDINGS)]
    return {**old,**{str(f.relative_to(LAB)):sha(f.read_bytes()) for f in paths}}


def check_git(paths):
    for name in paths:
        assert (HOME/name).read_bytes()==subprocess.check_output(
            ['git','show','HEAD:./'+name],cwd=HOME),name


def reader(data):
    process = subprocess.run([sys.executable,'-I','-B',str(HOME/'register_reader.py')],
        input=dump(data),stdout=subprocess.PIPE,check=True,cwd='/usr',
        env={'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
             'PATH':'/usr/bin:/bin','LC_ALL':'C.UTF-8'})
    row = json.loads(process.stdout)
    assert row['denied']
    return row


def setup():
    cal = read('section_calibration.json')['cases']
    draw = read('section_draw.json')
    assert draw['calibration']==sha((HOME/'section_calibration.json').read_bytes())
    old = read('section_forecasts.json')
    assert draw['models']==old['models']==sha((HOME/'section_models.bin').read_bytes())
    entries = list(zip(prior.objects(),cal,old['cases'],strict=True))
    assert len(entries)==12
    for c,t,f in entries:
        assert c['seed']==t['seed']==f['seed']
    return entries


def challenge(c,t,f,rng):
    old = history(c)
    seen = set(old)|{int(a,16) for a in t['fresh']+f['actions']}
    assert len(seen)==len(old)+2048+512
    fair,_ = prior.draw(rng,c['k'],seen,256)
    splice,parents = prior.draw(rng,c['k'],seen,256,[v for v in old if not old[v]])
    return fair+splice,parents


def synthesize(batch):
    c,t,_ = batch
    packet,_ = prior.packet(c,t)
    result = reader(packet)
    assert result['negative']==0
    prior.guard()
    print('sealed sender',c['seed'],usage(),flush=True)
    return result


def forecast(batch,entry,old_model,rng):
    # Only the supervisor sees both systems.
    import section_reader as old
    c,t,f = batch
    actions,parents = challenge(c,t,f,rng)
    cols = t['outputs']
    fit = entry['fit']
    q = matrix([int(a,16) for a in actions],t['inputs'])
    order = np.random.default_rng(104).permutation(len(q))
    reply = reader(dict(q=encode(q[order]),fit=fit))
    preds = reply['forecasts']
    packet,_ = prior.packet(c,t)
    x = 2.*old.decode(packet['x'])-1.
    y = old.decode(packet['y']).astype(np.int64)
    for name,rule in old_model['rules'].items():
        preds[name] = old.pack(old.apply(rule,x,y,2.*q[order]-1.))
    preds['old'] = preds[old_model['elected']]
    preds['unshared'] = preds[old_model['simple']]
    preds['zero'] = [0]*len(order)
    assert set(preds)==set(BASE)|set(CONTROLS)|{'candidate','sham'}
    for name,values in preds.items():
        raw = np.asarray(values,dtype=np.int64)[np.argsort(order)]
        native = old.unpack(raw,len(cols))@(1<<np.asarray(cols))
        preds[name] = native.tolist()
    active = [[cols[j] for j in group] for group in fit['active']]
    return dict(seed=c['seed'],actions=actions,parents=parents,predictions=preds,
                active=active,recipe=fit['winner'],solo=fit['solo'])


def predict(replay):
    entries = setup()
    pins = seal()
    if not replay:
        check_git(['REGISTER_TEST.md'])
        assert not any((HOME/f).exists() for f in (*BINDINGS,'register_answers.json'))
    assert reader(dict(check=True))['ready']
    put('register_ledger.json',dict(trial=TRIAL,seal=pins),replay)
    with ThreadPoolExecutor(max_workers=4) as pool:
        fits = list(pool.map(synthesize,entries))
    bank = put('register_programs.json',fits,replay)
    seed = read('register_draw.json')['seed'] if replay else secrets.randbits(128)
    assert seed not in (read('section_draw.json')['seed'],read('section_ledger.json')['seed'])
    put('register_draw.json',dict(seed=seed,programs=bank),replay)
    rng = np.random.default_rng(seed)
    old = json.loads(zlib.decompress((HOME/'section_models.bin').read_bytes()))
    rows = [forecast(a,b,m['model'],rng) for a,b,m in zip(entries,fits,old,strict=True)]
    put('register_forecasts.json',dict(seed=seed,programs=bank,cases=rows),replay)
    assert seal()==pins
    prior.guard()
    if not replay:
        put('register_cost.json',usage(),False)
    print('all predictions sealed',usage(),flush=True)


def counts(c,f,labels,start):
    jobs = [j for j,_,_ in c['visible']['rows']]
    pairs = {tuple(sorted(p)) for g in f['active'] for p in itertools.combinations(g,2)}
    y = labels[start:start+256]
    def stats(pred):
        ps = list(zip(y,pred[start:start+256],strict=True))
        return dict(exact=sum(a==b for a,b in ps),wrong_bits=sum((a^b).bit_count() for a,b in ps),
                    broken_called_safe=sum(bool(a) and not b for a,b in ps),
                    safe_called_broken=sum(not a and bool(b) for a,b in ps),
                    exact_broken=sum(bool(a) and a==b for a,b in ps))
    results = {name:stats(v) for name,v in f['predictions'].items()}
    paired = {}
    for m in (*BASE,'delete','rotate','sham'):
        z = zip(y,f['predictions']['candidate'][start:start+256],
                f['predictions'][m][start:start+256],strict=True)
        both = sum(a==b==d for a,b,d in z)
        paired[m] = [results[k]['exact']-both for k in ('candidate',m)]
    return dict(seed=c['seed'],recipe=f['recipe'],sharing=int(bool(pairs)),
                pairs=len(pairs),true_pairs=sum(jobs[i]==jobs[j] for i,j in pairs),
                broken=sum(map(bool,y)),methods=results,paired=paired)


def sumrows(parts):
    out = {k:sum(a[k] for a in parts) for k in ('sharing','pairs','true_pairs','broken')}
    methods = {m:{k:sum(p['methods'][m][k] for p in parts) for k in fields}
               for m,fields in parts[0]['methods'].items()}
    exact = {m:v['exact'] for m,v in methods.items()}
    return dict(**out,methods=methods,exact=exact,best=max(BASE,key=exact.get),details=parts)


def judge(replay):
    check_git([*BINDINGS,*SOURCES])
    ledger = read('register_ledger.json')
    assert ledger['seal']==seal()
    initial = read('register_cost.json')
    prior.guard(initial['seconds'])
    entries = setup()
    draw = read('register_draw.json')
    fore = read('register_forecasts.json')
    fits = read('register_programs.json')
    assert draw['seed']==fore['seed']
    assert draw['programs']==fore['programs']==sha((HOME/'register_programs.json').read_bytes())
    assert len(fits)==12 and all(t['denied'] and t['negative']==0 for t in fits)
    rng = np.random.default_rng(draw['seed'])
    rows = list(zip(entries,fore['cases'],strict=True))
    for batch,f in rows:
        assert batch[0]['seed']==f['seed']
        assert challenge(*batch,rng)==(f['actions'],f['parents'])
    answers = []
    for (c,t,_),f in rows:
        native = prior.Native(c)
        assert native.run(0)==history(c)[0] and native.run((1<<c['k'])-1)==0
        answers.append(dict(seed=c['seed'],labels=[native.run(int(a,16)) for a in f['actions']]))
        prior.guard(initial['seconds'])
    put('register_answers.json',dict(cases=answers),replay)
    panels = {}
    for family in ('ordinary','analytic'):
        for name,start in [('new',0),('splice',256)]:
            parts = [counts(batch[0],f,a['labels'],start)
                     for (batch,f),a in zip(rows,answers,strict=True) if batch[0]['family']==family]
            assert len(parts)==6
            panels[family+'-'+name+'-104'] = sumrows(parts)
    put('register_summary.json',dict(panels=panels),replay)
    assert seal()==ledger['seal']
    if not replay:
        put('register_judge_cost.json',usage(),False)
    cost = read('register_judge_cost.json')
    evidence = {}
    for key,p in panels.items():
        hits = p['exact']
        hist = sum(len(history(c))+2048 for c,t,_ in entries if key.startswith(c['family']))
        bill = {'models':6,'training batches':hist,'challenge batches':3072,'control batches':12,
                'wall seconds':round(initial['seconds']+cost['seconds'],4),
                'peak MiB':max(initial['peak'],cost['peak'])}
        valid = p['sharing']>=3 and hits['candidate']>hits['sham']
        evidence[key] = dict(candidate=dict(value=hits['candidate'],costs=bill),
                         baseline=dict(value=hits[p['best']],costs=bill),valid=valid,
                         signal=max(0,hits['candidate']-max(hits[k] for k in CONTROLS)),
                         noise=0,uncertainty=0)
        print(key,hits,'active',p['sharing'],'correct pairs',p['true_pairs'],'/',p['pairs'])
    put('register_gate.json',dict(plan_sha256=sha(PLAN.read_bytes()),trials=[TRIAL],rows=evidence),replay)
    print('judgment verified',usage())


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and torch.get_num_threads()==1
    mode = sys.argv[1]
    assert mode in ('predict','judge','check','replay','preflight')
    with torch.no_grad():
        if mode=='preflight':
            assert reader(dict(check=True))['ready']
            print(len(seal()),len(setup()),'source pins and senders')
        if mode in ('predict','replay'):
            predict(mode=='replay')
        if mode in ('judge','check','replay'):
            judge(mode!='judge')
