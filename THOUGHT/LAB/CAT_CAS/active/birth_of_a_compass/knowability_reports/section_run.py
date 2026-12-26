"""Seal blinded learning before action generation and all forecasts before native evaluation.

FRAME: readout
OFF-FRAME: blind forecasts of measured CatOS V4 interventions on archived releases
CARRIER: software_orbit
REPRO: bash section.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared experimental coordinates from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software responses, supplied hypothesis classes, no installed changes
"""
import time
START = time.monotonic()
import base64
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import os
import resource
import secrets
import subprocess
import sys
import zlib

import numpy as np
import torch
from audit_recast import Verify,HOME,FILE

LAB = HOME.parents[3]
PLAN = LAB/'_research/gates/compass-counterfactual/103.plan.json'
TRIAL = 'section-103-once'
SIMPLE = ('modal','nearest','forest','dense','sparse','unshared','zero')
BINDINGS = ('section_ledger.json','section_calibration.json','section_models.bin',
            'section_draw.json','section_forecasts.json','section_cost.json')


def dump(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(raw):
    return sha256(raw).hexdigest()


def read(name):
    return json.loads((HOME/name).read_bytes())


def put(name,payload,replay):
    data = payload if isinstance(payload,bytes) else dump(payload)+b'\n'
    path = HOME/name
    if replay:
        assert path.read_bytes()==data,name
    else:
        with path.open('xb') as out:
            out.write(data)
    return sha(data)


def usage():
    r = [resource.getrusage(x) for x in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return dict(seconds=round(time.monotonic()-START,4),
                cpu=round(sum(p.ru_utime+p.ru_stime for p in r),4),
                peak=round(max(p.ru_maxrss for p in r)/1024,2))


def guard(extra=0):
    r = usage()
    assert extra+r['seconds']<=3600 and r['peak']<=6144,r


def seals():
    sources = [PLAN,FILE,LAB/'EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v4.py',
               LAB/'EIGEN_HOLO/eigen_buddy/core/nonabelian_v3.py',LAB/'EIGEN_HOLO/holo/container/holo_v5.py']
    sources += [HOME/k for k in ('section.sh','section_reader.py','section_run.py','SECTION_TEST.md',
                 'recast_records.json','audit_recast.py','audit_afterimage.py','kinetic_bank.py')]
    pins = {str(p.relative_to(LAB)):sha(p.read_bytes()) for p in sources}
    assert pins[str(FILE.relative_to(LAB))]=='f26525fe0ef442bb544b0bf4b2e00e934e851af7f92b1fffab18ff7adcdcb391'
    assert pins[str((HOME/'recast_records.json').relative_to(LAB))]=='2a19e754a6e421ceaf482ca1ab2edc2d96ade036000b6707591da828d84554ee'
    return pins


def objects():
    r = read('recast_records.json')
    cases = [c for p in r['panels'].values() for c in p['cases']]
    assert [c['seed'] for c in cases]==list(range(271102,283102,1000))
    assert sum(len(c['issued']['responses']) for c in cases)==11235
    return cases


class Native:
    def __init__(self,c):
        env = self.env = Verify(c)
        rows = c['visible']['rows']
        self.w = torch.tensor(env.w[[j for j,i,_ in rows]],dtype=torch.float64)/65536
        self.h = torch.stack([torch.from_numpy(a+(b-a)*(i/2**30))
                              for j,i,_ in rows for a,b in [env.h[j]]])
        originals = [{i:y for i,k,y in job['terminal'] if k==0} for job in c['visible']['jobs']]
        self.target = torch.tensor([originals[j][i] for j,i,_ in rows],dtype=torch.float64)/65536

    def run(self,x):
        m = self.env.patch(x)
        y = m.step_forward(self.w,self.h)
        assert torch.equal(m.step_inverse(y,self.h),self.w)
        return sum(1<<i for i in (y!=self.target).any(1).nonzero().flatten().tolist())


def draw(rng,k,seen,n,good=None):
    accepted,parents = [],[]
    for _ in range(100000):
        if good is not None:
            i,j = rng.choice(len(good),2,replace=False)
            a,b = good[i],good[j]
        v = int.from_bytes(rng.bytes((k+7)//8),'little')&((1<<k)-1)
        if good is not None:
            v = (a&v)|(b&~v)
        if v in seen:
            continue
        seen.add(v)
        accepted.append(hex(v))
        if good is not None:
            parents.append([hex(a),hex(b)])
        if len(accepted)==n:
            return accepted,parents
    raise RuntimeError('draw cap')


def history(c):
    return {int(k,16):v for k,v in c['issued']['responses'].items()}


def calibrate(c,rng):
    n,k = len(c['visible']['rows']),c['k']
    old = history(c)
    oracle = Native(c)
    assert oracle.run(0)==old[0] and oracle.run((1<<k)-1)==old[(1<<k)-1]==0
    seen = set(old)
    fresh,_ = draw(rng,k,seen,2048)
    measured = [oracle.run(int(v,16)) for v in fresh]
    return dict(seed=c['seed'],fresh=fresh,observed=measured,inputs=rng.permutation(k).tolist(),
                outputs=rng.permutation(n).tolist(),order=rng.permutation(len(seen)).tolist())


def matrix(items,cols):
    k = len(cols)
    data = b''.join(v.to_bytes((k+7)//8,'little') for v in items)
    return np.unpackbits(np.frombuffer(data,dtype='uint8').reshape(len(items),-1),
                         axis=1,bitorder='little')[:,cols]


def encode(bits):
    return [bits.dtype.str,list(bits.shape),base64.b64encode(zlib.compress(bits.tobytes(),1)).decode()]


def packet(c,training):
    old = history(c)
    order = training['order']
    x = matrix(list(old)+[int(v,16) for v in training['fresh']],training['inputs'])[order]
    y = matrix(list(old.values())+training['observed'],training['outputs'])[order]
    return dict(x=encode(x),y=encode(y)),np.flatnonzero(y.max(0)!=y.min(0)).tolist()


class Reader:
    def __init__(self):
        self.proc = subprocess.Popen([sys.executable,'-I','-B',str(HOME/'section_reader.py'),'serve'],
              stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd='/usr',env={
              'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
              'LC_ALL':'C.UTF-8','PATH':'/usr/bin:/bin'})
        assert self.request(dict(preflight=True))['checked']

    def request(self,payload):
        self.proc.stdin.write(b'!'+dump(payload)+b'\n')
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline()
        assert reply,'isolated reader closed'
        result = json.loads(reply)
        assert result['denied']
        return result

    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait()==0


def challenge(c,t,rng):
    old = history(c)
    seen = set(old)|{int(v,16) for v in t['fresh']}
    good = [v for v in old if old[v]==0]
    fair,_ = draw(rng,c['k'],seen,256)
    mixed,parents = draw(rng,c['k'],seen,256,good)
    return fair+mixed,parents


def forecast(reader,c,t,trained,rng):
    actions,parents = challenge(c,t,rng)
    payload,variable = packet(c,t)
    model = trained['model']
    q = matrix([int(v,16) for v in actions],t['inputs'])
    # Strip challenge class and scramble the order without using any response.
    perm = np.random.default_rng(103).permutation(len(q))
    reply = reader.request(dict(**payload,model=model,test=encode(q[perm])))
    preds = {}
    for method,values in reply['forecasts'].items():
        raw = np.asarray(values,dtype=np.int64)[np.argsort(perm)]
        native = ((raw[:,None]>>np.arange(len(t['outputs'])))&1)@(1<<np.asarray(t['outputs']))
        preds[method] = native.tolist()
    use = model['elected']
    groups = [[t['outputs'][i] for i,sign in z['group']] for z in model['rules'][use].get('cuts',[])]
    return dict(seed=c['seed'],actions=actions,parents=parents,predictions=preds,elected=use,
                simple=model['simple'],groups=groups,variable=[t['outputs'][j] for j in variable],
                warnings=reply['warnings'])

def predict(replay):
    cases = objects()
    pin = seals()
    if not replay:
        assert not any((HOME/f).exists() for f in (*BINDINGS,'section_answers.json','section_gate.json'))
    reader = Reader()
    try:
        seed = read('section_ledger.json')['seed'] if replay else secrets.randbits(128)
        put('section_ledger.json',dict(trial=TRIAL,seed=seed,seal=pin),replay)
        rng = np.random.default_rng(seed)
        training = []
        for c in cases:
            training.append(calibrate(c,rng))
            print('calibrated',c['seed'],usage(),flush=True)
            guard()
        inputs = put('section_calibration.json',dict(seed=seed,cases=training),replay)
        fits = []
        for c,t in zip(cases,training,strict=True):
            payload,_ = packet(c,t)
            result = reader.request(payload)
            assert result['negative']==0
            fits.append(result)
            print('sealed fit',c['seed'],result['model']['elected'],result['warnings'],usage(),flush=True)
            guard()
        seal = put('section_models.bin',zlib.compress(dump(fits),6),replay)
        # No test mask, even unlabeled, enters any fitting or election.
        test_seed = read('section_draw.json')['seed'] if replay else secrets.randbits(128)
        assert test_seed!=seed
        put('section_draw.json',dict(seed=test_seed,models=seal,calibration=inputs),replay)
        rng = np.random.default_rng(test_seed)
        forecasts = [forecast(reader,c,t,m,rng) for c,t,m in zip(cases,training,fits,strict=True)]
        put('section_forecasts.json',dict(seed=test_seed,cases=forecasts,models=seal),replay)
    finally:
        reader.close()
    assert seals()==pin
    guard()
    if not replay:
        put('section_cost.json',usage(),False)
    print('forecasts frozen',usage(),flush=True)


def grade(c,fc,truth,offset):
    jobs = [t[0] for t in c['visible']['rows']]
    pairs = [(i,j) for g in fc['groups'] for i,j in combinations(g,2)]
    possible = sum(jobs[i]==jobs[j] for i,j in combinations(fc['variable'],2))
    y = truth[offset:offset+256]
    counts = {}
    for m,forecasted in fc['predictions'].items():
        fs = forecasted[offset:offset+256]
        assert len(fs)==len(y)==256
        ps = list(zip(y,fs,strict=True))
        counts[m] = dict(exact=sum(a==b for a,b in ps),any_correct=sum(bool(a)==bool(b) for a,b in ps),
                    found=sum((a&b).bit_count() for a,b in ps),false_alarms=sum((b&~a).bit_count() for a,b in ps),
                    exact_broken=sum(a==b and bool(a) for a,b in ps),
                    broken_called_safe=sum(bool(a) and not b for a,b in ps))
    return dict(seed=c['seed'],elected=fc['elected'],pairs=len(pairs),true_pairs=sum(jobs[i]==jobs[j] for i,j in pairs),
                possible_pairs=possible,sharing=int(bool(pairs)),actual_failed=sum(a.bit_count() for a in y),
                broken=sum(map(bool,y)),row_total=256*len(jobs),methods=counts)


def summarize(parts):
    out = {k:sum(p[k] for p in parts) for k in
           ('pairs','true_pairs','possible_pairs','sharing','actual_failed','broken','row_total')}
    methods = {m:sum((Counter(p['methods'][m]) for p in parts),Counter()) for m in parts[0]['methods']}
    exact = {m:z['exact'] for m,z in methods.items()}
    best = max(SIMPLE,key=exact.get)
    return dict(**out,exact=exact,best=best,details=parts,methods=methods)


def check_git():
    for f in (*BINDINGS,'section_run.py','section_reader.py','SECTION_TEST.md','section.sh'):
        result = subprocess.check_output(['git','show','HEAD:./'+f],cwd=HOME)
        assert result==(HOME/f).read_bytes(),f


def judge(replay):
    check_git()
    ledger = read('section_ledger.json')
    assert ledger['seal']==seals()
    initial = read('section_cost.json')
    guard(initial['seconds'])
    fore = read('section_forecasts.json')
    draw = read('section_draw.json')
    assert fore['seed']==draw['seed'] and draw['calibration']==sha((HOME/'section_calibration.json').read_bytes())
    raw = (HOME/'section_models.bin').read_bytes()
    assert fore['models']==draw['models']==sha(raw)
    models = json.loads(zlib.decompress(raw))
    assert len(models)==12 and all(m['negative']==0 and m['denied'] for m in models)
    cases = objects()
    calibration = read('section_calibration.json')
    rng = np.random.default_rng(draw['seed'])
    for c,t,f in zip(cases,calibration['cases'],fore['cases'],strict=True):
        assert c['seed']==t['seed']==f['seed']
        assert challenge(c,t,rng)==(f['actions'],f['parents'])
    labels = []
    for c,f in zip(cases,fore['cases'],strict=True):
        oracle = Native(c)
        labels.append(dict(seed=c['seed'],labels=[oracle.run(int(x,16)) for x in f['actions']]))
        guard(initial['seconds'])
    put('section_answers.json',dict(cases=labels),replay)
    stats = {}
    for family in ('ordinary','analytic'):
        for label,start in [('new',0),('splice',256)]:
            k = family+'-'+label+'-103'
            stats[k] = summarize([grade(c,f,t['labels'],start) for c,f,t in
                          zip(cases,fore['cases'],labels,strict=True) if c['family']==family])
    put('section_summary.json',dict(panels=stats),replay)
    assert seals()==ledger['seal']
    if not replay:
        put('section_judge_cost.json',usage(),False)
    cost = read('section_judge_cost.json')
    rows = {}
    for key,p in stats.items():
        exact = p['exact']
        history_n = sum(len(history(c)) for c in cases if key.startswith(c['family']))
        bill = {'models':6,'historical batches':history_n,'calibration batches':12288,'challenge batches':3072,
                'control batches':12,'wall seconds':round(initial['seconds']+cost['seconds'],4),
                'peak MiB':max(initial['peak'],cost['peak'])}
        candidate = exact['candidate']
        valid = p['sharing']>=3 and p['true_pairs']*4>=p['pairs']*3 and candidate>exact['sham']
        rows[key] = dict(candidate=dict(value=candidate,costs=bill),baseline=dict(value=exact[p['best']],costs=bill),
                       valid=valid,signal=max(0,candidate-max(exact['rotate'],exact['unshared'])),noise=0,uncertainty=0)
        print(key,exact,'groups',[p[x] for x in ('sharing','pairs','true_pairs','possible_pairs')])
    put('section_gate.json',dict(plan_sha256=sha(PLAN.read_bytes()),trials=[TRIAL],rows=rows),replay)
    print('verified',usage())


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and torch.get_num_threads()==1
    mode = sys.argv[1]
    assert mode in ('predict','judge','replay','check')
    with torch.no_grad():
        if mode in ('predict','replay'):
            predict(mode=='replay')
        if mode in ('judge','replay','check'):
            judge(mode!='judge')
