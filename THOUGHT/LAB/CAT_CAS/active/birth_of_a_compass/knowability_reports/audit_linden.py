"""Acquire counterfactual native updates, freeze all answers and audit the receiver.

FRAME: readout
OFF-FRAME: counterfactual prefix training snapshots on isolated Eigen Buddy V2 adapters
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_linden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a measuring program from partial predictions of actual weight changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: training telemetry in software, no deployed edits or language quality claim
"""
import base64
import json
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time,monotonic
import zlib
import numpy as np
from numpy.linalg import norm
import torch

from audit_fulcrum import (ROOT,LAB,adapter,base,multi,SOURCES,seal,pack,digest,
                           envelope,open_record,transition)
from EIGEN_HOLO.eigen_buddy.benchmarks.frontier_r1_r2_r5 import r6_block_tag_and_r3_rollout as roll
from EIGEN_HOLO.eigen_buddy.core import engine_v2,attention_v2,catalytic_core_v2,phase
from linden import fit,estimate,basis,add,predict,ARMS,TINY

PLAN = LAB/'_research/gates/compass-counterfactual/082.plan.json'
PIN = '417cdf808ac95515df3c78cffa01c5533fb1259f2c664d2b8fd920dd2400fdab'
KIND = 'compass.linden.v1'
PRIOR = '5c3139da0f094246e5ab7040ad2b8f866a089b29f1876aaa52fe07df19ecf6f7'
PINS = {**SOURCES,roll:'51845d1ebe120d9640fd7d39e91b979929917a8c2367f06069e1409127659bfe',
        engine_v2:'e01e2004271a5c2a08d02ae6d77ceb66197ad9bc5712d3faa6beeace240e068a',
        attention_v2:'a966ef53a4383fdc289e64a15f3ddcee17b404f63add54c163fe6345a3a3eb4e',
        catalytic_core_v2:'619fd9d595385ea13eaa0202912cb816759c31be1068ff37a1274db41fd578c3',
        phase:'50a92460f317a8c4b60e0ac69a8c7fffc18be3a5119af5fc14e39ea3e0e8947c'}


def code(x):
    return base64.b64encode(np.ascontiguousarray(x,dtype='<c16').tobytes()).decode('ascii')


def matrix(s,d):
    return np.frombuffer(base64.b64decode(s),dtype='<c16').reshape(d,-1).copy()


def snapshot(model):
    return base.sha256_tensors([*model.parameters(),*model.buffers(),
                                *[v for pair in model.fb_layers for v in pair]])


def station(seed,layer,d,seqs,length,clock):
    model = adapter.CatalyticForwardAdapterV2(d=d,seed=seed)
    params = list(model.parameters())+[model.w_out]
    orig = [p.clone() for p in params]
    stamp = snapshot(model)
    g = torch.Generator().manual_seed(100000+seed)
    tape = torch.randint(-2**30,2**30,(d*d,),dtype=torch.int32,generator=g)
    clean = base.sha256_tensors([tape])
    data = torch.tensor(seqs)
    attn = model.core.layers[layer]['attn']
    def matrices():
        return [torch.complex(a.weight.double(),b.weight.double()).numpy()
                for a,b in ((attn.vr,attn.vi),(attn.qr,attn.qi))]
    before = matrices()
    frames = []
    for t in range(1,length+1):
        clock()
        try:
            ret = model.catalytic_dfa_step(data[:,:t],data[:,1:t+1],.25,tape)
            assert ret['tape_restored'] and base.sha256_tensors([tape])==clean
            v,q = [z-w for z,w in zip(matrices(),before,strict=True)]
            assert norm(v)>0 and norm(q)>0
            frames.append(dict(t=t,v=code(v),q=code(q),step=ret))
        finally:
            for p,x in zip(params,orig,strict=True):
                p.copy_(x)
            assert snapshot(model)==stamp
    return dict(seed=seed,d=d,layer=layer,b=len(seqs),stamp=stamp,tape=clean,
                examples=digest(pack(seqs)),frames=frames)


def develop(clock):
    train = multi.build_multitoken_dataset(2026)[0]
    dev = [station(88100+i,i,8,[train[i]],5,clock) for i in range(2)]
    def arrays(r):
        return [[matrix(x[k],8) for x in r['frames']] for k in ('v','q')]
    prior = open_record((ROOT/'banyan.holo').read_bytes(),PRIOR,'compass.banyan.v1')
    rule = fit([arrays(r) for r in dev],prior['program'])
    return dict(plan=PIN,prior=PRIOR,history=dev,fit=rule)


class Meter:
    def __init__(self,truth=None,history=None):
        self.truth = truth
        self.it = iter(history) if history is not None else None
        self.log = []
        self.cost = 0

    def __call__(self,tag,a,c):
        assert len(a)==len(c)==32
        assert norm(a.conj().T@a-np.eye(a.shape[1]))<1e-9
        assert norm(c.conj().T@c-np.eye(c.shape[1]))<1e-9
        signature = digest(pack([tag,code(a),code(c)]))
        if self.it is None:
            y = a.conj().T@self.truth@c
        else:
            r = next(self.it)
            assert r['key']==signature
            y = matrix(r['values'],a.shape[1])
        assert y.shape==(a.shape[1],c.shape[1])
        self.cost += y.size
        self.log.append(dict(key=signature,tag=tag,values=code(y)))
        return y.copy()


def receive(program,obs,mode,cold=False):
    V,Q = [],[]
    for frame in obs['frames']:
        V.append(matrix(frame['v'],32))
        if cold:
            known = frame['arms'][mode]
            meter = Meter(history=known['log'])
        else:
            meter = Meter(truth=matrix(frame['q'],32))
        answer,info = estimate(mode,program,V,Q,obs['b'],obs['seed'],meter)
        result = dict(cost=meter.cost,log=meter.log,estimate=code(answer),info=info)
        if cold:
            assert next(meter.it,None) is None and result==known
        else:
            frame.setdefault('arms',{})[mode] = result
        Q.append(matrix(result['estimate'],32))


def capture(label,i,p,clock):
    generator = roll.build_deterministic_rollout_dataset if 'rollout' in label else multi.build_multitoken_dataset
    test = generator(2026)[1]
    b = 2+i//2
    first = int(label.split('-')[-1])
    obs = station(first+i,i%2,32,test[4*i:4*i+b],7,clock)
    assert obs['b']==b
    for mode in ARMS:
        receive(p,obs,mode)
    return obs


def intervention(p,V,Q,b,x,truth,live):
    # Keep the entire earlier transcript. Only the current subspace changes.
    pred = predict(p,V,Q)
    l,r = basis(p,V,Q)
    L,R = l[:,:b],r[:,:b]
    y = L.conj().T@truth@R
    assert live['log'][0]['tag']=='block' and live['log'][0]['values']==code(y)
    deleted = x-add(pred,L,R,y)+pred
    a,c = basis(p,V[:-1][::-1]+[V[-1]],Q[::-1])
    a,c = a[:,:b],c[:,:b]
    wrong = add(pred,a,c,a.conj().T@truth@c)
    sham = add(deleted,L,R,np.roll(y,1))
    def err(z):
        return float(norm(z-truth)/max(norm(truth),TINY))
    link = bool(not live['info']['extended'] and err(x)<=.005 and
                err(deleted)>.005 and err(wrong)>.005)
    return dict(deleted=err(deleted),wrong=err(wrong),sham=err(sham),link=link,
                first=err(add(pred,L,R,y)),extra=b*b)


def grade(p,obs):
    for m in ARMS:
        receive(p,obs,m,True)
    frames = []
    V,Q = [],[]
    for f in obs['frames']:
        V.append(matrix(f['v'],32))
        truth = matrix(f['q'],32)
        row = {}
        for m,item in f['arms'].items():
            z = matrix(item['estimate'],32)
            err = float(norm(z-truth)/max(norm(truth),TINY))
            cost = item['cost']
            row[m] = dict(cost=cost,error=err,score=max(0,1024-cost) if err<=.005 else 0)
        live = f['arms']['live']
        x = matrix(live['estimate'],32)
        detail = intervention(p,V,Q,obs['b'],x,truth,live) if len(V)>=3 else None
        frames.append(dict(t=f['t'],arms=row,info=live['info'],cut=detail))
        Q.append(x)
    return dict(seed=obs['seed'],layer=obs['layer'],b=obs['b'],frames=frames)


def summarize(bank):
    items = [x for obs in bank for x in obs['frames']]
    assert len(items)==42
    def totals(m):
        rows = [x['arms'][m] for x in items]
        charge = 1280 if m=='live' else 0
        cost = sum(r['cost'] for r in rows)
        return dict(value=sum(r['score'] for r in rows)-charge,paid=cost,
                    hits=sum(r['error']<=.005 for r in rows),
                    costs={'prefixes':42,'complex readings':charge+43008+cost})
    results = {m:totals(m) for m in ARMS}
    assert max(x['costs']['complex readings'] for x in results.values())<=100000
    rival = max(ARMS[1:],key=lambda m:results[m]['value'])
    links = [r['cut'] for r in items if r['cut'] and r['cut']['link']]
    def report(m):
        return {k:results[m][k] for k in ('value','costs')}
    row = dict(candidate=report('live'),baseline=report(rival),uncertainty=0,valid=True,
               signal=len(links),noise=sum(q['sham']<=.005 for q in links))
    print('rival',rival,'link noise',len(links),row['noise'],
          {k:[a['hits'],a['paid'],a['value']] for k,a in results.items()},flush=True)
    return dict(results=results,rival=rival,bank=bank),row


def line(obs):
    blob = pack(obs)
    return pack(dict(seed=obs['seed'],sha=digest(blob),
                     data=base64.b64encode(zlib.compress(blob)).decode('ascii')))+b'\n'


def unpack(fp):
    row = json.loads(fp.readline())
    blob = zlib.decompress(base64.b64decode(row['data']))
    assert digest(blob)==row['sha']
    obs = json.loads(blob)
    assert obs['seed']==row['seed']
    return obs


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('learn','run','check')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start,wall = process_time(),monotonic()
    def clock():
        assert process_time()-start<1800
    assert digest(PLAN.read_bytes())==PIN
    for module,h in PINS.items():
        assert digest(Path(module.__file__).read_bytes())==h
    assert digest((ROOT/'linden.py').read_bytes())=='08f4ac89607ec97244ce7ad83b6d5278dd8a3cce18464f19a31d96ead788a789'
    if mode!='run':
        payload = develop(clock)
        raw = envelope(KIND,payload,[transition({},payload,'synthesize',0)],'before transfer')
        seal('linden.holo',raw,mode=='learn')
        print(payload['fit']['program'],'cpu',process_time()-start,flush=True)
        if mode=='learn':
            return
    else:
        raw = (ROOT/'linden.holo').read_bytes()
    p = open_record(raw,digest(raw),KIND)['fit']['program']
    labels = json.loads(PLAN.read_bytes())['holdouts']
    record = mode=='run'
    path = ROOT/'linden_calls.jsonl'
    with path.open('xb' if record else 'rb',buffering=0 if record else -1) as fp:
        for label in labels:
            for i in range(6):
                clock()
                obs = capture(label,i,p,clock)
                if record:
                    buf = line(obs)
                    assert fp.write(buf)==len(buf)
                else:
                    assert pack(obs)==pack(unpack(fp))
                print(obs['seed'],'sealed',process_time()-start,flush=True)
        if not record:
            assert fp.read()==b''
    totals,rows = {},{}
    with path.open('rb') as fp:
        for label in labels:
            tests = []
            for i in range(6):
                clock()
                obs = unpack(fp)
                assert obs['seed']==int(label.split('-')[-1])+i
                tests.append(grade(p,obs))
            totals[label],rows[label] = summarize(tests)
        assert fp.read()==b''
    seal('linden_test.json',pack(dict(holo=digest(raw),journal=digest(path.read_bytes()),
                                      families=totals))+b'\n',record)
    seal('linden_pairs.json',pack(dict(plan_sha256=PIN,rows=rows,trials=['linden']))+b'\n',record)
    clock()
    print('cpu',process_time()-start,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
