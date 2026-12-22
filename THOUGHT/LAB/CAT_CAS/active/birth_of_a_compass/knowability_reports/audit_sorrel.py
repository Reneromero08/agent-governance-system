"""Seal development and all per-case decisions before external evaluation.

FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_sorrel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn which failure to turn into a new controllable direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic key edits at existing projections, no training or language performance claim
"""
import base64
import json
from resource import getrusage, RUSAGE_SELF
import sys
from time import process_time, monotonic
import zlib

import numpy as np
from numpy.linalg import norm
import torch

from audit_graft import ROOT, digest, pack, seal, envelope, transition, open_record
from audit_fulcrum import LAB
from sorrel import CONTROLS, BATCH, best, run, batch, train
from sorrel_port import Port, verify

PLAN = LAB/'_research/gates/compass-counterfactual/081.plan.json'
PIN = '3cb0fe2f4a63f99ea02d559a5c4d0c30f67033ca7538f432ed28af86265b81f6'
KIND = 'compass.sorrel.v1'
PINS = {'sorrel.py':'e17f6c38187016f789457539481d4fd2f4a6cf9fe90bf912ef5962fe49172a3a',
        'sorrel_port.py':'67ae7682715d75574cc6e85e538350074a75d79119d30e6bbbd499c2c7faa7f6'}
D = 32
N = 32


def development(clock):
    maps = []
    for j in range(2):
        st = Port(16,86100+j,j==1)
        maps.append(np.stack([st.pull(v) for v in np.eye(16)]))
        assert st.calls==[0,16] and st.hash==st.stamp()
    # The maps are fully acquired before induction. Retain them for a cold rebuild.
    model = train(maps,clock)
    return dict(plan=PIN,model=model,maps=[a.tolist() for a in maps])


def case(seed,new,code):
    st = Port(D,seed,new)
    arms = {'live':run(D,'live',code,st.pull,st.push,6)}
    assert st.calls==[6,6]
    for m in CONTROLS:
        arms[m] = run(D,m,[],st.pull,st.push,7)
    fixed = {m:batch(D,m,st.pull) for m in BATCH}
    k = 6+7*len(CONTROLS)
    assert st.calls==[k,k+14*len(BATCH)] and st.stamp()==st.hash
    return dict(seed=seed,new=new,stamp=st.hash,arms=arms,fixed=fixed)


def cold(rows,mode,code,change=None):
    # Only use responses. No A, metadata or seed. Optionally replace one push.
    it = iter(rows)
    jt = iter(rows)
    def pull(v):
        r = next(it)
        if change is None:
            assert np.array_equal(v,r['v'])
        return np.array(r['w'])
    def push(x):
        r = next(jt)
        assert np.array_equal(x,r['x'])
        return change if change is not None and r is rows[-1] else np.array(r['y'])
    if change is None:
        assert pack(run(D,mode,code,pull,push,len(rows)))==pack(rows)
        return
    class Next(Exception):
        pass
    def stop(v):
        try:
            return pull(v)
        except StopIteration:
            raise Next(v)
    try:
        run(D,mode,code,stop,push,len(rows)+1)
    except Next as e:
        return e.args[0]
    raise AssertionError('missing request')


def columns(rows,k):
    return np.array([r[k] for r in rows]).T


def mirror(u):
    q,s,_ = np.linalg.svd(u,full_matrices=False)
    q = q[:,s>1e-12]
    return 2*q@q.T-np.eye(len(u))


def link(st,a,top,rows,i,mode,code):
    # i is the zero-based index of a new pull. Earlier answers stay fixed.
    prev = rows[:i]
    v,w,x,y = [columns(prev,k) for k in ('v','w','x','y')]
    ask = np.array(rows[i]['v'])
    old = prev[-1]
    gap = (rows[i]['low']-old['high'])/top
    cut = old['high']/top
    info = dict(index=i+1,cut=cut,gain=gap,certified=False)
    if cut>=.8 or gap<=.001:
        return info
    # A and B agree on all old reads. Any common gain is bounded by the
    # old projected dual because (A+B)/2 annihilates the complement.
    b = a@mirror(x)
    with st.changed(b):
        matrix = st.full()
        err1 = norm(matrix-b)/norm(a)
        old1 = max(norm(matrix@x-y),norm(matrix.T@v-w))/norm(a)
        delta1 = norm(st.pull(ask)-rows[i]['w'])/norm(a)
    # Now preserve the last pull but change its measured consequence.
    c = mirror(np.column_stack((v,y[:,:-1])))@a
    with st.changed(c):
        matrix = st.full()
        err2 = norm(matrix-c)/norm(a)
        old2 = max(norm(matrix@x[:,:-1]-y[:,:-1]),norm(matrix.T@v-w))/norm(a)
        altered = st.push(x[:,-1])
        delta2 = norm(altered-y[:,-1])/norm(a)
    other = cold(prev,mode,code,altered)
    sine = norm(other-(ask@other)*ask)
    err = max(err1,err2,old1,old2)
    return dict(info,error=float(err),pull_change=float(delta1),push_change=float(delta2),
                sine=float(sine),other=other.tolist(),reply=altered.tolist(),
                certified=bool(err<1e-8 and min(delta1,delta2)>1e-7 and sine>.05))


def chain(st,a,top,rows,mode,code):
    steps = [link(st,a,top,rows,i,mode,code) for i in range(1,len(rows))]
    depth = count = 0
    for x in steps:
        count = count+1 if x['certified'] else 0
        depth = max(depth,count)
    return dict(depth=depth,links=steps)


def grade(record,sham,code):
    st = Port(D,record['seed'],record['new'])
    assert st.hash==record['stamp']
    a = st.full()
    x,p,upper = best(a)
    top = float((a@x).min())
    assert top>0 and 0<=upper-top+1e-14<5e-6*top, (top,upper)
    def value(edit):
        u = np.array(edit)
        assert norm(u)<=1+1e-10
        z = st.push(u)
        assert norm(z-a@u)<1e-10
        return float(z.min()/upper)
    scores = dict(sham=value(sham))
    flags = {}
    for mode,rows in record['arms'].items():
        cold(rows,mode,code)
        flags[mode] = sum(r['degenerate'] for r in rows)
        v,w,u,y = [columns(rows,k) for k in ('v','w','x','y')]
        assert norm(w-a.T@v)<1e-10 and norm(y-a@u)<1e-10
        assert norm(u.T@u-np.eye(len(rows)))<1e-9
        assert norm(w-u@(u.T@w))<1e-10
        for j in range(6,len(rows)+1):
            r = rows[j-1]
            key = 'live' if mode=='live' else mode+str(j)
            scores[key] = value(r['edit'])
            assert abs(scores[key]*upper-r['low'])<1e-10
    for m,item in record['fixed'].items():
        assert norm(np.array(item['w'])-np.array(item['v'])@a)<1e-10
        scores[m] = value(item['edit'])
    chains = {}
    for mode,rs in record['arms'].items():
        if mode in ('least','gaussian'):
            continue
        chains[mode] = chain(st,a,top,rs,mode,code)
    assert st.hash==st.stamp()
    return dict(seed=record['seed'],scores=scores,upper=upper,lower=top,
                chains=chains,breakdowns=flags,audit=st.calls)


def summarize(tests):
    means = {k:sum(t['scores'][k] for t in tests)/N for k in tests[0]['scores']}
    rival = max((m for m in means if m not in ('live','sham')),key=means.get)
    hits = sum(t['scores']['live']>=.8 for t in tests)
    signal = sum(t['chains']['live']['depth']>=3 and t['scores']['live']>=.8 for t in tests)
    noise = sum(t['scores']['sham']>=.8 for t in tests)
    def arm(m,calls):
        return dict(value=means[m],costs={'native calls':calls,'installations':N})
    paid = 14 if rival in BATCH or rival.endswith('7') else 12
    row = dict(candidate=arm('live',12*N+32),baseline=arm(rival,paid*N),
               signal=signal,noise=noise,uncertainty=.00001,valid=True)
    print('best',rival,'means',means,'hits',hits,'chains',signal,'sham',noise,flush=True)
    return dict(means=means,rival=rival,hits=hits,tests=tests),row


def journal(item,fp,record):
    # Each line independently decodes to all observations and selected inputs.
    data = pack(item)
    line = pack(dict(seed=item['seed'],sha=digest(data),
                     zlib64=base64.b64encode(zlib.compress(data)).decode('ascii')))+b'\n'
    if record:
        assert fp.write(line)==len(line)
    else:
        assert json.loads(fp.readline())['sha']==digest(data)


def decode(fp):
    line = json.loads(fp.readline())
    blob = zlib.decompress(base64.b64decode(line['zlib64']))
    assert digest(blob)==line['sha']
    item = json.loads(blob)
    assert item['seed']==line['seed']
    return item


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('learn','transfer','check')
    start,wall = process_time(),monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    verify()
    assert digest(PLAN.read_bytes())==PIN
    for name,h in PINS.items():
        assert digest((ROOT/name).read_bytes())==h
    def clock():
        assert process_time()-start<1800
    if mode!='transfer':
        payload = development(clock)
        raw = envelope(KIND,payload,[transition({},payload,'induce',0)],'before transfer')
        seal('sorrel.holo',raw,mode=='learn')
        print('induction cpu',process_time()-start,'code',payload['model']['code'],flush=True)
        clock()
        if mode=='learn':
            return
    else:
        raw = (ROOT/'sorrel.holo').read_bytes()
    model = open_record(raw,digest(raw),KIND)
    assert model['plan']==PIN
    code = model['model']['code']
    labels = json.loads(PLAN.read_bytes())['holdouts']
    path = ROOT/'sorrel_calls.jsonl'
    record = mode=='transfer'
    with path.open('xb' if record else 'rb',buffering=0 if record else -1) as fp:
        for label in labels:
            first = int(label.split('-')[-1])
            for i in range(N):
                clock()
                journal(case(first+i,'-v2-' in label,code),fp,record)
            print('sealed',label,process_time()-start,flush=True)
        if not record:
            assert fp.read()==b''
    totals,rows = {},{}
    with path.open('rb') as fp:
        for label in labels:
            bank = [decode(fp) for _ in range(N)]
            tests = []
            for i,r in enumerate(bank):
                clock()
                assert r['seed']==int(label.split('-')[-1])+i
                tests.append(grade(r,bank[i-1]['arms']['live'][-1]['edit'],code))
            totals[label],rows[label] = summarize(tests)
        assert fp.read()==b''
    seal('sorrel_test.json',pack(dict(holo=digest(raw),journal=digest(path.read_bytes()),
                                      families=totals))+b'\n',record)
    seal('sorrel_pairs.json',pack(dict(plan_sha256=PIN,rows=rows,trials=['sorrel']))+b'\n',record)
    clock()
    print('cpu',process_time()-start,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
