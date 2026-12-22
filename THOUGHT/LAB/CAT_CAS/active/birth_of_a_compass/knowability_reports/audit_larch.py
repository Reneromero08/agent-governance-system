"""Record each native answer immediately. Commit to transports before grading.

FRAME: readout
OFF-FRAME: blind transport across phase trajectories from isolated Eigen Buddy token encoders
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_larch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn unpredictable residuals into new physical measurements without a stage schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native fields drive simulated gauge changes, no deployment or semantic accuracy claim
"""
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import process_time, monotonic
import hashlib
import json
import sys

import numpy as np
import torch

from audit_graft import ROOT, digest, envelope, open_record, pack, seal, transition
from audit_kestrel import Station, LAB, base, real, move, SOURCES
from audit_heron import monitor, response
from larch import Controller, MODES, LIMIT

PIN = '93876abd620fbc4cd423d8ed2d297343f19d322378945a0da417cafd505f7978'
PLAN = LAB/'_research/gates/compass-counterfactual/080.plan.json'
KIND = 'compass.larch.v1'
BITS = ROOT/'larch_calls.jsonl'
PROGRAMS = {
    'audit_heron.py':'cee98962c6a54d42f7ed535d95b2a4aa74762e7b05f20d33b8032a0be6387414',
    'heron_proof.py':'4661eacd6152a160a47b2d1b65388ef23a63af30dc917a4b7923452f0876a5e9',
    'audit_kestrel.py':'2fd9c555e70cc9a97fe53b3f8f942a1b199c766d4df1a86eccd506d84263e297'
}


def setup(label,s):
    seed = int(label.split('-')[-1])+s
    relative = '-relative-' in label
    st = Station(seed, relative)
    a,b = 5+s,11-s

    def phase(offset, start, stride):
        m = base.ComplexVocabLM(seed=seed+offset)
        ids = torch.arange(16)[:,None]*stride+start
        return np.angle(m.embed_complex(ids)[:,0].to(torch.complex128).numpy())

    angles = phase(30000,3,a)
    freq = [.017*a]
    if relative:
        angles -= phase(40000,2,b)
        freq.append(.017*b)
    angles += np.random.default_rng(seed+50000).uniform(0,2*np.pi,32)
    return st,seed,angles,freq


class Journal:
    def __init__(self,fp,record):
        self.fp = fp
        self.record = record

    def emit(self,buf):
        if self.record:
            assert self.fp.write(buf) == len(buf)
        else:
            assert self.fp.read(len(buf)) == buf

    def begin(self,seed,t,mode):
        self.emit(pack(dict(seed=seed,t=t,mode=mode))[:-1]+b',"bits":"')

    def end(self,sha):
        self.emit(b'","sha256":"'+sha.encode()+b'"}\n')


def trace(controller, reply, save=False):
    chain = hashlib.sha256()
    log = []
    length = 0

    def read(kind, js, row):
        nonlocal length
        w = np.asarray(row,dtype=np.complex128)
        w = w/np.linalg.norm(w)
        assert length < 700
        chain.update(kind.encode()+bytes([len(js)])+bytes(js)+w.astype('<c16').tobytes())
        bit = reply(js,w)
        length += 1
        if save:
            log.append((kind,js,w,bit))
        return bit

    item = controller.step(read)
    assert length <= 674
    item.update(n=length,sha256=chain.hexdigest())
    return item,log


def fresh(freq):
    return {m:Controller(m, freq if m=='informed' else ()) for m in MODES}


def acquire(label,s,journal,clock):
    st, seed, angles, freq = setup(label,s)
    policies = fresh(freq)
    frames = []
    for t,theta in enumerate(angles):
        clock()
        with st.rotated(theta) as (target,gap):
            native = monitor(st,target,theta)

            def reply(js,w):
                y = native(js,w)
                journal.emit(b'1' if y else b'0')
                return y

            arms = {}
            for m in MODES:
                journal.begin(seed,t,m)
                item,_ = trace(policies[m],reply)
                journal.end(item['sha256'])
                arms[m] = item
        frames.append(dict(arms=arms,gap=gap))
    print(seed, [x['arms']['live']['n'] for x in frames], flush=True)
    return dict(hash=st.hash, seed=seed, frames=frames)


def cold(policies,fp,seed,t,frame):
    for m in MODES:
        row = json.loads(fp.readline())
        assert (row['mode'],row['seed'],row['t']) == (m,seed,t)
        data = iter(row['bits'])
        item, log = trace(policies[m], lambda js,w:next(data)=='1',m=='live')
        assert next(data,None) is None and row['sha256'] == item['sha256']
        assert pack(item) == pack(frame['arms'][m])
        if m=='live':
            live = log
    return live


def twin(st,theta,log,first):
    # Before the first mixed query the only current readings are the
    # forecast certificate. Earlier installations are held fixed.
    assert all(q[0]=='cert' for q in log[:3]) and log[3][0]=='mixed'
    for j in range(42):
        delta = np.zeros(32)
        if j < 10:
            delta = np.array(first)*[.01,.1,.5,1.,2.][j//2]*(-1 if j%2 else 1)
        else:
            delta[j-10] = np.pi
        alt = theta+delta
        gap = float(abs(np.exp(1j*delta)-1).max())
        if gap <= .002:
            continue
        vals = [response(alt,js,w)-1e-7 for _,js,w,_ in log[:4]]
        if min(map(abs,vals)) <= 1e-11:
            continue
        expected = [q[3] for q in log[:3]]+[not log[3][3]]
        if [v>0 for v in vals] != expected:
            continue
        with st.rotated(alt) as (target,err):
            read = monitor(st,target,alt)
            assert [read(js,w) for _,js,w,_ in log[:4]] == expected
        return dict(alternative=alt.tolist(),choice=j,distance=gap,old_gap=err,answers=expected)
    return None


def grade(st,seed,t,theta,frame,log,policies):
    live = frame['arms']['live']
    fast = not live['fallback'] and bool(live['corrections'])
    witness = twin(st,theta,log,policies['live'].bank[0]) if fast else None
    # Every shorter prefix has exactly the same first checks. After
    # the last failed one the fixed fallback uses 576 singleton bits.
    prefixes = []
    for i,bits in enumerate(live['checks']):
        if not all(bits):
            prefixes.append(dict(rows=i,calibrate=True,cost=3+19*i+576))
    if fast:
        assert len(prefixes)==len(live['corrections']) and prefixes[0]['cost']==579
    rng = np.random.default_rng(seed*100+t)
    u,v = rng.normal(size=32),rng.normal(size=64)
    patch = torch.from_numpy(np.outer(u/np.linalg.norm(u),v/np.linalg.norm(v)))
    wanted = real(st.source[1:])@patch.T
    assert float(wanted.norm()) > 0
    commands = {m:item['angles'] for m,item in frame['arms'].items()}
    commands['sham'] = np.roll(commands['live'],1).tolist()
    results = {}
    with st.rotated(theta) as (target,gap):
        p = st.p.clone()
        before = st.project(target[1:])
        for name,values in commands.items():
            angles = np.asarray(values)
            try:
                st.p.add_(move(patch,angles))
                delta = st.project(target[1:])-before
            finally:
                st.p.copy_(p)
            error = float((delta-wanted).norm()/wanted.norm())
            chord = float(max(abs(np.exp(1j*angles)-np.exp(1j*theta))))
            results[name] = dict(error=error,chord=chord,success=error<=.01 and chord<=.001)
    return dict(truth=theta.tolist(),witness=witness,prefixes=prefixes,grades=results,
                patch=digest(patch.numpy().tobytes()))


def evaluate(streams,tests):
    paired = [(i,g) for x,y in zip(streams,tests,strict=True)
              for i,g in zip(x['frames'],y,strict=True)]
    assert len(paired)==48
    def outcome(m):
        n = [i['arms'][m]['n'] for i,g in paired]
        hits = [g['grades'][m]['success'] for i,g in paired]
        total = sum((701-k)*int(ok) for k,ok in zip(n,hits,strict=True))
        return dict(calls=sum(n), hits=sum(hits), value=total, costs={
            'streams':len(streams),'frames per stream':16,'comparisons per frame':max(n)})
    results = {m:outcome(m) for m in MODES}
    rival = max(MODES[1:],key=lambda m:results[m]['value'])
    signal = sum(g['witness'] is not None and g['grades']['live']['success'] for i,g in paired)
    noise = sum(g['grades']['sham']['success'] for i,g in paired)
    def arm(name):
        return {k:results[name][k] for k in ('costs','value')}
    print('hits, calls', {m:[r['hits'],r['calls']] for m,r in results.items()},
          'witnesses',signal,'best',rival,flush=True)
    row = dict(candidate=arm('live'),baseline=arm(rival),signal=signal,noise=noise,
               uncertainty=0,valid=results['live']['hits']==48)
    return dict(streams=tests,results=results,rival=rival),row


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('check','record') and digest(PLAN.read_bytes()) == PIN
    assert 3*(LIMIT+1)+16*LIMIT+18*32 == 674 < 700 and 12*32 < 700
    start,wall = process_time(),monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for module, pin in SOURCES.items():
        assert digest(Path(module.__file__).read_bytes()) == pin
    for name,pin in PROGRAMS.items():
        assert digest((ROOT/name).read_bytes()) == pin
    labels = json.loads(PLAN.read_bytes())['holdouts']
    families, rows, grades = {}, {}, {}
    record = mode == 'record'

    def clock():
        assert process_time()-start < 1200

    with BITS.open('xb' if record else 'rb',buffering=0 if record else -1) as fp:
        journal = Journal(fp,record)
        for label in labels:
            families[label] = [acquire(label,s,journal,clock) for s in range(3)]
        if not record:
            assert fp.read(1) == b''
    payload = dict(plan=PIN,journal=digest(BITS.read_bytes()),families=families)
    raw = envelope(KIND,payload,[transition({},payload,'stream',0)],'before patch disclosure')
    seal('larch.holo',raw,record)
    frozen = open_record(raw,digest(raw),KIND)
    with BITS.open('rb') as fp:
        for label in labels:
            streams = frozen['families'][label]
            tests = []
            for s,item in enumerate(streams):
                st,seed,angles,freq = setup(label,s)
                assert seed==item['seed'] and item['hash']==st.hash
                policies = fresh(freq)
                checks = []
                for t,frame in enumerate(item['frames']):
                    clock()
                    log = cold(policies,fp,seed,t,frame)
                    checks.append(grade(st,seed,t,angles[t],frame,log,policies))
                tests.append(checks)
            grades[label],rows[label] = evaluate(streams,tests)
        assert not fp.read(1)
    seal('larch_test.json',pack(dict(holo=digest(raw),families=grades))+b'\n',record)
    seal('larch_pairs.json',pack(dict(plan_sha256=PIN,rows=rows,trials=['larch']))+b'\n',record)
    clock()
    print('cpu',process_time()-start,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
