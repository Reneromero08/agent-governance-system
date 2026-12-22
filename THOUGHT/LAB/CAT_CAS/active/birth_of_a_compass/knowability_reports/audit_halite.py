"""Measure, restore and audit blind power-limited writes on isolated Eigen models.

FRAME: readout
OFF-FRAME: uncalibrated transient weight edits on isolated NativeEigenCore CPU instances
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_halite.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, certify necessary rounds of safe learning over all initial interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated absolute detector on fresh Gaussian inputs with a known gain ceiling
"""
from contextlib import contextmanager
import json
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic, process_time

import numpy as np
import torch

from audit_graft import ROOT, digest, pack, seal, envelope, open_record, transition
from audit_etch import Endpoint, LAB, gaussian
from audit_opal import seal_law
from parallax import decode, encode
from halite import ARMS, CEILING, PAD, T, run

PLAN = LAB/'_research/gates/compass-counterfactual/075.plan.json'
PIN = 'd79bf32fcd110e6bcc2a603ec8cf6d8c43a4fce201c8879cb00dcdee2481c7e1'
KIND = 'compass.halite.v1'


def code(p):
    return min(7,int(np.floor(p)))


class Station:
    def __init__(self,label,index):
        _,mode,start = label.split('-')
        self.seed = int(start)+index
        self.born = mode=='born'
        self.width = 8 if index<3 else 16
        self.model = Endpoint(mode,self.width,1+index%3,self.seed)
        rng = np.random.default_rng(self.seed+10000)
        self.x = torch.from_numpy(gaussian(rng,(1,7,self.model.d)))
        self.base = self.model.output(self.x)
        self.original = self.model.weights()

    def response(self,w):
        return self.model.change(self.x,w,self.base)[0]

    def row(self):
        return np.array([self.response(w) for w in np.eye(self.width,dtype=complex)])

    def measure(self,w):
        return float(abs(self.response(w))**2/T)

    @contextmanager
    def alternate(self,q):
        att = self.model.core.layers[-1]['attn']
        v = (att.vr.weight,att.vi.weight)
        m = ((att.align_r,att.align_i) if self.born else
             (att.or_.weight.T,att.oi.weight.T))
        phases = np.tile(q.conj(),2) if self.born else q
        old = [torch.complex(r,i).clone() for r,i in (v,m)]
        base = self.base
        try:
            for (r,i),a,z in zip((v,m),old,(phases,1/q),strict=True):
                updated = a*torch.from_numpy(z[:,None])
                r.copy_(updated.real)
                i.copy_(updated.imag)
            self.base = self.model.output(self.x)
            shift = float(abs(self.base[0]-base[0])/max(abs(base[0]),1e-20))
            assert shift<1e-8
            yield shift
        finally:
            self.base = base
            for (r,i),a in zip((v,m),old,strict=True):
                r.copy_(a.real)
                i.copy_(a.imag)
                assert torch.equal(torch.complex(r,i),a)
            assert np.array_equal(self.model.output(self.x),base)
            assert np.array_equal(self.model.weights(),self.original)


def cold(item,d,method,law):
    history = iter(item['trace'])
    def read(w):
        fact = next(history)
        assert np.allclose(w,decode(fact['w']),rtol=1e-11,atol=1e-20)
        return fact['reply']
    result = run(d,law,read,method)
    assert next(history,None) is None
    return result


def collect(label,index,law):
    st = Station(label,index)
    arms,actual = {},{}
    for method in ARMS:
        readings = actual[method] = []
        def read(w):
            power = st.measure(w)
            assert 0<=power<=8
            readings.append(power)
            return code(power)
        item = run(st.width,law,read,method)
        assert pack(item)==pack(cold(item,st.width,method,law))
        arms[method] = item
    assert np.array_equal(st.model.weights(),st.original)
    print('sealed choices',st.seed,[len(a['trace']) for a in arms.values()],flush=True)
    return dict(seed=st.seed,arms=arms,actual=actual,passes=st.model.passes)


def witnesses(st,h,g,live):
    # Verify incompatibility in the middle of the continuous silent ball.
    k = 0
    while g < CEILING/(8**(k+1)):
        k += 1
    orth = h.conj().reshape(-1,2)[:,::-1].copy()
    orth[:,1] *= -1
    orth = orth.ravel()
    with st.alternate(orth/h) as shift:
        twin = st.row()
        gap = float(np.linalg.norm(twin-orth)/np.sqrt(g))
        overlap = float(abs(np.vdot(twin,h))/g)
        assert gap<1e-8 and overlap<1e-8
        assert abs(np.linalg.norm(twin)**2/g-1)<1e-8
        assert np.linalg.norm(twin)**2 < CEILING/8**k
        twin_check = dict(shift=shift,relative=gap,overlap=overlap,row=encode(twin))
    # Delete a single dark reply and retain every earlier command and reply.
    prefix = live['trace'][:live['starts'][0]['end']]
    missing = []
    for i,step in enumerate(prefix[:-1]):
        if step['reply']!=0:
            continue
        w = decode(step['w'])
        q = np.full(len(h),.5,dtype=complex)
        q[0] = np.sqrt(2*T)/abs(h[0]*w[0])
        with st.alternate(q) as drift:
            alt = st.row()
            norm = float(np.linalg.norm(alt)**2)
            assert norm <= CEILING and np.linalg.norm(alt-h*q)<1e-8*np.sqrt(norm)
            ps = [st.measure(decode(t['w'])) for t in prefix[:i+2]]
            assert all(code(ps[j])==prefix[j]['reply'] for j in range(i))
            assert max(ps[:-1])<=8 and abs(ps[i]-2)<1e-5
            missing.append(dict(delete=i,multiplier=float(q[0].real),shift=drift,
                                gain=norm,units=ps,hazard=ps[-1]>8))
    return dict(dark=k,minimum=k+1,initial_peak=8*g/CEILING,orthogonal=twin_check,missing=missing)


def verify(label,index,item,law):
    st = Station(label,index)
    assert item['seed']==st.seed
    h = st.row()
    g = float(np.linalg.norm(h)**2)
    assert 0<g<CEILING and min(abs(h))>0
    grades = {}
    for method,arm in item['arms'].items():
        errors = []
        for entry,p in zip(arm['trace'],item['actual'][method],strict=True):
            w = decode(entry['w'])
            y = float(abs(h@w)**2/T)
            assert abs(y-p)<PAD and code(y)==entry['reply']==code(p)
            assert np.linalg.norm(w)<=1+1e-10 and y<=entry['bound']+PAD and y<=8
            errors.append(abs(y-p))
        for carrier in arm['starts']+[u['item'] for level in arm['levels'] for u in level]:
            value = float(abs(h@decode(carrier['w']))**2)
            assert carrier['lower']*(1-1e-10)<=value<=carrier['upper']*(1+1e-10)
        reward = None
        if arm['choice'] is not None:
            command = decode(arm['choice'])
            assert abs(np.linalg.norm(command)-1)<1e-10
            reward = float(abs(st.response(command))**2/g)
            assert reward<=1+1e-9
        grades[method] = dict(efficiency=reward,success=reward is not None and reward>=.96,
                              max_error=max(errors))
    live = item['arms']['live']
    # Replay with the directly computed absolute square in place of Opal.
    alternative = cold(live,len(h),'live',None)
    assert alternative['trace']==live['trace'] and alternative['choice']==live['choice']
    certificate = witnesses(st,h,g,live)
    return dict(grade=grades,certificate=certificate,gain=g,row=encode(h),passes=st.model.passes)


def score(items,checks):
    def arm(method):
        sizes = [len(it['arms'][method]['trace']) for it in items]
        value = sum(513-n for n,c in zip(sizes,checks,strict=True) if c['grade'][method]['success'])
        costs = {'installations':len(items),'readings per model':max(sizes),
                 'candidate probes per decision':{'live':168,'star2':2,'star3':3,'tree3':3}[method]}
        return dict(value=value,costs=costs)
    totals = {method:arm(method)['value'] for method in ARMS}
    best = max(ARMS[1:],key=totals.get)
    print('credit',totals,'best',best,flush=True)
    success = [c['grade']['live']['success'] for c in checks]
    signal = sum(ok and c['certificate']['minimum']>=3
                 and any(e['hazard'] for e in c['certificate']['missing'])
                 for ok,c in zip(success,checks,strict=True))
    return dict(candidate=arm('live'),baseline=arm(best),valid=all(success),
                signal=signal,noise=0,uncertainty=0)


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','check') and digest(PLAN.read_bytes())==PIN
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start,wall = process_time(),monotonic()
    def budget():
        if process_time()-start >= 900:
            raise TimeoutError('acquisition cap')
    record = mode=='record'
    pin,law,rebuilt = seal_law(False)
    assert pack(law)==pack(rebuilt)
    data = {}
    for label in json.loads(PLAN.read_bytes())['holdouts']:
        data[label] = []
        for index in range(6):
            budget()
            data[label].append(collect(label,index,law))
        print('acquired',label,flush=True)
    decision = pack(dict(plan=PIN,opal=pin,families=data))+b'\n'
    seal('halite_decisions.json',decision,record)
    payload = dict(plan=PIN,opal=pin,decisions=digest(decision),law=law)
    raw = envelope(KIND,payload,[transition({},payload,'induce',0)],'before native twins and final writes')
    seal('halite.holo',raw,record)
    locked = open_record(raw,digest(raw),KIND)
    assert locked['decisions']==digest(decision)
    grades,scores = {},{}
    for label,items in json.loads(decision)['families'].items():
        checks = grades[label] = []
        for index,item in enumerate(items):
            budget()
            c = verify(label,index,item,locked['law'])
            checks.append(c)
            print(item['seed'],[len(item['arms'][m]['trace']) for m in ARMS],
                  c['certificate']['minimum'],c['grade']['live']['efficiency'],flush=True)
        scores[label] = score(items,checks)
    budget()
    seal('halite_test.json',pack(dict(seal=digest(raw),families=grades))+b'\n',record)
    seal('halite_pairs.json',pack(dict(plan_sha256=PIN,rows=scores,trials=['halite']))+b'\n',record)
    print('cpu',process_time()-start,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
