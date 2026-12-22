"""Issue native probes and validate every claimed missing-observation witness.

FRAME: readout
OFF-FRAME: power-only calibration of a terminal weight edit on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_parallax.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, make an experiment admissible by eliminating a physically realizable alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated exposure limit on random models with an exact service archive
"""
import json
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic, process_time

import numpy as np
import torch

from audit_graft import ROOT, digest, pack, seal, envelope, open_record, transition
from audit_etch import Endpoint, LAB, gaussian
from audit_opal import seal_law
from parallax import bins, clear, coordinates, decode, encode, run

PLAN = LAB/'_research/gates/compass-counterfactual/074.plan.json'
PIN = 'c431c906a71b1a05e0073a39f8e477292d3421a8ee1eccadb265ba475241a163'
KIND = 'compass.parallax.v1'
ARMS = ('live','analytic','fresh','frozen')


class Station:
    def __init__(self,label,index):
        _,mode,start = label.split('-')
        self.seed = int(start)+index
        self.born = mode == 'born'
        self.width = 8 if index < 4 else 10
        self.model = Endpoint(mode,self.width,2,self.seed)
        rng = np.random.default_rng(self.seed+10000)
        self.x = torch.from_numpy(gaussian(rng,(1,7,self.model.d)))
        self.base = self.model.output(self.x)
        self.eye = np.eye(self.width,dtype=complex)
        self.original = self.model.weights()

    def response(self,w):
        # Recompute the zero on a rephased copy before using its edits.
        return self.model.change(self.x,w,self.base)[0]

    def service(self):
        pure = [float(abs(self.response(w))**2) for w in self.eye]
        p = int(np.argmax(pure))
        star = [float(abs(self.response(w-self.eye[p]))**2) if j!=p else None
                for j,w in enumerate(self.eye)]
        return pure,star

    def power(self,w,scale):
        return float(abs(self.response(w))**2/scale)

    def twin(self,row,actual,writes,scale,pure,star):
        # Multiply value projections by q (conjugate q on Born) and compensate
        # every output channel. All heads sharing a Born coordinate must move.
        att = self.model.core.layers[-1]['attn']
        v = (att.vr.weight,att.vi.weight)
        m = ((att.align_r,att.align_i) if self.born else
             (att.or_.weight.T,att.oi.weight.T))
        q = row/actual
        q /= abs(q)
        phases = np.tile(q.conj(),2) if self.born else q
        old = [torch.complex(r,i).clone() for r,i in (v,m)]
        before = self.base
        try:
            for (r,i),a,z in zip((v,m),old,(phases,q.conj()),strict=True):
                updated = a*torch.from_numpy(z[:,None])
                r.copy_(updated.real)
                i.copy_(updated.imag)
            self.base = self.model.output(self.x)
            shift = float(abs(self.base[0]-before[0])/np.sqrt(scale))
            assert shift < 1e-8
            u,s = self.service()
            residual = max(abs(a-b)/scale for a,b in zip(u+s,pure+star,strict=True) if a is not None)
            assert residual < 1e-8
            h = gauge(self,scale,pure)
            err = float(max(abs(h-row)))
            assert err < 1e-8
            powers = [self.power(w,scale) for w in writes]
            return dict(original=shift,service=residual,row=err,powers=powers,
                        overlap=float(abs(np.vdot(actual,h))))
        finally:
            self.base = before
            for (r,i),a in zip((v,m),old,strict=True):
                r.copy_(a.real)
                i.copy_(a.imag)
                assert torch.equal(torch.complex(r,i),a)
            assert np.array_equal(self.model.output(self.x),before)
            assert np.array_equal(self.model.weights(),self.original)


def gauge(station,scale,pure):
    h = np.array([station.response(w) for w in station.eye])/np.sqrt(scale)
    p = np.argmax(pure)
    return h*(abs(h[p])/h[p])


def collect(label,index,law):
    st = Station(label,index)
    pure,star = st.service()
    scale = sum(pure)
    def read(w):
        power = st.power(w,scale)
        assert power<=.25 and clear(power)
        return int(bins(power))
    arms = {}
    for method in ARMS:
        row = run(pure,star,law,method,st.seed,read)
        history = iter(row['trace'])
        def replay(w):
            old = next(history)
            assert np.array_equal(w,decode(old['w']))
            return old['reply']
        assert pack(run(pure,star,law,method,st.seed,replay)) == pack(row)
        assert next(history,None) is None
        arms[method] = row
    assert np.array_equal(st.model.weights(),st.original)
    return dict(seed=st.seed,pure=pure,star=star,arms=arms,passes=st.model.passes)


def links(st,pure,star,actual,rows,trace):
    scale = sum(pure)
    writes = [decode(t['w']) for t in trace]
    answers = np.array([t['reply'] for t in trace],dtype=int)
    n = len(trace)
    power = abs(rows@np.array(writes).reshape(n,len(pure)).T)**2
    hits = bins(power)
    overlap = abs(rows@actual.conj())
    depths = [1]*n+[0]
    paths = [[i] for i in range(n)]+[[]]
    edges = []
    for j in range(1,n+1):
        for i in range(j):
            match = ((hits[:,:j]!=answers[:j]).sum(axis=1)==1) & (hits[:,i]!=answers[i])
            match &= (power[:,:j] <= .25).all(axis=1)
            if j == n:
                match &= overlap < 1-1e-7
            else:
                match &= power[:,j] > .25+1e-7
            ids = np.flatnonzero(match)
            if not len(ids):
                continue
            k = int(ids[0])
            check = st.twin(rows[k],actual,writes[:j+1],scale,pure,star)
            native = np.array(check['powers'])
            assert clear(native[:j]).all() and np.all(native[:j]<=.25)
            assert np.array_equal(bins(native[:j]),hits[k,:j])
            if j == n:
                assert check['overlap'] < 1-1e-7
            else:
                assert native[j] > .25+1e-7
            edges.append(dict(deleted=i,target=j,twin=k,check=check))
            path = paths[i]+([j] if j<n else [])
            if len(path)>depths[j]:
                depths[j] = len(path)
                paths[j] = path
    return dict(edges=edges,depth=depths[n],path=paths[n])


def verify(label,index,item,law):
    st = Station(label,index)
    pure,star = st.service()
    assert [pure,star] == [item['pure'],item['star']] and item['seed']==st.seed
    scale = sum(pure)
    rows = coordinates(pure,star,law)
    direct = coordinates(pure,star)
    assert np.max(abs(rows-direct)) < 1e-8
    actual = gauge(st,scale,pure)
    truth = int(np.argmin(np.linalg.norm(rows-actual,axis=1)))
    assert max(abs(rows[truth]-actual)) < 1e-8
    grades = {}
    for method,r in item['arms'].items():
        ids = np.arange(len(rows))
        readings = []
        for t in r['trace']:
            w = decode(t['w'])
            y = st.power(w,scale)
            assert np.linalg.norm(w)<=1+1e-12 and y<=.25 and int(bins(y))==t['reply']
            p = abs(rows[ids]@w)**2
            q = abs(direct[ids]@w)**2
            assert clear(p).all() and clear(q).all() and max(p)<=.25 and max(q)<=.25
            assert np.array_equal(bins(p),bins(q))
            assert len(ids) == t['before']
            ids = ids[bins(q)==t['reply']]
            assert len(ids) == t['after'] and truth in ids
            readings.append(y)
        reward = None
        if r['choice'] is not None:
            w = decode(r['choice'])
            assert len(ids)==1 and abs(np.linalg.norm(w)-1)<1e-12
            reward = st.power(w,scale)
            assert reward <= 1+1e-9
        grades[method] = dict(powers=readings,reward=reward,
                              success=reward is not None and reward>=1-1e-9)
    graph = links(st,pure,star,actual,rows,item['arms']['live']['trace'])
    return dict(truth=truth,grades=grades,graph=graph,passes=st.model.passes)


def score(items,checks):
    def arm(method):
        policies = [it['arms'][method] for it in items]
        value = sum(15-len(p['trace']) for p,c in zip(policies,checks,strict=True)
                    if c['grades'][method]['success'])
        costs = {'installations':len(items),
                 'service readings per model':max(len(it['pure'])*2-1 for it in items),
                 'coarse readings per model':max(len(p['trace']) for p in policies),
                 'directions per turn':max(max(p['work']) for p in policies)}
        return dict(value=value,costs=costs)
    totals = {method:arm(method)['value'] for method in ARMS}
    best = max(ARMS[1:],key=totals.get)
    print('credit',totals,'best',best,flush=True)
    return dict(candidate=arm('live'),baseline=arm(best),
                valid=all(c['grades']['live']['success'] for c in checks),
                signal=sum(c['graph']['depth']>=3 for c in checks),noise=0,uncertainty=0)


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
    assert pack(law) == pack(rebuilt)
    data = {}
    for label in json.loads(PLAN.read_bytes())['holdouts']:
        data[label] = []
        for index in range(8):
            budget()
            data[label].append(collect(label,index,law))
        print('acquired',label,flush=True)
    decision = pack(dict(plan=PIN,opal=pin,families=data))+b'\n'
    seal('parallax_decisions.json',decision,record)
    payload = dict(plan=PIN,opal=pin,decisions=digest(decision),law=law)
    raw = envelope(KIND,payload,[transition({},payload,'induce',0)],'before native twins and final writes')
    seal('parallax.holo',raw,record)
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
                  c['graph']['path'],len(c['graph']['edges']),flush=True)
        scores[label] = score(items,checks)
    budget()
    seal('parallax_test.json',pack(dict(seal=digest(raw),families=grades))+b'\n',record)
    seal('parallax_pairs.json',pack(dict(plan_sha256=PIN,rows=scores,trials=['parallax']))+b'\n',record)
    print('cpu',process_time()-start,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
