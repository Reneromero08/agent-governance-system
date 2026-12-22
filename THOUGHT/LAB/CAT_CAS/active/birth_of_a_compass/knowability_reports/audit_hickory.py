"""Acquire native signs without giving optimizer state to the experiment builder.

FRAME: readout
OFF-FRAME: terminal signs on controlled Eigen Buddy adapter updates with changing optimizer schedules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_hickory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, convert a failed learned instrument into measurements of an unknown transition law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: scalar software control only, no language quality or deployment claim
"""
from pathlib import Path
import base64
import json
from resource import getrusage,RUSAGE_SELF
from time import process_time,monotonic
import sys
import zlib

import numpy as np
import torch
from audit_alder import native,ROOT,digest,pack,envelope,transition,seal,open_record
from beech import compile_rule
from hickory import measure,layout,discover,fit,control
from hickory_ref import source,grade

PLAN = '1866b36c7942a56924fc48862ccf85a6f76635c090570d010d1cab678c4513ff'
SRC = '680761f8a1f17dd2ce4618116ec35e3b9c9de29aec6e1329d24c1b04507b2bda'
OLD = '8388eb3eb6ecd0dd854c6bb6dc33c164031cc56e37452d1699e626df1c1d936d'
KIND = 'compass.hickory.v1'


def inherit():
    d = open_record((ROOT/'beech.holo').read_bytes(),OLD,'compass.beech.v1')
    assert compile_rule(d['raw'])==d['rule']
    return d['rule']


def setup(seed):
    rng = np.random.default_rng(seed)
    n = [6,9,15,24][seed%100]
    scale = float(rng.uniform(1,1.7))
    rates = [1.]+rng.uniform(.8,1.2,n-1).tolist()
    ret = rng.uniform(.94,.985,n+2).tolist() if seed>=89800 else [1.]*(n+2)
    return dict(seed=seed,s=scale,rates=rates,ret=ret)


class Station:
    def __init__(self,cls,setup,k):
        self.setup = setup
        self.k = k
        self.model = cls(1,k,k=1).double()
        self.model.down.weight.requires_grad_(False).fill_(1.)
        self.x = torch.ones(1,1,dtype=torch.double)
        self.p = self.model.up.weight
        self.rms = setup['ret'][0]<1
        opts = dict(lr=0.,eps=0.,foreach=False)
        self.opt = (torch.optim.RMSprop([self.p],**opts) if self.rms else
                    torch.optim.Adagrad([self.p],fused=False,**opts))
        self.group = self.opt.param_groups[0]
        self.step(np.full(k,setup['s']),0)
        self.step(np.zeros(k),1)
        state = self.opt.state[self.p]
        assert not self.p.count_nonzero() and int(state['step'])==2
        assert torch.all(state['square_avg' if self.rms else 'sum']>0)
        self.tensors = [self.model.down.weight,self.p]+[state[t] for t in sorted(state)]
        self.start = [x.detach().clone() for x in self.tensors]
        self.warm = self.hash()
        self.log = []

    def hash(self):
        return digest(b''.join(x.detach().numpy().tobytes() for x in self.tensors))

    def step(self,g,i):
        if self.rms:
            self.group['alpha'] = self.setup['ret'][i]
        self.group['lr'] = 0. if i<2 else .001*self.setup['rates'][i-2]
        self.opt.zero_grad(set_to_none=True)
        self.model(self.x).flatten().dot(torch.tensor(g,dtype=torch.double)).backward()
        self.opt.step()

    def read(self,g):
        assert g.shape==(self.k,len(self.setup['rates'])) and self.hash()==self.warm
        try:
            for i,column in enumerate(g.T,2):
                self.step(column,i)
            ans = self.model(self.x).detach().flatten()
            assert torch.isfinite(ans).all()
            bits = (ans>0).int().tolist()
            self.log.append(dict(g=g.tolist(),y=bits,after=self.hash(),
                                 weight=self.p.detach().flatten().tolist()))
            return bits
        finally:
            with torch.no_grad():
                for p,old in zip(self.tensors,self.start,strict=True):
                    p.copy_(old)
            self.group['lr'] = 0.
            if self.rms:
                self.group['alpha'] = self.setup['ret'][1]
            self.opt.zero_grad(set_to_none=True)
            assert self.hash()==self.warm

    def journal(self):
        return dict(warm=self.warm,k=self.k,log=self.log)


def twins(cls,rule):
    result = []
    for rho in (.99,1.):
        s = 1.13/np.sqrt(rho*(4-rho))
        h = dict(s=float(s),rates=[1.,1.],ret=[rho]*4)
        old = Station(cls,h,513)
        old.read(np.exp2(np.arange(-256,257)[:,None]/64)*np.array(rule['word']))
        new = Station(cls,h,1)
        cuts = [measure(rule,2,[(1,.5)],i,new.read) for i in (0,1)]
        result.append(dict(setup=h,old=old.journal(),new=new.journal(),cuts=cuts))
    return result


def replay(log):
    it = iter(log['log'])
    def read(g):
        e = next(it)
        assert g.tolist()==e['g']
        return e['y']
    return read,it


def rebuild(raw,rule):
    read,it = replay(raw['measured'])
    cuts = [measure(rule,5,layout(5,True),i,read) for i in (0,1)]
    assert next(it,None) is None and pack(cuts)==pack(raw['cuts'])
    ask,it = replay(raw['disputed'])
    found = discover(rule,cuts,ask)
    assert next(it,None) is None and pack(found)==pack(raw['found'])
    return found


def learn(cls,rule):
    blind = twins(cls,rule)
    assert blind[0]['old']['log'][0]['y']==blind[1]['old']['log'][0]['y']
    h = dict(s=1.12,rates=[1.,.83,1.18,.92,1.09],ret=[.956]*7)
    slots = layout(5,True)
    probe = Station(cls,h,len(slots))
    cuts = [measure(rule,5,slots,i,probe.read) for i in (0,1)]
    fresh = Station(cls,h,1)
    found = discover(rule,cuts,fresh.read)
    raw = dict(twins=blind,plan=PLAN,prior=OLD,setup=h,cuts=cuts,found=found,
               measured=probe.journal(),disputed=fresh.journal())
    rebuild(raw,rule)
    return raw


def acquire(cls,rule,found,seed):
    h = setup(seed)
    n = len(h['rates'])
    z = found['scores'][0]
    first = found['history']['survivors'][0]
    program = found['candidates'][first]
    slots = layout(n,False)
    probe = Station(cls,h,len(slots))
    cuts = measure(rule,n,slots,z['moving'],probe.read)
    rng = np.random.default_rng(seed+5000)
    shape = (128,n-1)
    prefix = rng.normal(size=shape)*2**rng.uniform(-2,2,shape)
    coord = fit(cuts,z['p'],z['q'])
    arms = {}
    if coord is not None:
        arms['live'] = control(prefix,coord,program)
        arms['recent'] = control(prefix,coord,program[:-1]+['recent'])
        arms['none'] = control(prefix,coord,program[:2]+[0]+program[3:])
        wrong = dict(coord)
        for name in ('C','D'):
            wrong[name] = coord[name][:1]+np.roll(coord[name][1:],1).tolist()
        arms['shuffle'] = control(prefix,wrong,program)
        arms['source'] = source(prefix,cuts)
    return dict(seed=seed,setup=h,prefix=prefix.tolist(),cuts=cuts,station=probe.journal(),
                coord=coord,arms=arms)


def line(data):
    blob = pack(data)
    return pack(dict(seed=data['seed'],sha=digest(blob),
                     data=base64.b64encode(zlib.compress(blob)).decode('ascii')))+b'\n'


def unpack(line):
    row = json.loads(line)
    blob = zlib.decompress(base64.b64decode(row['data']))
    assert digest(blob)==row['sha']
    return json.loads(blob)


def main(mode):
    assert __debug__ and mode in ('learn','run','check')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(89650)
    start,wall = process_time(),monotonic()
    cls = native()
    rule = inherit()
    assert digest((ROOT/'HICKORY_THEORY.md').read_bytes())==PLAN
    assert digest((ROOT/'hickory.py').read_bytes())==SRC
    if mode!='run':
        d = learn(cls,rule)
        data = envelope(KIND,d,[transition({},d,'discriminate',0)],'before transfer')
        seal('hickory.holo',data,mode=='learn')
        a = d['found']
        print('top',a['scores'][:2],'shuffled',a['shuffled'][:1])
        print('short fits',len(a['candidates']),a['candidates'][:8])
        print('history',a['history'],'cpu',process_time()-start,flush=True)
        if mode=='learn':
            return
    else:
        data = (ROOT/'hickory.holo').read_bytes()
    raw = open_record(data,digest(data),KIND)
    found = rebuild(raw,rule)
    assert found['history']['survivors']
    path = ROOT/'hickory_calls.jsonl'
    with path.open('xb' if mode=='run' else 'rb') as fp:
        for base in (89700,89800):
            for seed in range(base,base+4):
                assert process_time()-start<900
                blob = line(acquire(cls,rule,found,seed))
                if mode=='run':
                    assert fp.write(blob)==len(blob)
                    fp.flush()
                else:
                    assert fp.readline()==blob
                print(seed,'sealed',flush=True)
        if mode=='check':
            assert not fp.read()
    path2 = ROOT/'hickory_outcomes.jsonl'
    rows = []
    with path2.open('xb' if mode=='run' else 'rb') as fp:
        for b in path.read_bytes().splitlines():
            assert process_time()-start<900
            o = unpack(b)
            sensor = Station(cls,o['setup'],128)
            result = grade(o,sensor)
            blob = line(dict(seed=o['seed'],calls=sensor.journal()))
            if mode=='run':
                assert fp.write(blob)==len(blob)
                fp.flush()
            else:
                assert fp.readline()==blob
            rows.append(result)
            print(result,flush=True)
        if mode=='check':
            assert not fp.read()
    totals = dict(program=digest(data),calls=digest(path.read_bytes()),
                  outcomes=digest(path2.read_bytes()),rows=rows)
    seal('hickory_test.json',pack(totals)+b'\n',mode=='run')
    print('cpu',process_time()-start,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)
    assert process_time()-start<900


if __name__=='__main__':
    main(sys.argv[1])
