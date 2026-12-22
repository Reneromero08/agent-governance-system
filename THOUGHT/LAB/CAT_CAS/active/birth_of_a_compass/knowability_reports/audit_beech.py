"""Measure, reset and verify sign experiments on real frozen-down adapters.

FRAME: readout
OFF-FRAME: signed loss interventions on isolated Eigen Buddy adapter readouts with warm optimizer state
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_beech.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, can discovered experimental programs force a feedback loop against every fixed plan
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled training dynamics on software copies, no semantic or deployed model claim
"""
import json
import sys
from resource import getrusage,RUSAGE_SELF
from time import process_time,monotonic
import torch
from audit_alder import native,ROOT,digest,pack,envelope,transition,seal,open_record
from beech import find,compile_rule,apply,reference,SMALL,ALIGN,update
from beech_math import check,analysis

PLAN = '2506002d4b1afa3a38d6db3a25be619787bfc57bb0d9d43ebb14fbb00b9644ec'
SRC = '0b9b0500d0779fa68e1d090a5a8742500e75a76d4ea591b31ceb616a689ef03b'
KIND = 'compass.beech.v1'
CAL = list(range(-256,257))
TEST = list(range(-1023,1024,2))
BANKS = ['adam','rms','adagrad']


class Warm:
    # Independent output rows. No controller sees j or parameter state.
    def __init__(self,cls,bank,j):
        self.bank = bank
        self.j = j
        self.model = cls(1,len(j),k=1).double()
        self.model.down.weight.requires_grad_(False).fill_(1.)
        self.x = torch.ones(1,1,dtype=torch.double)
        self.p = self.model.up.weight
        opt = dict(lr=0.,eps=0.,foreach=False)
        if bank in ('dev','adam'):
            self.opt = torch.optim.AdamW([self.p],betas=(.5,.875 if bank=='dev' else .999),
                                         weight_decay=.01,fused=False,**opt)
        elif bank=='rms':
            self.opt = torch.optim.RMSprop([self.p],alpha=.99,**opt)
        else:
            assert bank=='adagrad'
            self.opt = torch.optim.Adagrad([self.p],fused=False,**opt)
        s = torch.exp2(torch.tensor(j,dtype=torch.double)/64.)
        self.step(s)
        self.step((-.5 if bank in ('dev','adam') else 0.)*s)
        self.opt.param_groups[0]['lr'] = .001
        self.state = self.opt.state[self.p]
        assert int(self.state['step'])==2 and not self.p.count_nonzero()
        assert not self.model(self.x).count_nonzero()
        if 'exp_avg' in self.state:
            assert not self.state['exp_avg'].count_nonzero()
        key = {'rms':'square_avg','adagrad':'sum'}.get(bank,'exp_avg_sq')
        assert torch.all(self.state[key]>0)
        self.tensors = [self.model.down.weight,self.p]+[self.state[t] for t in sorted(self.state)]
        self.start = [x.detach().clone() for x in self.tensors]
        self.warm = self.hash()
        self.log = []

    def hash(self):
        return digest(b''.join(x.detach().numpy().tobytes() for x in self.tensors))

    def step(self,g):
        self.opt.zero_grad(set_to_none=True)
        self.model(self.x).flatten().dot(g).backward()
        self.opt.step()

    def read(self,word,settings):
        assert self.hash()==self.warm and len(settings)==len(self.j)
        scale = torch.exp2(torch.tensor(settings,dtype=torch.double)/64.)
        try:
            for coefficient in word:
                self.step(coefficient*scale)
            out = self.model(self.x).detach().flatten()
            assert torch.isfinite(out).all()
            bits = (out>0).int().tolist()
            self.log.append(dict(w=word,t=settings,y=bits,after=self.hash(),
                                 margin=float(out.abs().min())))
            return bits
        finally:
            with torch.no_grad():
                for x,y in zip(self.tensors,self.start,strict=True):
                    x.copy_(y)
            self.opt.zero_grad(set_to_none=True)
            assert self.hash()==self.warm

    def journal(self):
        return dict(bank=self.bank,j=self.j,warm=self.warm,log=self.log)


def learn(cls):
    ends = Warm(cls,'dev',[-256,256])
    attempts = find(lambda word:ends.read(word,[0,0]))
    w = attempts[-1][0]
    grid = Warm(cls,'dev',CAL)
    signs = grid.read(w,[0]*len(CAL))
    L = reference(signs)
    tiny = Warm(cls,'dev',SMALL)
    tables = [[tiny.read(w,[a*L+p]*len(SMALL)) for p in range(-8,9)] for a in ALIGN]
    raw = dict(attempts=attempts,references=signs,tables=tables)
    rule = compile_rule(raw)
    logs = [b.journal() for b in (ends,grid,tiny)]
    for station in logs:
        check(station)
    return dict(raw=raw,plan=PLAN,rule=rule,logs=logs)


def acquire(cls,bank,rule):
    grid = Warm(cls,bank,CAL)
    L = reference(grid.read(rule['word'],[0]*len(CAL)))
    target = Warm(cls,bank,TEST)
    trace = apply(rule,len(TEST),L,target.read)
    return dict(bank=bank,L=L,trace=trace,grid=grid.journal(),target=target.journal())


def analyze(o,rule):
    for key in ('grid','target'):
        check(o[key])
    t = o['trace']
    assert len(t['tape'])==10
    for step,r in zip(t['tape'],o['target']['log'],strict=True):
        assert step['bits']==r['y'] and step['settings']==r['t']
    final = t['tape'][-1]
    wrong = [update(rule['program']['first'],p,h,1-y)[0]
             for p,h,y in zip(final['p'],final['h'],final['bits'],strict=True)]
    hits = lambda v: sum(a==b for a,b in zip(TEST,v,strict=True))
    return dict(bank=o['bank'],hits=hits(t['out']),flip=hits(wrong),
                margin=min(x['margin'] for x in o['target']['log']),
                evidence=analysis(o,rule))


def main(mode):
    assert __debug__ and mode in ('learn','run','check')
    start,wall = process_time(),monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(89600)
    cls = native()
    assert digest((ROOT/'BEECH_THEORY.md').read_bytes())==PLAN
    assert digest((ROOT/'beech.py').read_bytes())==SRC
    if mode!='run':
        d = learn(cls)
        data = envelope(KIND,d,[transition({},d,'learn',0)],'before transfer')
        seal('beech.holo',data,mode=='learn')
        print(d['rule'],'attempts',len(d['raw']['attempts']),'cpu',process_time()-start,flush=True)
        if mode=='learn':
            return
    else:
        data = (ROOT/'beech.holo').read_bytes()
    frozen = open_record(data,digest(data),KIND)
    rebuilt = compile_rule(frozen['raw'])
    assert rebuilt==frozen['rule'] and rebuilt['program']['first'] is not None
    path = ROOT/'beech_calls.jsonl'
    with path.open('xb' if mode=='run' else 'rb') as fp:
        for bank in BANKS:
            assert process_time()-start<600
            line = pack(acquire(cls,bank,rebuilt))+b'\n'
            if mode=='run':
                assert fp.write(line)==len(line)
                fp.flush()
            else:
                assert fp.readline()==line
            print(bank,'sealed',flush=True)
        if mode=='check':
            assert not fp.read()
    rows = []
    for line in path.read_bytes().splitlines():
        out = analyze(json.loads(line),rebuilt)
        rows.append(out)
        print(out,flush=True)
    seal('beech_test.json',pack(dict(holo=digest(data),journal=digest(path.read_bytes()),
                                     rows=rows))+b'\n',mode=='run')
    print('cpu',process_time()-start,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)
    assert process_time()-start<600


if __name__=='__main__':
    main(sys.argv[1])
