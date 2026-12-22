"""Collect, seal and replay small one-step interventions, without a teacher model.

FRAME: readout
OFF-FRAME: isolated Eigen Buddy low rank phase adapters with controlled input columns
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_alder.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, distinguish access from scheduling and derive the entire observable space
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic training on software copies, no model deployment or quality claim
"""
import ast
from itertools import combinations,product
from pathlib import Path
import sys
from time import process_time,monotonic
from resource import getrusage,RUSAGE_SELF
import zlib

import numpy as np
from numpy.linalg import norm
from scipy.special import ndtr
import torch
from torch import nn
from audit_graft import ROOT, digest, pack, envelope, open_record, transition, seal
from alder import build, induce

LAB = ROOT.parents[3]
PRIOR = '5c3139da0f094246e5ab7040ad2b8f866a089b29f1876aaa52fe07df19ecf6f7'
PLAN = '66d57d21ee8a2758b5f16190048a006b0c3259b509b756a94c45e8f0e6df4348'
MODULE = 'd0f1fb4412da145a5b3854827abe75ec4d98239be162d449683402881d5220a7'
KIND = 'compass.alder.v1'
ADAM,EPS,DECAY = .001,1e-8,1-.001*.01


def native():
    path = LAB/'EIGEN_HOLO/eigen_buddy/training/auto_feedback.py'
    source = path.read_bytes()
    assert digest(source)==MODULE
    node, = [n for n in ast.parse(source).body if isinstance(n,ast.ClassDef)
             and n.name=='LowRankPhaseAdapter']
    space = {'nn':nn}
    exec(compile(ast.Module([node],[]),str(path),'exec'),space)
    return space[node.name]


def gelu(x):
    return x*ndtr(x)


def inverse(y):
    lo,hi = np.zeros_like(y),np.full_like(y,2.)
    assert np.all((y>0)&(y<gelu(hi)))
    for _ in range(60):
        mid = (lo+hi)*.5
        small = gelu(mid)<y
        lo,hi = np.where(small,mid,lo),np.where(small,hi,mid)
    return (lo+hi)*.5


class Station:
    def __init__(self,cls,source,probe):
        self.k,self.n = k,n = source.shape
        self.probe = probe
        data = np.column_stack([source,np.eye(k),probe])
        self.model = cls(data.shape[1],1,k).double()
        self.eye = torch.eye(data.shape[1],dtype=torch.double)
        with torch.no_grad():
            self.model.down.weight.copy_(torch.tensor(data))
            assert not self.model.up.weight.count_nonzero()
            assert not self.model(self.eye).count_nonzero()
        self.params = list(self.model.parameters())
        self.initial = [p.detach().clone() for p in self.params]
        self.stamp = self.hash()
        self.log = []

    def hash(self):
        return digest(b''.join(p.detach().numpy().tobytes() for p in self.params))

    def call(self,w,sgd=False):
        assert self.hash()==self.stamp and len(w)==self.n and min(w)>=0
        lr = ADAM/EPS if sgd else ADAM
        decay = 1. if sgd else DECAY
        opt = (torch.optim.SGD if sgd else torch.optim.AdamW)(
            self.params,lr=lr,foreach=False,fused=False)
        opt.zero_grad(set_to_none=True)
        try:
            with torch.enable_grad():
                y = self.model(self.eye[:self.n]).flatten()
                loss = torch.tensor(w,dtype=torch.double).dot((1-y)**2)*(EPS/2)
                loss.backward()
                assert not self.model.down.weight.grad.count_nonzero()
                opt.step()
            with torch.no_grad():
                out = self.model(self.eye[self.n:]).flatten().numpy()/ADAM
                row = out[:self.k]/gelu(decay)
                z = out[self.k:]
                assert np.isfinite(out).all()
                entry = dict(command=list(map(float,w)),row=row.tolist(),
                             probe=z.tolist(),post=self.hash())
                self.log.append(entry)
                return entry
        finally:
            with torch.no_grad():
                for x,a in zip(self.params,self.initial,strict=True):
                    x.copy_(a)
            opt.zero_grad(set_to_none=True)
            assert self.hash()==self.stamp


def discovery(cls):
    old = open_record((ROOT/'banyan.holo').read_bytes(),PRIOR,'compass.banyan.v1')
    cols = np.random.default_rng(89100).uniform(.02,2,(16,2))
    st = Station(cls,cols,np.ones(16))
    for w in ([1,0],[0,1],[1,1]):
        st.call(w)
    fit = induce(old['program'],st.log)
    assert pack(fit)==pack(induce(old['program'],st.log))
    return dict(prior=PRIOR,plan=PLAN,module=MODULE,raw=st.log,fit=fit)


def banks():
    for r in range(2,7):
        yield 89200+r,(2,)*r,2**r
    for i,factors in enumerate(((3,3),(3,4,3),(2,3,4,2))):
        yield 89300+i,factors,int(np.prod(factors))
    yield 89400,(3,3,3),17
    yield 89401,(4,4,4),35
    yield 89500,(3,),16
    yield 89501,(4,),32


def draw(seed,factors,k):
    rng = np.random.default_rng(seed)
    if seed>=89500:
        X = rng.uniform(.02,2,(k,factors[0]))
    else:
        scale = rng.uniform(.8,1.2,len(factors))
        levels = [s*np.geomspace(.02,2,n) for s,n in zip(scale,factors,strict=True)]
        X = np.array(list(product(*levels)))
        X = X[rng.permutation(len(X))[:k]]
    return X,rng.uniform(.1,1.5,k)


def acquire(cls,rule,seed,factors,k):
    X,p = draw(seed,factors,k)
    n = X.shape[1]
    arms = {}
    for mode in ('live','direct','add','open','dense','sgd'):
        st = Station(cls,X,p)
        if mode in ('dense','sgd'):
            commands = (np.random.default_rng(seed+10000).uniform(.1,2,(k,n))
                        if mode=='dense' else arms['live']['program']['commands'])
            for cmd in commands:
                st.call(cmd,mode=='sgd')
            result = dict(commands=np.array(commands).tolist())
        else:
            def read(cmd):
                return {'row':st.call(cmd)['row']}
            result = build(mode,rule,n,k,read)
            if mode=='open':
                for cmd in result['commands'][len(st.log):]:
                    st.call(cmd)
        assert result['commands']==[e['command'] for e in st.log]
        arms[mode] = dict(program=result,calls=st.log)
    return dict(seed=seed,k=k,n=n,source=X.tolist(),probe=p.tolist(),arms=arms,initial=st.stamp)


def spaces(X):
    # One basis vector per equality class for each coordinate projection.
    k,n = X.shape
    for m in range(1,n+1):
        indicators = []
        for I in combinations(range(n),m):
            _,f = np.unique(X[:,I],axis=0,return_inverse=True)
            indicators.append(np.eye(f.max()+1)[f.reshape(-1)])
        a = np.hstack(indicators)
        q,s,_ = np.linalg.svd(a,full_matrices=False)
        yield a,q[:,s>1e-10]


def audit(cls,o):
    X = np.array(o['source'])
    k,n = X.shape
    old = None
    arms = o['arms']
    paid = {}
    for mode,r in arms.items():
        mat = np.array([x['row'] for x in r['calls']])
        y = np.array([x['probe'][0] for x in r['calls']])
        w = np.array(r['program']['commands'])
        z = w@gelu(X).T
        law = z if mode=='sgd' else z/(1+z)
        assert np.max(abs(mat-law))<1e-10
        u = gelu(np.array(o['probe'])*(1. if mode=='sgd' else DECAY))
        assert np.max(abs(mat@u-y))<1e-9
        rank = int(np.linalg.matrix_rank(mat,tol=1e-10))
        err = float(norm(np.linalg.lstsq(mat,y,rcond=None)[0]-u)/norm(u)) if rank==k else None
        paid[mode] = dict(rank=rank,error=err,reads=len(mat),
                          reason=r['program'].get('reason','fixed'),
                          same=w.tolist()==arms['live']['program']['commands'])
    live = arms['live']['calls']
    spans,witnesses = [],[]
    for m,(a,q) in enumerate(spaces(X),1):
        spans.append(q.shape[1])
        eligible = [r for r in live if np.count_nonzero(r['command'])<=m]
        if eligible:
            ys = np.array([r['row'] for r in eligible])
            assert norm(ys-(ys@q)@q.T)<1e-9
        if old is not None and spans[-1]>spans[-2]:
            prev,b = old
            gap,index,contrast = 0.,None,None
            for i,r in enumerate(live):
                if np.count_nonzero(r['command'])!=m:
                    continue
                v = np.array(r['row'])
                h = v-b@(b.T@v)
                if norm(h)>gap:
                    gap,index,contrast = float(norm(h)),i,h
            info = dict(scope=m,contrast=gap,index=index,ok=False)
            if gap>1e-10:
                c = .25*contrast/max(abs(contrast))
                tags = inverse(np.column_stack([.75+c,.75-c]))/DECAY
                measured = Station(cls,X,tags)
                pair = measured.call(live[index]['command'])
                effect = abs(pair['probe'][0]-pair['probe'][1])
                z = gelu(DECAY*tags)
                blind = float(max(abs(prev.T@(z[:,0]-z[:,1]))))
                info.update(pair=pair,probe=tags.tolist(),blind=blind,effect=effect,
                            ok=effect>=1e-10 and blind<=1e-9)
            witnesses.append(info)
        old = a,q
        if q.shape[1]==k:
            break
    assert spans[-1]==k
    return dict(seed=o['seed'],k=k,n=n,arms=paid,spans=spans,witnesses=witnesses)


def main(mode):
    import base64,json
    assert __debug__ and mode in ('learn','run','check','grade')
    start,wall = process_time(),monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(89100)
    assert digest((ROOT/'ALDER_THEORY.md').read_bytes())==PLAN
    assert digest((ROOT/'alder.py').read_bytes())=='561c58454baa6d32586dfec576b232da3bcf22374c1dbf5dc4b9eecb8741b82e'
    cls = native()
    if mode in ('learn','check'):
        d = discovery(cls)
        raw = envelope(KIND,d,[transition({},d,'learn',0)],'before transfer')
        seal('alder.holo',raw,mode=='learn')
        print(d['fit'],flush=True)
        if mode=='learn':
            return
    else:
        raw = (ROOT/'alder.holo').read_bytes()
    prior = open_record(raw,digest(raw),KIND)
    rule = prior['fit']['live']['rule']
    path = ROOT/'alder_calls.jsonl'
    if mode=='grade':
        assert digest(path.read_bytes())=='5c94de0c5cb40d011a0a7c6186ce36f33d87ee7fc6c512a950a86ca252c16c62'
    with path.open('xb' if mode=='run' else 'rb') as fp:
        for case in (() if mode=='grade' else banks()):
            assert process_time()-start<600
            obs = acquire(cls,rule,*case)
            data = pack(obs)
            line = pack(dict(seed=case[0],sha=digest(data),
                             data=base64.b64encode(zlib.compress(data)).decode('ascii')))+b'\n'
            if mode=='run':
                assert fp.write(line)==len(line)
                fp.flush()
            else:
                assert fp.readline()==line
            print(case[0],'sealed',flush=True)
        if mode=='check':
            assert not fp.read()
    results = []
    for row in path.read_bytes().splitlines():
        entry = json.loads(row)
        data = zlib.decompress(base64.b64decode(entry['data']))
        assert digest(data)==entry['sha']
        a = audit(cls,json.loads(data))
        results.append(a)
        print(a['seed'],a['spans'],[r['rank'] for r in a['arms'].values()],
              a['arms']['live'],a['arms']['open']['same'],
              [r['ok'] for r in a['witnesses']],flush=True)
    out = dict(holo=digest(raw),journal=digest(path.read_bytes()),results=results)
    seal('alder_test.json',pack(out)+b'\n',mode in ('run','grade'))
    print('cpu',process_time()-start,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)
    assert process_time()-start<600


if __name__=='__main__':
    main(sys.argv[1])
