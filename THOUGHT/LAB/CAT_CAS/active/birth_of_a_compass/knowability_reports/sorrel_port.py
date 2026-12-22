"""Isolated native projection port and matched alternate weights for Sorrel.

FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_sorrel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn which failure to turn into a new controllable direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic key edits at existing projections, no training or language performance claim
"""
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from numpy.linalg import norm
import torch

from audit_fulcrum import base, SOURCES, digest
from EIGEN_HOLO.eigen_buddy.core import attention as v1, attention_v2 as v2

PINS = {base:SOURCES[base],
        v1:'a606fbba789394ed8de24ca9a40cdbb58ae8b0575b2e2a07eb04ca1dfbd98c5f',
        v2:'a966ef53a4383fdc289e64a15f3ddcee17b404f63add54c163fe6345a3a3eb4e'}


def verify():
    for module,h in PINS.items():
        assert digest(Path(module.__file__).read_bytes())==h


def encode(seed,d,new):
    train,test,tokens = base.build_code_token_dataset(seed)
    ids = list(dict.fromkeys([x[-1] for x,_ in test+train]+list(tokens.values())))[:d//4]
    t = torch.tensor(ids).float().view(-1,1)
    if new:
        a = (t*0.61803398875*torch.linspace(0.7,5.3,d)+.27*torch.tensor(3.))*(2*torch.pi)
    else:
        g = torch.Generator().manual_seed(seed+50000)
        a = (t*(torch.randn(d,generator=g)*.73)+
             torch.sin(t*.017)*(torch.randn(d,generator=g)*1.19))*torch.pi
    return torch.complex(torch.cos(a),torch.sin(a)).to(torch.complex128)


class Port:
    def __init__(self,d,seed,new):
        torch.manual_seed(seed)
        model = v2.MultiHeadComplexAttentionV2(d,4) if new else v1.MultiHeadComplexAttention(d,4)
        self.m = m = model.double()
        self.d = d
        self.h = h = d//4
        z = encode(seed,d,new)
        self.q = torch.complex(m.qr(z.real)-m.qi(z.imag),m.qr(z.imag)+m.qi(z.real))
        self.q = self.q.reshape(h,4,h).transpose(0,1).contiguous()
        self.hash = self.stamp()
        self.calls = [0,0]

    def stamp(self):
        return digest(b''.join(p.detach().contiguous().numpy().tobytes()
                               for p in self.m.parameters()))

    def push(self,x):
        self.calls[0] += 1
        m,h = self.m,self.h
        a,b = torch.from_numpy(x).chunk(2)
        kr,ki = m.kr(a)-m.ki(b),m.kr(b)+m.ki(a)
        yr,_ = v1._hermitian_scores(self.q.real,self.q.imag,
                                    kr.view(4,1,h),ki.view(4,1,h),m.scale)
        return yr.reshape(-1).numpy()

    def pull(self,v):
        self.calls[1] += 1
        m,h = self.m,self.h
        q = (self.q*torch.from_numpy(v).view(4,h,1)).sum(1).reshape(-1)*m.scale
        a = q.real@m.kr.weight + q.imag@m.ki.weight
        b = q.imag@m.kr.weight - q.real@m.ki.weight
        return torch.cat((a,b)).numpy()

    def full(self):
        a = np.stack([self.pull(v) for v in np.eye(self.d)])
        assert norm(self.push(np.ones(2*self.d))-a.sum(axis=1))<1e-12
        return a

    @contextmanager
    def changed(self,b):
        m,h,d = self.m,self.h,self.d
        old = m.kr.weight.clone(),m.ki.weight.clone()
        try:
            rhs = (b[:,:d]-1j*b[:,d:]).reshape(4,h,d)/m.scale
            w = np.linalg.solve(self.q.numpy().conj(),rhs).reshape(d,d)
            m.kr.weight.copy_(torch.from_numpy(w.real))
            m.ki.weight.copy_(torch.from_numpy(w.imag))
            yield self
        finally:
            m.kr.weight.copy_(old[0])
            m.ki.weight.copy_(old[1])
            assert self.stamp()==self.hash
