"""Eigen Buddy fits terminal pair confusion on the controller's own continuations.

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_alloy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning to preserve distinctions during construction of a new probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
"""
from itertools import product
from fractions import Fraction
import torch
from torch import nn
import numpy as np

from audit_vantage import pack,digest
from alloy import ROOT, lessons
from EIGEN_HOLO.eigen_buddy.core.engine import NativeEigenCore


torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
KEYS = [(s,a) for s in product(range(3),repeat=7) for a in ROOT if s[a]==1]


def features(keys):
    z = np.zeros((len(keys),8,8),dtype=np.complex128)
    for i,(s,a) in enumerate(keys):
        for j,symbol in enumerate(s):
            z[i,j,symbol] = 1
            z[i,j,3 if j==a else 4] = 1j
            z[i,j,5] = 1
            z[i,j,6] = 1j*j/6
        z[i,7,7] = 1
    return torch.from_numpy(z)


class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = NativeEigenCore(d=8,heads=2,layers=1)
        self.readout = nn.Linear(16,1)
        self.double()

    def forward(self,x):
        z,_ = self.core(x)
        return self.readout(torch.view_as_real(z[:,-1]).reshape(len(z),16)).flatten()

    def export(self):
        return {k:v.detach().numpy().astype('<f8').tobytes().hex()
                for k,v in self.state_dict().items()}

    @classmethod
    def restore(cls,weights):
        net = cls().eval()
        state = net.state_dict()
        assert state.keys()==weights.keys()
        for k,v in state.items():
            blob = np.frombuffer(bytes.fromhex(weights[k]),dtype='<f8').copy()
            assert np.isfinite(blob).all()
            v.copy_(torch.from_numpy(blob).view(v.shape))
        assert net.export()==weights
        return net

    @torch.no_grad()
    def table(self):
        scores = self(features(KEYS)).sigmoid()
        assert torch.isfinite(scores).all()
        return dict(zip(KEYS,(scores*1_000_000).round().long().tolist(),strict=True))


def train(panels):
    torch.manual_seed(55001)
    gen = torch.Generator().manual_seed(55001)
    net = Observer()
    opt = torch.optim.Adam(net.parameters(),lr=.008)
    profile = None
    packet = dict(reset=net.export(), updates=[])
    for _ in range(3):
        rows,work = lessons(panels,profile)
        x = features([(s,a) for s,a,_,_ in rows])
        y = torch.tensor([v/n for _,_,v,n in rows],dtype=torch.float64)
        freq = torch.tensor([n for _,_,_,n in rows],dtype=torch.float64)
        losses = []
        for step in range(120):
            ids = torch.multinomial(freq,256,replacement=True,generator=gen)
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[ids]),y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            if step%30==0 or step==119:
                losses.append(float(loss.detach()).hex())
        weights = net.export()
        profile = Observer.restore(weights).table()
        info = dict(work=work,labels=rows,labels_sha=digest(pack(rows)),
                    losses=losses,weights=weights)
        packet['updates'].append(info)
        print('fit',work,len(rows),sum(r[2] for r in rows),sum(r[3] for r in rows),
              info['labels_sha'][:12],digest(pack(weights))[:12],flush=True)
    return packet


def policies(packet):
    out = {'reset':Observer.restore(packet['reset']).table()}
    for name,update in zip(('first','second','live'),packet['updates'],strict=True):
        assert digest(pack(update['labels']))==update['labels_sha']
        out[name] = Observer.restore(update['weights']).table()
    out['empirical'] = dict.fromkeys(KEYS,Fraction(1))
    for s,a,v,n in packet['updates'][-1]['labels']:
        out['empirical'][tuple(s),a] = Fraction(v+1,n+2)
    return out
