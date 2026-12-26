"""Generate calibration directions from native model errors and numerical sensitivities.

FRAME: readout
OFF-FRAME: match native forward predictions after a CatOS precision change
CARRIER: catalytic_tape
REPRO: bash resound.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn how to generate new calibration tapes from deployment errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical V4 software fidelity study, widened calibration range, no installed changes
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
import torch

import weft as wt
from weft import tape,cap
from recoup_bank import check,sha,random_parameters

R = 2**33
FIT,VAL = np.arange(64),np.arange(64,192)
SEARCH = ('learn','twice','freeze','rotate','erase','random','axes','posterior',
          'failure','residual','sequence','normal')
MATCH = (*SEARCH,'rollback','canonical')
ALL = (*MATCH,'lossless')
KNOCK = ('twice','freeze','rotate','erase','rollback')
TERMS = ('posterior','failure','success','residual')
UNIT = np.eye(4,dtype=int)


def pack(p):
    v = np.asarray(p,dtype='<i4')
    check(v.shape==(4,) and 1<=abs(v).sum()<=2,'expression length')
    return v.tobytes().ljust(512,b'\0')


def unpack(buf):
    p = np.frombuffer(buf,'<i4')[:4].astype(int)
    check(pack(p)==buf,'expression padding')
    return p


def continuous(c,h,n,t):
    # Keep the full input basis as a batch of trajectories per context.
    d = c.d_half
    b = [m.reshape(n,t,d,d) for m in c.shear_blocks(h)]
    x = list((torch.eye(2*d,dtype=h.dtype)*R).expand(n,-1,-1).chunk(2,2))
    for j in range(4*t):
        src = j%2
        x[1-src] = x[1-src]+torch.bmm(x[src],b[j%4][:,j//4])
    return torch.cat(x,2)


@torch.enable_grad()
def linearize(c,u):
    n,t,d = len(u[0]),len(u),2*c.d_half
    h = torch.stack(u,1).reshape(-1,3)
    records = []
    def remember(m,args,y):
        records.append((args[0],y))
    handles = [c.shear_net[k].register_forward_hook(remember) for k in (0,2)]
    try:
        base = continuous(c,h,n,t)
    finally:
        for hook in handles:
            hook.remove()
    first,(hidden,end) = records
    radius = cap.radius(c)/wt.ROOT
    jac = np.empty((n,d,d,len(radius)))
    for i in range(d):
        for j in range(d):
            a,b = torch.autograd.grad(base[:,i,j].sum(),(first[1],end),retain_graph=True)
            def sum_steps(v):
                return v.reshape(n,t,-1).sum(1)
            g = torch.cat([sum_steps(a[:,:,None]*h[:,None,:]),sum_steps(a),
                           sum_steps(b[:,:,None]*hidden.detach()[:,None,:])],1)
            if i==j==0:
                ref = torch.autograd.grad(base[:,0,0].sum(),random_parameters(c),retain_graph=True)
                torch.testing.assert_close(g.sum(0),torch.cat([z.ravel() for z in ref]),
                                           rtol=1.e-8,atol=.01)
            jac[:,i,j] = g.numpy()*radius
    check(np.isfinite(jac).all(),'derivatives')
    return base.detach().numpy(),jac


def kernel(g):
    return g@g.T+16.*np.eye(len(g))


def adjust(g,y):
    w = g.T@solve(kernel(g),y,assume_a='pos')
    check(np.isfinite(w).all(),'nonfinite fit')
    return np.rint(32767.*np.clip(w/wt.ROOT,-1.,1.)).astype('<i2')


def project(j,g):
    if not len(g):
        return j
    a = j.reshape(-1,j.shape[-1])
    return (a-(a@g.T)@solve(kernel(g),g,assume_a='pos')).reshape(j.shape)


def form(a,b):
    # Contract the output and latent dimensions, leaving input by input.
    x,y = [t.reshape(*t.shape[:2],-1) for t in (a,b)]
    m = x@y.transpose(0,2,1)
    return (m+m.transpose(0,2,1))*.5


def normalized(mat):
    scale = np.trace(mat,axis1=1,axis2=2).mean()
    return mat/scale if scale>0 else np.zeros_like(mat)


def optimize(mat):
    v = np.linalg.eigh(mat)[1][:,:,-1]
    v *= np.where(v[np.arange(len(v)),abs(v).argmax(1)]<0,-1.,1.)[:,None]
    s = np.where(v>=0,1,-1)
    return s,np.einsum('ni,nij,nj->n',s,mat,s)


def sequential(j,g,used):
    # Rank-one-block posterior downdates between questions, without replies.
    w = project(j,g).copy()
    score = form(w,j)
    ids,tapes = [],[]
    for _ in range(16):
        signs,q = optimize(score)
        q[[*used,*ids]] = -np.inf
        k = int(np.argmax(q))
        s = signs[k]
        ids.append(k)
        tapes.append(s*R)
        b = np.einsum('i,ijk->jk',s,j[k])
        a = np.einsum('i,ijk->jk',s,w[k])
        gain = solve(16.*np.eye(len(b))+b@a.T,a,assume_a='pos')
        z = w@b.T
        score -= form(z,j@gain.T)
        w -= z@gain
    return np.asarray(ids),np.asarray(tapes)


@dataclass
class State:
    p: np.ndarray
    value: int
    ids: list
    g: np.ndarray
    target: np.ndarray


class Design:
    def __init__(self,c,u,w,y,seed,limit,validate):
        self.c,self.u,self.w,self.y = c,u,w,y
        self.seed,self.limit = seed,limit
        self.base,self.j = linearize(c,u)
        self.width,self.params = self.j.shape[1],self.j.shape[-1]
        self.normal = self.measure(FIT,tape.tape(w))[1]
        self.original = self.errors(wt.zero(c))
        self.start = State(wt.zero(c),validate(c),[],np.empty((0,self.params)),np.empty(0))
        rng = np.random.default_rng(6000000+seed)
        self.order = rng.permutation(64)
        self.signs = rng.choice([-1,1],size=(64,self.width))
        self.initial = self.fields(self.start,'learn')

    def measure(self,ids,q):
        v = q.astype(float)/R
        return (np.einsum('ni,nij->nj',v,self.base[ids]),
                np.einsum('ni,nijk->njk',v,self.j[ids]))

    def errors(self,p):
        return tape.tape(self.y)-tape.tape(tape.native(wt.model(self.c,p),self.u,self.w))

    def fields(self,state,kind):
        if not state.ids and kind!='rotate' and hasattr(self,'initial'):
            return self.initial
        err = self.original if kind=='freeze' else self.errors(state.p)
        if kind=='rotate':
            err = np.roll(err,32,axis=0)
        w = project(self.j,state.g)
        bad = (err!=0).any(1)
        out = [normalized(form(w,self.j))]
        for mask in (bad,~bad):
            if mask.any():
                z = w@self.normal[mask].reshape(-1,self.params).T
                out.append(normalized(form(z,z)))
            else:
                out.append(np.zeros_like(out[0]))
        r = self.normal.reshape(-1,self.params).T@err.ravel()
        a = (w@r)[...,None]
        out.append(normalized(form(a,a)))
        result = np.stack(out)
        check(np.isfinite(result).all(),'form range')
        return result

    def ask(self,state,kind,law,fields=None):
        if kind=='sequence':
            return sequential(self.j,state.g,state.ids)
        if kind in ('axes','random'):
            offset = len(state.ids)
            ids = self.order[offset:offset+16]
            if kind=='random':
                return ids,self.signs[ids]*R
            return ids,R*np.eye(self.width,dtype=int)[np.arange(offset,offset+16)%self.width]
        if fields is None:
            fields = self.fields(state,kind)
        coef = UNIT[TERMS.index(kind)] if kind in TERMS else law
        signs,score = optimize(np.tensordot(coef,fields,axes=(0,0)))
        score[state.ids] = -np.inf
        ids = np.argsort(-score,kind='stable')[:16]
        if kind=='erase':
            signs = self.signs
        return ids,signs[ids]*(self.limit if kind=='normal' else R)

    def predict(self,state,ids,q):
        return tape.native(wt.model(self.c,state.p),wt.subset(self.u,ids),
                           torch.from_numpy(q).double()/65536.)

    def fit(self,state,ids,q,y):
        mu,g = self.measure(ids,q)
        rows = np.concatenate([state.g,g.reshape(-1,self.params)])
        values = np.r_[state.target,(tape.tape(y)-mu).ravel()]
        return rows,values,adjust(rows,values)

    def advance(self,state,ids,rows,values,p,validate):
        trial = validate(wt.model(self.c,p))
        if trial<=state.value:
            return state,trial
        return State(p,trial,state.ids+ids.tolist(),rows,values),trial
