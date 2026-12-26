"""Shared parameter inference from paid forward pairs. No judge or original tape access.

FRAME: readout
OFF-FRAME: one paid return per loan on a shared reversible sender
CARRIER: catalytic_tape
REPRO: bash weft.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned inverse into the next experiment across loans
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software with a forward service and local weight updates only
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
import torch

import afterimage_lab as cap
import recoup_lab as tape
from recoup_bank import check, random_parameters

ROOT = np.sqrt(3.)
ALL = ('adaptive','canonical','frozen','blind','uncertain','easy','fixed','passive',
       'ridge','ridge_fixed','always','no_crossing','shuffle')
KNOCK = ('fixed','blind','passive','shuffle','frozen','no_crossing')


def zero(c):
    return np.zeros(len(cap.radius(c)),dtype='<i2')


def model(c,packet):
    check(packet.dtype==np.dtype('<i2') and packet.shape==zero(c).shape
          and np.all(packet>=-32767),'packet bounds')
    delta = cap.radius(c)*(packet.astype(float)/32767.)
    m = cap.move(c,delta)
    check(all(torch.equal(p.float(),q.float()) for p,q in
              zip(m.parameters(),c.parameters(),strict=True)),'projection')
    return m


def subset(u,idx):
    return tuple(h[idx] for h in u)


@torch.enable_grad()
def slopes(c,h,src,shear,col):
    # Repeat only the observed local sites. Derivatives stop at the integer state.
    saved = []
    def hook(mod,args,out):
        saved.append((args[0],out))
    handlers = [c.shear_net[k].register_forward_hook(hook) for k in (0,2)]
    try:
        blocks = torch.stack(c.shear_blocks(h),dim=1)
    finally:
        for handle in handlers:
            handle.remove()
    idx = torch.arange(len(h))
    z = (src*blocks[idx,shear,:,col]).sum(1)
    first,(hidden,end) = saved
    params = random_parameters(c)
    g1,g2,*ref = torch.autograd.grad(z.sum(),[first[1],end,*params])
    g = torch.cat([(g1[:,:,None]*h[:,None,:]).flatten(1),g1,
                   (g2[:,:,None]*hidden.detach()[:,None,:]).flatten(1)],dim=1)
    torch.testing.assert_close(g.sum(0),torch.cat([v.flatten() for v in ref]),
                               atol=2.e-5,rtol=2.e-9)
    return g.numpy()*(cap.radius(c)/ROOT)


@dataclass
class Sites:
    n: int
    i: np.ndarray
    g: np.ndarray
    t: np.ndarray
    labels: np.ndarray
    agree: np.ndarray

    def data(self,stop):
        use = (self.i<stop)&(self.labels!=0)
        return self.g[use],self.t[use],self.labels[use]

    def counts(self):
        return dict(pairs=self.n,canonical_matches=int(self.agree.sum()),
                    sites=len(self.i),cross=int((self.labels>0).sum()),
                    stay=int((self.labels<0).sum()))


@torch.no_grad()
def sites(c,u,q,y=None):
    n,d = len(q),c.d_half
    ops = tape.coefficients(c,u)
    x = [a.clone()*65536. for a in q.chunk(2,dim=1)]
    pre,states,inputs = [],[],[]
    for j,op in enumerate(ops):
        src,dst = j%2,1-j%2
        inputs.append(x[src])
        v = torch.bmm(x[src][:,None],op).squeeze(1)
        x[dst] = x[dst]+v.round()
        pre.append(v)
        states.append(torch.cat(x,1))
    assert torch.equal(states[-1]/65536.,tape.native(c,u,q))
    crossed = np.zeros((n,len(ops),d),dtype=np.int8)
    agree = np.zeros(n,dtype=bool)
    if y is not None:
        agree = torch.eq(states[-1],y*65536.).all(1).numpy()
        rev = [a.clone()*65536. for a in y.chunk(2,dim=1)]
        for j in reversed(range(len(ops))):
            delta = torch.cat(rev,1)-states[j]
            valid = delta.abs().sum(1)==1
            src,dst = j%2,1-j%2
            crossed[valid.numpy(),j] = delta.chunk(2,dim=1)[dst][valid].numpy()
            rev[dst] = rev[dst]-torch.bmm(rev[src][:,None],ops[j]).squeeze(1).round()
    residue = torch.cat(pre,1).numpy()
    residue -= np.rint(residue)
    margin = .5-np.abs(residue)
    k = np.argsort(margin,axis=1,kind='stable')[:,:8].reshape(-1)
    i = np.arange(n).repeat(8)
    j,col = np.divmod(k,d)
    h = torch.stack(u,1)[i,j//4]
    src = torch.stack(inputs,1)[i,j]
    g = slopes(c,h,src,j%4,col)
    sign = np.where(residue[i,k]>=0,1,-1)
    norm = np.linalg.norm(g,axis=1)
    assert np.isfinite(norm).all()
    keep = (norm>0)&(margin[i,k]<=2.5*norm)
    t = margin[i,k][keep]/norm[keep]
    g = g[keep]*(sign[keep]/norm[keep])[:,None]
    possible = (crossed[i,j,col]==sign)[keep]
    i,k = i[keep],k[keep]
    labels = -agree[i].astype(np.int8)
    ids = np.flatnonzero(possible&~agree[i])
    if len(ids):
        ordered = ids[np.lexsort((k[ids],t[ids],i[ids]))]
        labels[ordered[np.r_[True,np.diff(i[ordered])!=0]]] = 1
    return Sites(n,i,g,t,labels,agree)


def shuffle(t,y):
    z = y.copy()
    order = np.argsort(t,kind='stable')
    for start in range(0,len(order),32):
        ids = order[start:start+32]
        z[ids] = np.roll(y[ids],len(ids)//2)
    return z


def fit(batches,arm):
    g,t,y = (np.concatenate(parts) for parts in zip(*batches,strict=True))
    if arm=='no_crossing':
        g,t,y = g[y<0],t[y<0],y[y<0]
    if arm=='shuffle':
        y = shuffle(t,y)
    d = g.shape[1]
    if not len(t):
        m = np.zeros(d)
    elif arm.startswith('ridge'):
        rhs = y*np.exp(-.5*t*t)/np.sqrt(2.*np.pi)/ndtr(-y*t)
        m = np.linalg.solve(np.eye(d)+g.T@g,g.T@rhs)
    else:
        def objective(w):
            a = y*(g@w-t)*4.
            logp = log_ndtr(a)
            loss = .5*(w@w)-logp.sum()
            mills = np.exp(-.5*a*a-logp)/np.sqrt(2.*np.pi)
            return loss,w-g.T@(4.*y*mills)
        sol = minimize(objective,np.zeros(d),method='L-BFGS-B',jac=True,
                       bounds=[(-ROOT,ROOT)]*d,options=dict(maxiter=20))
        check(sol.nit<=20 and sol.status in (0,1),'probit termination')
        m = sol.x
    check(np.isfinite(m).all(),'invalid edit')
    return np.rint(32767*np.clip(m/ROOT,-1,1)).astype('<i2')


@torch.no_grad()
def update(arm,c,old,history,data,u,q,y):
    stop = data.n*3//4
    rec = dict(evidence=data.counts(),fits=0,accepted=False)
    if arm=='canonical' or (arm=='frozen' and history):
        return old,rec
    trial = fit(history+[data.data(stop)],arm)
    h = subset(u,slice(stop,None))
    def score(packet):
        pred = tape.native(model(c,packet),h,q[stop:])
        return int((pred==y[stop:]).all(1).sum())
    a,b = score(old),score(trial)
    accept = arm=='always' or b>a
    rec.update(fits=1+int(accept),accepted=accept,before=a,trial=b)
    return (fit(history+[data.data(data.n)],arm) if accept else old),rec


def rank(pool,packet,arm):
    if arm in ('canonical','fixed','ridge_fixed'):
        return np.arange(256)
    m = ROOT*(packet.astype(float)/32767.)
    if arm=='blind':
        m.fill(0)
    g,i,t = pool.g,pool.i,pool.t
    p = ndtr(g@m-t)
    v = p*(1-p)
    score = np.bincount(i,v,minlength=pool.n)
    if arm=='easy':
        score *= -1
    elif arm!='uncertain':
        # Sum all overlaps once via a second moment, then remove the entire own row.
        moment = g.T@(v[:,None]*g)
        whole = ((g@moment)*g).sum(1)
        own = np.zeros(len(i))
        for group in np.split(np.arange(len(i)),np.flatnonzero(np.diff(i))+1):
            own[group] = ((g[group]@g[group].T)**2)@v[group]
        net = whole-own
        for j in range(min(len(i),12)):
            direct = (v*(i!=i[j]))@((g@g[j])**2)
            assert np.isclose(net[j],direct,atol=1e-10,rtol=1e-10)
        score = np.bincount(i,v*np.maximum(0.,net),minlength=pool.n)
    check(np.isfinite(score).all(),'ranking')
    return np.argsort(-score,kind='stable')[:256]
