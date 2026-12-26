"""Learn an executable allocation rule from paid virtual inverse problems.

FRAME: readout
OFF-FRAME: reallocate paid returns after a reversible sender update
CARRIER: catalytic_tape
REPRO: bash rebid.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a reply archive to invent and transfer a choice of experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline development and fresh native CPU weight corrections, no installed changes
"""
from itertools import combinations_with_replacement

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,ndtr,log_ndtr
import torch

import weft as wt
from recoup_bank import check
from weft import cap,tape

PROGRAMS = ('expand','linear','success','shuffle')
CAUSAL = ('linear','success','shuffle','rotate','rollback')
ALL = PROGRAMS+('unopened','oldest','signed','margin','gaussian','conditional','rotate','rollback')
NAMES = ('retry','after-first','diff01','diff02','diff12',
         't0','risk0','count0','t1','risk1','count1','t2','risk2','count2')
SIZE = 512


def standard(x):
    mu,scale = x.mean(axis=0),np.maximum(x.std(axis=0),.001)
    return np.clip((x-mu)/scale,-5,5),mu,scale


def solve(x,y):
    def objective(p):
        score = x@p[:-1]+p[-1]
        delta = expit(score)-y
        loss = np.logaddexp(0.,score).sum()-score@y+.5*(p[:-1]@p[:-1])
        return loss,np.r_[x.T@delta+p[:-1],delta.sum()]
    sol = minimize(objective,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',
                   options={'maxiter':80})
    check(sol.nit<=80 and sol.status in (0,1) and np.isfinite(sol.x).all(),'fit failure')
    return sol.x


def pack(pairs,mu,std,coef):
    head = bytes([len(pairs)]+[k for pair in pairs for k in pair])
    data = head+np.r_[mu,std,coef].astype('<f8').tobytes()
    check(len(data)<=SIZE,'policy too large')
    return data.ljust(SIZE,b'\0')


def unpack(raw):
    levels = raw[0]
    d = len(NAMES)+levels
    check(len(raw)==SIZE and levels<=4,'program bounds')
    pairs = [tuple(raw[1+2*j:3+2*j]) for j in range(levels)]
    end = 1+levels*2+8*(3*d+1)
    words = np.frombuffer(raw[1+levels*2:end],'<f8')
    check(np.isfinite(words).all() and (words[d:2*d]>0).all() and not any(raw[end:]),'encoding')
    check(all(i<=j<len(NAMES)+k for k,(i,j) in enumerate(pairs)),'cycle')
    return pairs,words[:d],words[d:2*d],words[2*d:]


def bid(raw,features):
    pairs,mu,std,coef = unpack(raw)
    cols = list(features.T)
    for j in range(len(mu)):
        if j>=len(NAMES):
            left,right = pairs[j-len(NAMES)]
            cols.append(cols[left]*cols[right])
        cols[j] = np.clip((cols[j]-mu[j])/std[j],-5,5)
    out = np.column_stack(cols)@coef[:-1]+coef[-1]
    assert np.isfinite(out).all()
    return out


def invent(x,y):
    matrix,mu,std = standard(x)
    pairs,history,versions = [],[],[]
    for step in range(5):
        coef = solve(matrix,y)
        raw = pack(pairs,mu,std,coef)
        scores = bid(raw,x)
        np.testing.assert_allclose(scores,matrix@coef[:-1]+coef[-1],rtol=1.e-10,atol=1.e-10)
        versions.append(raw)
        residual = y-expit(scores)
        log = dict(depth=step,loss=float(np.logaddexp(0.,scores).sum()-scores@y),considered=0)
        history.append(log)
        if step==4:
            break
        best = None
        for pair in combinations_with_replacement(range(matrix.shape[1]),2):
            if pair in pairs:
                continue
            v,m,s = standard(matrix[:,pair[0]]*matrix[:,pair[1]])
            merit = abs(residual@v)/np.sqrt(1.+v@v)
            log['considered'] += 1
            if best is None or merit>best[0]:
                best = merit,pair,v,m,s
        merit,pair,v,m,s = best
        log.update(pair=list(pair),merit=float(merit))
        pairs.append(pair)
        matrix = np.column_stack((matrix,v))
        mu,std = np.r_[mu,m],np.r_[std,s]
    return versions,history


@torch.no_grad()
def table(models,u,x,role):
    # role 0 and 1 identify the previous model. -1 denotes a new goal.
    q = [cap.restore(m,u,x) for m in models]
    n = len(x)
    fields = [role>=0,role==1]
    for i,j in ((0,1),(0,2),(1,2)):
        fields.append(np.log1p(np.abs(tape.tape(q[i]-q[j])).sum(1)))
    logold = np.zeros(n)
    for k,m in enumerate(models):
        site = wt.sites(m,u,q[k])
        idx,t = site.i,site.t
        near = np.full(n,2.5)
        np.minimum.at(near,idx,t)
        fields.extend([near,np.bincount(idx,ndtr(-t),minlength=n),np.bincount(idx,minlength=n)])
        if k==2:
            prob = np.exp(np.bincount(idx,log_ndtr(t),minlength=n))
        else:
            shift = wt.ROOT*(cap.vector(models[2])-cap.vector(m))/cap.radius(m)
            val = np.bincount(idx,log_ndtr(t-site.g@shift),minlength=n)
            logold[role==k] = val[role==k]
    cond = prob.copy()
    had = role>=0
    cond[had] /= np.maximum(-np.expm1(logold[had]),1.e-9)
    same = ((role==0)&equal(q[0],q[2]))|((role==1)&equal(q[1],q[2]))
    raw = np.column_stack(fields)
    assert raw.shape==(n,14) and np.isfinite(raw).all()
    return q,raw,dict(margin=raw[:,11],gaussian=prob,conditional=cond),same


def equal(a,b):
    return (a==b).all(1).numpy()


def practice(models,u,reply,question,success):
    role = np.repeat([0,1,-1],[204,103,717])
    q,x,_,same = table(models,u,reply,role)
    solved = ((role==0)&equal(q[0],question))|((role==1)&equal(q[1],question))
    use = ~(solved|same)
    y = equal(q[2],question)[use].astype(float)
    rotated = y.copy()
    for k in (0,1,-1):
        ids = np.flatnonzero(role[use]==k)
        rotated[ids] = np.roll(y[ids],len(ids)//2)
    return x[use],y,success[use],rotated


def choose(programs,features,analytic,eligible,role,signed_ok):
    new = np.flatnonzero(role<0)
    retries = eligible&(role>=0)
    active = np.flatnonzero(eligible)
    limit = len(new)
    def top(z,ids=active):
        return ids[np.lexsort((ids,-z[ids]))[:limit]]
    scores = {k:bid(v,features) for k,v in programs.items()}
    out = {k:top(v) for k,v in {**scores,**analytic}.items()}
    out['unopened'] = new
    out['oldest'] = np.r_[np.flatnonzero(retries),new][:limit]
    out['signed'] = np.r_[np.flatnonzero(signed_ok),new][:limit]
    out['rollback'] = out['expand'].copy()
    take = int(retries[out['expand']].sum())
    groups = []
    for subset,k in ((np.flatnonzero(retries),take),(new,limit-take)):
        rotated = np.roll(scores['expand'][subset],len(subset)//2)
        groups.append(subset[np.lexsort((subset,-rotated))[:k]])
    out['rotate'] = np.concatenate(groups)
    return {k:np.sort(out[k]) for k in ALL}
