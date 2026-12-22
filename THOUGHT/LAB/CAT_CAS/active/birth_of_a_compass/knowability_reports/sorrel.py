"""Recurrent steering program induction and fixed numerical controls.

FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_sorrel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn which failure to turn into a new controllable direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic key edits at existing projections, no training or language performance claim
"""
from itertools import product
import numpy as np
from numpy.linalg import norm
from scipy.optimize import minimize

CONTROLS = ('initial','least','gaussian','worst','dual','gram.25','gram.5','gram1','gram2','solve')
BATCH = ('basis','fixed','normal')
OPS = list(product(range(7),range(6),range(4)))


def unit(x):
    m = norm(x)
    return x/m if m>0 else np.zeros_like(x)


def simplex(g):
    # Same solver for every observed, estimated and full response.
    d = len(g)
    g = g / max(np.max(np.diag(g)),1e-24)
    ones = np.ones(d)
    sol = minimize(lambda p:(p@g@p,2*g@p),ones/d,jac=True,
                   constraints={'type':'eq','fun':lambda p:p.sum()-1,'jac':lambda p:ones},
                   bounds=[(0.,None)]*d,method='SLSQP',
                   options=dict(ftol=1e-13,maxiter=500))
    assert sol.success, sol.message
    p = np.maximum(sol.x,0)
    p /= p.sum()
    # Polish the active face, including degenerate hulls.
    for cutoff in (1e-6,1e-9,0.):
        ix = np.where(p>cutoff)[0]
        k = len(ix)
        mat = np.ones((k+1,k+1))
        mat[:k,:k] = g[np.ix_(ix,ix)]
        mat[k,k] = 0
        z = np.linalg.lstsq(mat,np.eye(k+1)[-1],rcond=1e-13)[0][:-1]
        if z.min() < -1e-9 or abs(z.sum()-1)>1e-8:
            continue
        v = np.zeros(d)
        v[ix] = np.maximum(0,z)
        v /= v.sum()
        if v@g@v-(g@v).min() < 1e-11:
            return v
    return p


def best(y):
    p = simplex(y@y.T)
    c = y.T@p
    x = unit(c)
    if (y@x).min()<0:
        x = np.zeros_like(x)
    return x,p,float(norm(c))


def independent(a,V):
    for _ in range(2):
        a = a-V@(V.T@a)
    return a


def least(V):
    return np.eye(len(V))[np.argmin((V**2).sum(axis=1))]


def request(raw,V):
    v = independent(raw,V)
    collapse = bool(norm(v)<1e-9)
    if collapse:
        v = independent(least(V),V)
    assert norm(v)>1e-10
    return unit(v),collapse


def rms(x):
    return x/max(float(np.sqrt(np.mean(x*x))),1e-12)


def program(code,y,v,s,p):
    args = [y[:,-1],v[:,-1],s,norm(y,axis=1),y.sum(axis=1),p,np.ones(len(y))]
    a = args[0]
    for src,op,fun in code:
        a,b = rms(a),rms(args[src])
        c = (a+b,a-b,b-a,a*b,np.minimum(a,b),np.maximum(a,b))[op]
        a = (c,np.maximum(0,c),abs(c),np.tanh(c))[fun]
    return a


def choose(mode,code,V,W,Y,score,p,rng):
    d = len(V)
    if mode=='live' or mode=='initial':
        raw = program(code if mode=='live' else [],Y,V,score,p)
    elif mode=='least':
        raw = least(V)
    elif mode=='gaussian':
        raw = rng.normal(size=d)
    elif mode=='worst':
        raw = np.eye(d)[np.argmin(score)]
    elif mode=='dual':
        raw = p
    else:
        c = np.sum(W*W)/W.shape[1]
        scale = 1. if mode=='solve' else float(mode[4:])
        g = Y@Y.T+c*scale*(np.eye(d)-V@V.T)
        raw = np.linalg.solve(g,np.ones(d)) if mode=='solve' else simplex(g)
    return request(raw,V)


def run(d,mode,code,pull,push,n):
    rng = np.random.default_rng(55)
    V = np.empty((d,0))
    W = np.empty((2*d,0))
    X,Y = W,V
    v,failed = request(np.ones(d),V)
    out = []
    current = np.zeros(2*d)
    score = np.zeros(d)
    for j in range(n):
        w = pull(v)
        x = unit(independent(w,X))
        assert norm(x)>.999999
        y = push(x)
        V,W = np.column_stack((V,v)),np.column_stack((W,w))
        X,Y = np.column_stack((X,x)),np.column_stack((Y,y))
        c,p,upper = best(Y)
        if (Y@c).min() > score.min():
            current,score = X@c,Y@c
        out.append(dict(v=v.tolist(),w=w.tolist(),x=x.tolist(),y=y.tolist(),
                        edit=current.tolist(),low=float(score.min()),high=upper,degenerate=failed))
        if j+1<n:
            v,failed = choose(mode,code,V,W,Y,score,p,rng)
    return out


def batch(d,mode,pull):
    rng = np.random.default_rng(55)
    V,W = np.empty((d,0)),np.empty((2*d,0))
    for j in range(14):
        if mode=='basis':
            v = np.eye(d)[j]
        else:
            raw = np.ones(d) if j==0 else (np.eye(d)[j-1] if mode=='fixed' else rng.normal(size=d))
            v,_ = request(raw,V)
        V,W = np.column_stack((V,v)),np.column_stack((W,pull(v)))
    command = W.sum(axis=1) if mode=='basis' else W[:,0]
    fallback = False
    if mode!='basis':
        # Optimize over the part of the probability simplex inside span V.
        g = W.T@W
        g /= np.trace(g)
        z = np.zeros(14)
        z[0] = 1/np.sqrt(d)
        sol = minimize(lambda a:(a@g@a,2*g@a),z,jac=True,method='SLSQP',
                       constraints=[dict(type='ineq',fun=lambda a:V@a,jac=lambda a:V),
                                    dict(type='eq',fun=lambda a:a[0]-z[0],jac=lambda a:np.eye(14)[0])],
                       options=dict(ftol=1e-13,maxiter=500))
        if sol.success and min(V@sol.x)>-1e-9 and sol.fun<z@g@z:
            command = W@sol.x
        else:
            fallback = not bool(sol.success)
    return dict(v=V.T.tolist(),w=W.T.tolist(),edit=unit(command).tolist(),fallback=fallback)


def train(maps,clock):
    ceilings = [best(a)[2] for a in maps]
    def fitness(code):
        clock()
        return sum(run(len(a),'live',code,lambda v:a.T@v,lambda x:a@x,6)[-1]['low']/top
                   for a,top in zip(maps,ceilings,strict=True))/len(maps)
    code = []
    val = fitness(code)
    log = []
    initial = val
    for _ in range(4):
        results = [fitness(code+[op]) for op in OPS]
        j = int(np.argmax(results))
        log.append(dict(values=results,selected=j))
        if results[j]<=val+1e-8:
            break
        code.append(OPS[j])
        val = results[j]
    return dict(initial=initial,final=val,code=[list(i) for i in code],log=log)
