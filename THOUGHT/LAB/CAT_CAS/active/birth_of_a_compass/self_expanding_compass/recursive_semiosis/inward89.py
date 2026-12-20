"""Reader 89. Intervene on the update, then replay with the update frozen.

FRAME: bridge
CONSTRUCTION INPUTS: public predictions and previous observations
VERIFICATION INPUTS: future labels and paired scores
CARRIER: catalytic_tape
REPRO: python3 -B inward89.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer a learner's own trust revision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic software, no hardware claim
"""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
import run88

HERE = Path(__file__).resolve().parent
GATE = run88.GATE
START = np.array([1.,0,0,0,0,0,0])
DISCOUNT = list(product([.5,.8,.95], [.5,1.,2.]))
BAYES = list(product([.03,.1,.2], [0.,.04,.15]))


def stream(seed, plane=False, stable=False):
    r = np.random.default_rng(seed)
    cost = [0,0]
    if plane:
        n = 32
        x = np.cos(r.uniform(0,2*np.pi,(96,1)) - np.arange(n)*2*np.pi/n) > 0
    else:
        n = 20
        order = r.permutation(n)
        trans = np.stack([np.roll(order,-1)[np.argsort(order)], r.permutation(n)])
        lit = r.permutation(n) < 4

        def read(w):
            cost[0] += n
            cost[1] += n*len(w)
            i = np.arange(n)
            for a in w:
                i = trans[int(a),i]
            return tuple(map(int,lit[i]))

        cols, _, closed = run88.learn(read,'split',None)
        assert closed
        sig, graph = run88.decode(cols)
        links = np.array([[sig.index(t) for t in graph[s]] for s in sig])
        i = np.broadcast_to(np.arange(n),(96,n))
        for a in r.integers(2,size=(8,96,1)):
            i = links[i,a]
        x = np.array([s[0] for s in sig])[i]
    j = r.integers(n)
    y = []
    for t in range(96):
        if t and not stable and r.random() < .06:
            j = r.integers(n)
        y.append(bool(x[t,j]) != (r.random() < .1))
    return x, y, cost


def batch(base, count, **kw):
    x,y,c = zip(*(stream(i,**kw) for i in range(base,base+count)))
    return np.array(x,float).transpose(1,0,2), np.array(y,float).T, np.sum(c,0).tolist()


def vote(s):
    w = np.exp(s-s.max(1,keepdims=True))
    return w/w.sum(1,keepdims=True)


def predict(x,y,b,grad=False):
    s = np.zeros_like(x[0])
    out = []
    if grad:
        ds = np.zeros(s.shape+(7,))
        g = np.zeros(7)
    for row,answer in zip(x,y):
        p = vote(s)
        f = (p*row).sum(1)
        out.append(f)
        m = 2.*(row == answer[:,None])-1
        t = np.tanh(s/3)
        u = (p*m).sum(1,keepdims=True)
        features = np.stack([m,t,m*t,u*m,u*t,u*m*t,t*t],2)
        if grad:
            dp = p[:,:,None]*(ds-(p[:,:,None]*ds).sum(1,keepdims=True))
            df = (row[:,:,None]*dp).sum(1)
            g += (2*(f-answer)[:,None]*df).sum(0)
            dt = ((1-t*t)/3)[:,:,None]*ds
            du = (m[:,:,None]*dp).sum(1,keepdims=True)
            dt_weight = b[1]+b[2]*m+b[4]*u+b[5]*m*u+2*b[6]*t
            du_weight = b[3]*m+b[4]*t+b[5]*m*t
            ds += features+dt_weight[:,:,None]*dt+du_weight[:,:,None]*du
            ds -= ds.mean(1,keepdims=True)
        s += (features*b).sum(2)
        s -= s.mean(1,keepdims=True)
    return g/y.size if grad else np.array(out)


def loss(f,y):
    return float(np.mean((f-y)**2))


def edit(x,y,sham):
    b = START.copy()
    first = None
    log = []
    for k in range(24):
        left = slice(32*k,32*k+16)
        right = slice(32*k+16,32*k+32)
        g = predict(x[:,left],y[:,left],b,True)
        if sham:
            g = np.roll(g,1)
        trial = b - .2*g/(max(np.linalg.norm(g),1e-15)*np.sqrt(k+1))
        old,new = [loss(predict(x[:,right],y[:,right],z),y[:,right]) for z in (b,trial)]
        log.append(dict(before=old,after=new,trial=trial.tolist(),accepted=new<old))
        if new < old:
            b = trial
            if first is None:
                first = b.copy()
    return dict(final=b.tolist(), first=(START if first is None else first).tolist(), log=log)


def discount(x,y,d,a):
    s = np.zeros_like(x[0])
    out = []
    for row,v in zip(x,y):
        out.append((vote(s)*row).sum(1))
        s = d*s+a*(2.*(row == v[:,None])-1)
    return np.array(out)


def bayes(x,y,grid):
    noise,hazard = np.array(grid).T[:,:,None,None]
    n = x.shape[2]
    w = np.full((len(grid),len(x[0]),n),1./(n*len(grid)))
    out = []
    for row,v in zip(x,y):
        q = noise+(1-2*noise)*row
        out.append((q*w).sum((0,2)))
        w *= np.where(v[None,:,None],q,1-q)
        w /= w.sum((0,2),keepdims=True)
        w = (1-hazard)*w+hazard*w.sum(2,keepdims=True)/n
    return np.array(out)


def derivative_check():
    r = np.random.default_rng(89)
    x = r.integers(2,size=(13,9,5)).astype(float)
    y = r.integers(2,size=(13,9)).astype(float)
    b = r.normal(size=7)*.3
    def val(z):
        return loss(predict(x,y,z),y)
    ref = [(val(b+d)-val(b-d))/2e-6 for d in np.eye(7)*1e-6]
    error = float(max(abs(predict(x,y,b,True)-ref)))
    assert error < 1e-6
    return error


def train():
    error = derivative_check()
    x,y,cost = batch(890000,768)
    return dict(gradient_error=error,setup=cost,real=edit(x,y,False),sham=edit(x,y,True),
                discount=[loss(discount(x,y,*z),y) for z in DISCOUNT],
                bayes=[loss(bayes(x,y,[z]),y) for z in BAYES])


def save(name,data):
    raw = json.dumps(data,indent=2,allow_nan=False)+'\n'
    if sys.argv[1]=='check':
        assert name.read_text()==raw, name
    else:
        with name.open('x') as f:
            f.write(raw)


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in (['record'],['check']):
        raise SystemExit('record or check, assertions required')
    policy = train()
    save(HERE/'policy89.json',policy)
    for k in ('real','sham'):
        print(k,sum(a['accepted'] for a in policy[k]['log']),policy[k]['final'])
    print('gradient error',policy['gradient_error'])
