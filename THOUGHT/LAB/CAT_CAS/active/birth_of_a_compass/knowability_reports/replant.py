"""Find missing answers, grow a program on them, then rank executable proposals.

FRAME: readout
OFF-FRAME: recover interrupted native loans after two rejected forward challenges
CARRIER: catalytic_tape
REPRO: bash replant.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use counterfactual failures to expand the set of executable repairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU replay, forward service, bounded integer grammar, no hardware claim
"""
import numpy as np
from recoup_bank import check

K = 12
BASE = 8
LIMIT = 4
NAMES = ('z','r','C(Y)','C(V)','M(X)','M(Y)','M(V)','h')
LEARN = ('learned','primitive','deleted','omit','rotate','cold','rollback')
FIXED = ('branch','repeat','vote','closest','transport_y','transport_v','pooled')
ALL = LEARN+FIXED


def apply(raw,ops):
    regs = list(raw.transpose(1,0,2,3))
    for a,b,c in ops:
        check(0<=a<=b<len(regs) and 0<=c<len(regs),'program access')
        regs.append(regs[a]+regs[b]-regs[c])
    return np.stack(regs,axis=1)


def exact(tapes,truth):
    return (tapes==truth[:,None,None,:]).all(3)


def reach(tapes,truth):
    return exact(tapes,truth).any(2)


def induce(raw,truth):
    ops,log = [],[]
    while len(ops)<LIMIT:
        full = apply(raw,ops)
        missing = ~reach(full,truth).any(1)
        if not missing.any():
            break
        # Match displacements only on unsolved practice rows.
        regs = full[missing].transpose(1,0,2,3)
        target = truth[missing,None,:]
        best = (0,0)
        selected = None
        for a,x in enumerate(regs):
            delta = target-x
            for b in range(a,len(regs)):
                for c in range(len(regs)):
                    if a==c or b==c:
                        continue
                    hits = (delta==regs[b]-regs[c]).all(2)
                    score = int(hits.any(1).sum()),int(hits.sum())
                    if score>best:
                        selected,best = [a,b,c],score
        log.append(dict(missing=int(missing.sum()),op=selected,added=best[0],matches=best[1]))
        if selected is None:
            break
        ops.append(selected)
    return ops,log


def intervene(raw,key):
    x = raw.copy()
    if key in ('omit','rotate'):
        for j in (3,6):
            base = raw[:,1]
            x[:,j] = base+(np.roll(raw[:,j]-base,1,axis=0) if key=='rotate' else 0)
    if key=='cold':
        x[:,4:7] = raw[:,[0,2,3]]
    return x


def groups(x):
    n,m,d = x.shape
    keys = np.ascontiguousarray(x).view('V'+str(8*d)).reshape(n,m)
    return np.stack([np.unique(v,return_inverse=True)[1].ravel() for v in keys])


def eligible(x,raw):
    valid = (x!=raw[:,0,0,None,:]).any(2)&(x!=raw[:,1,0,None,:]).any(2)
    return valid|~valid.any(1,keepdims=True)


def mode(x,raw,distance=None):
    valid = eligible(x,raw)
    if distance is not None:
        valid &= distance==np.where(valid,distance,np.inf).min(1,keepdims=True)
    ids = groups(x)
    votes = ((ids[:,:,None]==ids[:,None,:])&valid[:,None,:]).sum(2)
    return x[np.arange(len(x)),np.where(valid,votes,-1).argmax(1)]


def analytic(raw,repeat):
    z,r,_,_,w,y,v,h = raw.transpose(1,0,2,3)
    yz,vr = z-y,r-v
    dist = np.abs(yz).sum(2)+np.abs(vr).sum(2)
    return dict(branch=h[:,0],repeat=repeat,vote=mode(w,raw),
                closest=mode(w,raw,dist),transport_y=mode(w+yz,raw),
                transport_v=mode(w+vr,raw),
                pooled=mode(np.concatenate([w,w+yz,w+vr],1),raw))


def ranks(col):
    order = np.argsort(-col,axis=1,kind='stable')
    return 1.-np.argsort(order,axis=1)/(col.shape[1]-1)


class Table:
    def __init__(self,raw,ops):
        n,_,k,d = raw.shape
        t = BASE+len(ops)
        x = apply(raw,ops).reshape(n,t*k,d)
        self.x = x
        self.valid = eligible(x,raw)
        ids = groups(x)
        same = (ids[:,:,None]==ids[:,None,:]).reshape(n,t*k,t,k)
        total = same.sum((2,3))
        distinct = same.any(3).sum(2)
        within = same[:,np.arange(t*k),np.arange(t*k)//k,:].sum(2)
        errors = [np.tile(np.abs(raw[:,j]-raw[:,i]).sum(2),(1,t)) for i,j in [(0,5),(1,6)]]
        distances = [np.abs(x-raw[:,i,0,None,:]).sum(2) for i in (0,1)]
        features = [np.log1p(a) for a in (total,within,distinct,*errors,*distances)]
        flags = np.eye(BASE+LIMIT)[np.arange(t*k)//k]
        self.data = np.concatenate([np.broadcast_to(flags,(n,*flags.shape)),
                                    np.stack(features,2)],2)
        self.order = np.stack([ranks(total),ranks(-errors[0]),ranks(-errors[1])],2)

    def pick(self,scores):
        check(scores.shape==self.valid.shape and np.isfinite(scores).all(),'scores')
        ix = np.where(self.valid,scores,-np.inf).argmax(1)
        return self.x[np.arange(len(ix)),ix],ix


def ridge(x,y):
    x = x.reshape(-1,x.shape[-1])
    t = y.ravel().astype(float)
    mx,my = x.mean(0),t.mean()
    z = x-mx
    w = np.linalg.solve(z.T@z+.001*np.eye(z.shape[1]),z.T@(t-my))
    return np.r_[w,my-mx@w].astype('<f4')
