"""Kauri receiver, direction language and counterfactual development search.

FRAME: readout
OFF-FRAME: active cross-encoder retrieval from reference similarities, 16 binary answers
CARRIER: catalytic_tape
REPRO: bash kauri.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compose experiments from communication failures across independent encoders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite candidates, no deployment or unconstrained communication claim
"""
from hashlib import sha256
from time import process_time
import numpy as np
from scipy.special import ndtr, softmax, entr

D = 128
N = 16
BUDGET = 96
I = np.eye(D)
H = I-1/D
MODES = ['raw','center','ridge','white']
LEAVES = ['best','next','mean','mass','pole','random','axis','prior']
UNARY = ['solve','white','sender','receiver','positive','sign','square','center','variance']
BINARY = ['add','sub','mul']
EPS = 1e-12


def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),EPS)


def power(m,p):
    s,u = np.linalg.eigh(m)
    return (u*(np.maximum(s,0)+.035)**p)@u.T


class Frame:
    """Only reference Grams and receiver gallery. Rows of x predict sender cosines."""
    def __init__(self,A,B,R,mode):
        self.A,self.B = A,B
        G,J = H@A@H,H@B@H
        L = power(G,-.5)
        self.mats = dict(solve=power(G,-1),white=L,sender=G,receiver=J)
        self.mu = A.mean(0)
        self.V = G+.08*I
        self.inv = np.linalg.inv(self.V)
        base = (R-B.mean(0))@H
        if mode=='raw':
            x = R
        else:
            if mode=='ridge':
                base = base@power(J,-1)@G
            if mode=='white':
                base = base@power(J,-.5)@power(G,.5)
            x = self.mu+base*np.sqrt(G.trace()/max(J.trace(),EPS))
        self.x = x
        self.f = x-x.mean(0)
        self.n = len(R)
        self.rnd = np.random.default_rng(92083).normal(size=(N,D))@H
        self.poles = np.linalg.svd(self.f,full_matrices=False)[2][:N]
        self.hashes = np.sign(self.poles@self.f.T)
        self.axes = I[np.argsort(-self.f.var(0))[:N]]
        self.sigma = .06

    def uncertainty(self,w):
        return self.sigma*np.sqrt(np.maximum((w*(w@self.V)).sum(-1),EPS))


def packet(w,b):
    out = np.column_stack((w,b)).astype(np.float32)
    assert np.isfinite(out).all()
    return out


def posterior_median(z,p):
    order = z.argsort(axis=1,kind='stable')
    mass = np.take_along_axis(p,order,axis=1).cumsum(axis=1)
    return np.take_along_axis(z,order,axis=1)[np.arange(len(z)),(mass>=.5).argmax(1)]


def alphabet(f,p,t,prev):
    ranks = (-p).argsort(axis=1,kind='stable')[:,:2]
    def fixed(row):
        return np.broadcast_to(row,(len(p),D))
    return dict(best=f.f[ranks[:,0]],next=f.f[ranks[:,1]],mean=p@f.f,
                mass=(p*f.hashes[t])@f.f,pole=fixed(f.poles[t]),
                random=fixed(f.rnd[t]),axis=fixed(f.axes[t]),prior=prev)


def apply(tree,env,f,p):
    if isinstance(tree,str):
        return env[tree]
    op,*parts = tree
    v = norm(apply(parts[0],env,f,p))
    if op in f.mats:
        return v@f.mats[op]
    if op=='positive':
        return abs(v)
    if op=='sign':
        return np.sign(v)
    if op=='square':
        return v*v
    if op=='center':
        return v@H
    if op=='variance':
        z = v@f.f.T
        return (p*(z-(p*z).sum(1,keepdims=True)))@f.f
    other = norm(apply(parts[1],env,f,p))
    if op=='add':
        return v+other
    if op=='sub':
        return v-other
    assert op=='mul'
    return v*other


def information(f,method):
    # Predict information on each reference axis or every pair contrast.
    if method=='contrast':
        i,j = np.triu_indices(D,1)
        w = (I[i]-I[j])/np.sqrt(2)
    else:
        w = I
    b = np.zeros(len(w)) if method.startswith("raw") else w@f.mu
    commands = packet(w,b)
    z = ndtr((f.x@w.T-b)/f.uncertainty(w))
    return commands,z,entr(z)+entr(1-z)


def project(w,basis,f,fallback):
    # Shared wrapper for generated programs. Decorrelate in the noise metric.
    u = norm(w)
    for old,dual in basis:
        u = u-(u*dual).sum(1,keepdims=True)*old
    u = np.where((np.linalg.norm(u,axis=1)<1e-7)[:,None],fallback,u)
    u = norm(u)
    factor = np.sqrt(np.maximum((u*(u@f.V)).sum(1,keepdims=True),EPS))
    basis.append((u/factor,(u@f.V)/factor))
    return u


def simple(method,p,f,t,env):
    if method in ('random','pole'):
        return env[method].copy()
    if method=='top':
        return (env['best']-env['next'])@f.inv
    if method=='variance':
        w = env['pole']
        for _ in range(6):
            z = w@f.f.T
            w = norm((p*(z-(p*z).sum(1,keepdims=True)))@f.f@f.inv)
        return w
    assert method in ('noise','fisher')
    order = (-p).argsort(axis=1,kind='stable')
    mass = np.take_along_axis(p,order,axis=1).cumsum(1)
    size = np.clip((mass<.5).sum(1)+1,1,f.n-1)
    group = order.argsort(1)<size[:,None]
    def bary(mask):
        weights = (p+EPS)*mask
        return (weights@f.x)/weights.sum(1,keepdims=True)
    a,b = bary(group),bary(~group)
    if method=='noise':
        return (a-b)@f.inv
    # Pooled within-group scatter with positive reference-noise shrinkage.
    w = p+EPS
    w /= w.sum(1,keepdims=True)
    means = np.where(group[:,:,None],a[:,None,:],b[:,None,:])
    centered = f.x[None,:,:]-means
    scatter = centered.transpose(0,2,1)@(centered*w[:,:,None])
    return np.linalg.solve(scatter+.0036*f.V,(a-b)[:,:,None])[:,:,0]


def ask(sender,cmd):
    w,b = cmd[:,:D].astype(float),cmd[:,D].astype(float)
    return (sender*w).sum(1)>b


def run(f,sensor,count,method,tree=None,freeze=False,ablate=None,states=None):
    # Sensor is the sole way to observe the message. Rows never interact
    # except in the explicit development-only shuffled-parent experiment.
    commands,answers,basis = [],[],[]
    log = np.zeros((count,f.n))
    prev = np.zeros((count,D))
    used = None
    if method in ('rawfixed','rawactive','axis','contrast'):
        pool,z,h = information(f,method)
        used = np.zeros((count,len(z.T)),bool)
    for t in range(N):
        p = softmax(log,axis=1) if not freeze else np.full_like(log,1/f.n)
        if states is not None:
            states.append((p,prev))
        if used is not None:
            weights = np.full_like(p,1/f.n) if method=='rawfixed' else p
            post = np.clip(weights@z,0,1)
            score = entr(post)+entr(1-post)-weights@h
            score[used] = -np.inf
            choice = score.argmax(1)
            used[np.arange(count),choice] = True
            cmd = pool[choice]
        else:
            env = alphabet(f,p,t,prev)
            if method=='tree':
                if ablate:
                    op,parent,how = ablate
                    atom = apply(parent,env,f,p)
                    env['parent'] = np.roll(atom,1,axis=0) if how=='shuffle' else np.zeros_like(atom)
                    w = apply(op,env,f,p)
                else:
                    w = apply(tree,env,f,p)
            else:
                w = simple(method,p,f,t,env)
            w = project(w,basis,f,env['random'])
            b = posterior_median(w@f.x.T,p)
            cmd = packet(w,b)
        prev = cmd[:,:D].astype(float)
        y = sensor(cmd)
        commands.append(cmd)
        answers.append(y)
        margin = (prev@f.x.T-cmd[:,D,None])/f.uncertainty(prev)[:,None]
        log += np.log(np.maximum(.005,ndtr(np.where(y[:,None],margin,-margin))))
    return log.argmax(1),np.stack(commands,axis=1),np.stack(answers,axis=1),log


def expand(tree,parent):
    if isinstance(tree,str):
        return parent if tree=='parent' else tree
    return [tree[0]]+[expand(x,parent) for x in tree[1:]]


def size(tree):
    return 1 if isinstance(tree,str) else 1+sum(map(size,tree[1:]))


def outcome(result,truth):
    pred,t,y,ll = result
    hit = pred==truth
    loss = np.logaddexp.reduce(ll,axis=1)-ll[np.arange(len(pred)),truth]
    return hit,float(loss.mean())


def proposals(rng,prefix,flat):
    # Grow an ordered expression. The random alternative can draw any
    # expansion of a parent from scratch, within the same node limit.
    def draw(seq):
        return seq[int(rng.integers(len(seq)))]
    def free(limit):
        if limit<=1 or rng.random()<.28:
            return draw(LEAVES)
        if limit<3 or rng.random()<.5:
            return [draw(UNARY),free(limit-1)]
        k = int(rng.integers(1,limit-1))
        return [draw(BINARY),free(k),free(limit-k-1)]
    if flat:
        return free(13)
    if prefix:
        room = 13-size(prefix)
        if room<2 or rng.random()<.45:
            return [draw(UNARY),'parent']
        arg = free(min(room-1,4))
        return [draw(BINARY),*(['parent',arg] if rng.integers(2) else [arg,'parent'])]
    return free(5)


def canonical(t):
    # Canonicalize complement per row. Equality here is only a veto.
    t = t.astype(float)
    index = abs(t).argmax(-1)
    lead = np.take_along_axis(t,index[...,None],axis=2)
    return sha256(np.rint(t/np.where(lead==0,1,lead)*1e6).astype('<i8').tobytes()).hexdigest()


def partition(t,s):
    a = t.reshape(-1,D+1).astype(float)
    bits = (a[:,:D]@s.T)>a[:,D,None]
    return sha256(np.packbits(bits^bits[:,:1]).tobytes()).hexdigest()


def train(trainset,validset,mode):
    # The construction error chooses which complete trial to run. Only
    # fully scored trials are proposals. Every trial has both splits.
    rng = np.random.default_rng(92084)
    ledger = []
    used = set()
    ranks = (0,-float('inf'))
    winner = None
    signatures = set()
    counts = 0

    def evaluate(tree,ablate=None):
        nonlocal counts
        out = []
        for f,s,truth in (trainset,validset):
            states = []
            result = run(f,lambda q:ask(s,q),len(s),'tree' if tree else 'rawactive',
                         tree,states=states,ablate=ablate)
            hit,loss = outcome(result,truth)
            counts += len(s)*N
            out.append((hit,loss,result,states))
        return out

    base = evaluate(None)
    current = base
    for step in range(BUDGET):
        failures = np.flatnonzero(~current[0][0])
        if not len(failures):
            break
        recent = ledger[winner]['exposed'] if winner is not None else []
        case = int(rng.choice(recent if recent else failures))
        wrong = int(current[0][2][0][case])
        f,s,truth = trainset
        correct = int(truth[case])
        time = int(rng.integers(N))
        p,prev = current[0][3][time]
        env = alphabet(f,p[case:case+1],time,prev[case:case+1])
        parent = ledger[winner]['tree'] if winner is not None else None
        if mode in ('single','flat') or size(parent or 'x')>=13 or rng.random()<.28:
            parent = None
        how = mode if parent and mode in ('delete','shuffle') else None
        if parent:
            src = (case-1)%len(p) if how=='shuffle' else case
            old = alphabet(f,p[src:src+1],time,prev[src:src+1])
            env['parent'] = np.zeros((1,D)) if how=='delete' else apply(parent,old,f,p[src:src+1])
        # Evolve from a failure. Prefer a mutation distinguishing the two
        # currently confused readings per predicted standard deviation.
        pool = []
        for _ in range(6):
            expr = proposals(rng,parent,mode=='flat')
            full = expand(expr,parent)
            vec = norm(apply(expr,env,f,p[case:case+1]))
            strength = float(abs((vec@(f.x[correct]-f.x[wrong]))[0])/f.uncertainty(vec)[0])
            pool.append([strength,expr,full])
        pool.sort(key=lambda r:-r[0])
        quality,expr,full = next((r for r in pool if str(r[2]) not in used),pool[0])
        used.add(str(full))
        trial = evaluate(full,(expr,parent,how) if how else None)
        (a,la,_,_), (b,lb,v,_) = trial
        fingerprints = [canonical(v[1]),partition(v[1],validset[1])]
        new = signatures.isdisjoint(fingerprints)
        fixed = np.flatnonzero(b & ~current[1][0]).tolist()
        lost = np.flatnonzero(~b & current[1][0]).tolist()
        rank = (int(b.sum()),int(a.sum()),-lb-la)
        choose = bool(new and fixed and len(fixed)>=len(lost) and
                      (winner is None or rank>ranks))
        item = dict(id=step,tree=full,mutation=expr,ancestor=winner if parent else None,
                    cause=[case,correct,wrong,time],prior=winner,
                    proxy=pool,complexity=size(full),kept=choose,correct=int(a.sum()),
                    exposed=np.flatnonzero(~a & current[0][0]).tolist(),
                    withheld=int(b.sum()),fixed=fixed,lost=lost,loss=[la,lb],
                    signature=fingerprints,cost=N*(len(a)+len(b)),nonduplicate=new)
        ledger.append(item)
        if choose:
            signatures.update(fingerprints)
            winner,current,ranks = step,trial,rank
    chain = []
    k = winner
    while k is not None:
        chain.append(k)
        k = ledger[k]['ancestor']
    return dict(winner=winner,chain=chain,ledger=ledger,offline_bits=counts,
                base=[int(x[0].sum()) for x in base])


def selected(search):
    return search['ledger'][search['winner']]['tree'] if search['chain'] else None
