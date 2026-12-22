"""Make one piece of a learned query independently controllable.

FRAME: readout
OFF-FRAME: terminal signs on controlled Eigen Buddy adapter updates with changing optimizer schedules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_hickory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, convert a failed learned instrument into measurements of an unknown transition law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: scalar software control only, no language quality or deployment claim
"""
from itertools import product
import numpy as np
from beech import update

POOLS = ('recent','local','past','all','reverse','peak','prefix')
# Competing hypotheses. Include a finite-memory hypothesis before longer ones.
GRID = [.08,.16,.3,.44,.57,.68]
MIX = (1,2,3)
ROOTS = (-1,0,.5,1,2)


def layout(n,dev):
    return [(j,x) for j in range(1,n)
            for x in (GRID if dev else ([.08,.3,.68] if j==1 else [.08,.68]))]


def commands(n,slots,moving,ys,signs):
    rows = np.zeros((len(slots),n))
    for k,(j,x) in enumerate(slots):
        pair = [x,x]
        pair[moving] = ys[k]
        rows[k,[0,j]] = pair*signs
    return rows


def measure(rule,n,slots,moving,oracle):
    signs = np.sign(rule['word'])
    def ask(t):
        g = commands(n,slots,moving,np.exp2(t),signs)
        return np.array(oracle(g),dtype=int)
    k = len(slots)
    p,h = np.zeros(k),np.full(k,12.)
    low,high = ask(-h),ask(h)
    ok = low!=high
    for _ in range(40):
        answer = ask(p)
        larger = (answer==low)
        prog = rule['program']['first']
        # Vector selectors implement the same inherited register.
        left = update(prog,p,h,0)
        right = update(prog,p,h,1)
        p,h = [np.where(larger,r,l) for l,r in zip(left,right,strict=True)]
    return dict(moving=moving,slots=slots,y=np.exp2(p).tolist(),ok=ok.tolist())


def fit(r,p,q,sham=False):
    if not all(r['ok']):
        return None
    slots = np.array(r['slots'])
    j = slots[:,0].astype(int)-1
    x = slots[:,1]
    y = np.array(r['y'])
    if sham:
        for i in np.unique(j):
            y[j==i] = np.roll(y[j==i],1)
    z = (x/y)**p
    k = int(j.max())+1
    one = np.eye(k)[j]
    u = x**q
    M = np.column_stack([one,one*u[:,None],-u*z])
    sol,_,rank,_ = np.linalg.lstsq(M,z,rcond=None)
    C,e = sol[:k],sol[-1]
    D = C*e-sol[k:2*k]
    if rank!=2*k+1 or min(C)<=0 or e<=0 or min(D)<=0:
        return None
    err = float(np.max(abs((M@sol-z)/(1+e*u))))
    return dict(moving=r['moving'],p=p,q=q,error=err,
                C=[1.]+C.tolist(),D=[float(e)]+D.tolist())


def select(cuts,sham=False):
    scores = []
    for r in cuts:
        for p,q in product((1,-1,2,-2,3,-3,4,-4),range(1,5)):
            c = fit(r,p,q,sham)
            if c is not None:
                scores.append(c)
    return sorted(scores,key=lambda c:c['error'])


def expression(g,coord,program):
    a,b,c,d,f,kind = program
    x = np.abs(g)
    local = x**f*np.array(coord['D'])**d
    prefix = local.cumsum(axis=1)
    if kind=='local':
        h = local
    elif kind=='past':
        h = prefix-local
    elif kind=='prefix':
        h = prefix
    elif kind=='all':
        h = prefix[:,[-1]]
    elif kind=='reverse':
        h = local[:,::-1].cumsum(axis=1)[:,::-1]
    elif kind in ('recent','peak'):
        h = local.copy()
        last = np.zeros(len(g))
        for i in range(g.shape[1]):
            h[:,i] += last
            v = local[:,i]
            last = np.maximum(last,v) if kind=='peak' else np.where(v!=0,v,last)
    else:
        raise ValueError(kind)
    parts = -np.sign(g)*x**a*np.array(coord['C'])**b*(1+h)**c
    return parts.sum(axis=1),np.abs(parts).sum(axis=1)


def population(cuts,coord,rule):
    n = len(coord['C'])
    pairs = np.vstack([commands(n,r['slots'],r['moving'],r['y'],np.sign(rule['word']))
                       [np.array(r['ok'])] for r in cuts])
    keep = []
    for prog in product(MIX,ROOTS,(-1,-.5,.5,1),ROOTS,MIX,POOLS):
        val,scale = expression(pairs,coord,prog)
        if np.max(abs(val)/scale)<=1e-6:
            keep.append(list(prog))
    return keep


def discriminate(candidates,coord,oracle):
    rng = np.random.default_rng(89650)
    shape = (4096,len(coord['C']))
    tests = rng.normal(size=shape)*2**rng.uniform(-2,2,size=shape)
    active = list(range(len(candidates)))
    votes = [expression(tests,coord,p) for p in candidates]
    events = []
    while len(active)>1 and len(events)<16:
        raw = np.array([votes[i][0]/votes[i][1] for i in active])
        counts = (raw>0).sum(axis=0)
        balance = np.minimum(counts,len(active)-counts)
        for e in events:
            balance[e['index']] = 0
        if not balance.max():
            break
        worst = np.min(abs(raw),axis=0)
        best = int(np.argmax(np.where(balance==balance.max(),worst,-1)))
        y = int(oracle(tests[[best]])[0])
        active = [i for i in active if int(votes[i][0][best]>0)==y]
        events.append(dict(index=best,answer=y,word=tests[best].tolist(),
                           margin=float(worst[best]),remaining=active))
    return dict(events=events,survivors=active)


def discover(rule,cuts,ask):
    scores,shuffled = select(cuts),select(cuts,True)
    assert scores and scores[0]['error']<1e-6
    coord = scores[0]
    possible = population(cuts,coord,rule)
    history = discriminate(possible,coord,ask)
    return dict(scores=scores,shuffled=shuffled,candidates=possible,history=history)


def control(prefix,coord,prog):
    def residual(z):
        return expression(np.column_stack([prefix,z]),coord,prog)[0]
    lo,hi = np.full(len(prefix),-1e6),np.full(len(prefix),1e6)
    left,right = residual(lo)>=0,residual(hi)>=0
    feasible = left!=right
    for _ in range(80):
        m = (lo+hi)*.5
        jump = (residual(m)>=0)==left
        lo = np.where(jump,m,lo)
        hi = np.where(jump,hi,m)
    return dict(ok=feasible.tolist(),pulse=np.where(feasible,(lo+hi)*.5,0.).tolist())
