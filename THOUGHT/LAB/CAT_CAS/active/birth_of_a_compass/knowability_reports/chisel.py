"""Exact observable tests and reversible local counterfactual instruments.

FRAME: readout
OFF-FRAME: certify a fresh return using three observed inverse constraints
CARRIER: catalytic_tape
REPRO: bash chisel.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn contradictory inverse measurements into executable test programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native CPU software, forward recontact and local instrument edits, no hardware claim
"""
from math import gcd
import numpy as np
from recoup_bank import check

ROUNDS,SLOTS = 3,12
ADAPT = ('learned','direct','rotate','static','linear','once','cold')
ALL = ADAPT+('initial','branch','wide')


def value(law,error):
    return sum(k*int(error[a])*(1 if b<0 else int(error[b])) for a,b,k in law['terms'])


def witness(errors,linear=False):
    """First exact separation of the origin in the requested feature order."""
    if (errors==0).all(axis=1).any():
        return None
    cols = errors.T.tolist()
    active = [i for i,v in enumerate(cols) if any(v)]
    indices = [(i,-1) for i in active]
    if not linear:
        indices += [(i,i) for i in active]+[(i,j) for i in active for j in active if i<j]
    pivots = {}
    for a,b in indices:
        f = cols[a] if b==-1 else [x*y for x,y in zip(cols[a],cols[b],strict=True)]
        row = [v-f[0] for v in f[1:]]+[f[0]]
        terms = {(a,b):1}
        for j in range(len(row)-1):
            if row[j]==0:
                continue
            if j not in pivots:
                pivots[j] = (row,terms)
                break
            v,d = pivots[j]
            l,r = v[j],row[j]
            row = [l*x-r*y for x,y in zip(row,v,strict=True)]
            terms = {t:l*terms.get(t,0)-r*d.get(t,0) for t in terms.keys()|d.keys()}
            g = gcd(*row,*terms.values()) or 1
            row = [x//g for x in row]
            terms = {t:x//g for t,x in terms.items() if x}
        else:
            if row[-1]:
                sign = 1 if row[-1]>0 else -1
                law = dict(k=abs(row[-1]),terms=[[i,j,k*sign] for (i,j),k in sorted(terms.items())])
                check(all(value(law,e)==law['k'] for e in errors),'false witness')
                check(value(law,[0]*len(cols))==0,'bad zero')
                return law
    return None


def run(mats,bias,points,forward=False,trace=False):
    # One inverse trajectory per endpoint, with a common matrix and bias schedule.
    n,l,d,_ = mats.shape
    x = points.copy()
    if trace:
        reads = np.empty((n,l,4,d))
        active = np.empty_like(reads)
    for j in (range(l) if forward else reversed(range(l))):
        src,dst = (x[:,:,d:],x[:,:,:d]) if j%2 else (x[:,:,:d],x[:,:,d:])
        before = np.einsum('nqi,nij->nqj',src,mats[:,j])+bias[:,j,None,:]
        if trace:
            reads[:,j] = before
            active[:,j] = src
        dst += (1 if forward else -1)*np.rint(before).astype(np.int64)
    check(np.abs(x).max()<2**45,'instrument range')
    return (x,reads,active) if trace else x


def explore(mats,bias,points,actions):
    # Evaluate every candidate on the same four endpoints and reverse it exactly.
    n,l,d,_ = mats.shape
    x = np.repeat(points[:,None],SLOTS,axis=1)
    ix,slot = np.indices((n,SLOTS))
    steps,columns = (actions[:,:,j].astype(int) for j in (0,1))
    def step(j,sign):
        src,dst = (x[:,:,:,d:],x[:,:,:,:d]) if j%2 else (x[:,:,:,:d],x[:,:,:,d:])
        z = np.einsum('nkqi,nij->nkqj',src,mats[:,j])+bias[:,None,j,None,:]
        ids = steps==j
        z[ix[ids],slot[ids],:,columns[ids]] += actions[ids,2][:,None]
        dst += sign*np.rint(z).astype(np.int64)
    for j in reversed(range(l)):
        step(j,-1)
    inv = x.copy()
    check(np.abs(inv).max()<2**45,'proposal range')
    for j in range(l):
        step(j,1)
    check((x==points[:,None]).all(),'modified inverse rollback')
    return inv


def proposals(mats,base,bias,points):
    """Get the next quantizer thresholds without submitting a real question."""
    n,_,l,d,_ = mats.shape
    _,reads,active = run(base,bias,points,trace=True)
    sigma = np.empty_like(active)
    for j in range(l):
        spread = mats[:,1:,j]-mats[:,0:1,j]
        predicted = np.einsum('nqi,nkij->nkqj',active[:,j],spread)
        sigma[:,j] = np.sqrt((predicted**2).mean(1))
    remainder = reads-np.rint(reads)
    # Axis order specifies tie order: shear, coordinate, sign, observed endpoint.
    gap = np.stack([.5+remainder,.5-remainder],axis=-1).transpose(0,1,3,4,2)
    scale = np.maximum(sigma.transpose(0,1,3,2)[:,:,:,None,:],1.e-12)
    valid = (bias==0)&(base!=0).any(axis=2)
    cost = np.where(valid[:,:,:,None,None]&(gap<1),gap/scale,np.inf)
    order = np.argsort(cost.reshape(n,-1),axis=1,kind='stable')
    result = np.empty((n,SLOTS,3))
    for i in range(n):
        used = set()
        for q in order[i]:
            q,b = divmod(int(q),4)
            q,sign = divmod(q,2)
            j,k = divmod(q,d)
            v = gap[i,j,k,sign]
            a = float(v[b])
            key = j,k,sign,a
            if key in used:
                continue
            check(np.isfinite(cost[i,j,k,sign,b]),'insufficient thresholds')
            higher = v[v>a]
            end = min(1.,float(higher.min()) if higher.size else 1.)
            delta = a+min(1.e-6,(end-a)/2)
            check(0<delta<1 and delta>a,'threshold')
            result[i,len(used)] = [j,k,delta if sign else -delta]
            used.add(key)
            if len(used)==SLOTS:
                break
    return result


def errors(inv,known):
    return (inv[:,:,1:]-known[:,None]).reshape(len(inv),inv.shape[1],-1)


def losses(e):
    return np.abs(e).sum(2)


def election(inv,known):
    loss = losses(errors(inv,known))
    fresh = ~(inv[:,:,0,None,:]==known[:,None,:,:]).all(3).any(2)
    return np.where(fresh|~fresh.any(1,keepdims=True),loss,np.inf).argmin(1)


def choose(choices,err,law,kind):
    v = np.abs(err).sum(1)
    plain = int(v.argmin())
    if law is None:
        return plain,dict(pick=plain,plain=plain,used=False,loss=int(v[plain]))
    raw = np.roll(err,1,axis=1) if kind=='rotate' else err
    values = [value(law,e) for e in raw]
    allowed = [k for k,x in enumerate(values) if abs(x)<law['k']]
    pick = min(allowed,key=lambda k:v[k]) if allowed else plain
    same = [k for k,x in enumerate(values) if x==law['k'] and choices[k,0]==choices[pick,0]]
    return pick,dict(pick=pick,plain=plain,used=bool(allowed),loss=int(v[pick]),after=values[pick],
                     same_cut=same,kernel=sum(x==law['k'] for x in values),
                     improved=len(allowed),law=law)


def grow(mats,points,known,initial,kind):
    n,_,l,d,_ = mats.shape
    row = np.arange(n)
    pool = initial[:,:1].copy() if kind=='cold' else initial.copy()
    parent = losses(errors(pool,known)).argmin(1)
    base = mats[row,parent]
    bias = np.zeros((n,l,d))
    logs = [[] for _ in range(n)]
    fixed = [None]*n
    done = np.zeros(n,dtype=bool)
    prior_size = pool.shape[1]
    for g in range(1 if kind=='once' else ROUNDS):
        e = errors(pool,known)
        done |= (losses(e)==0).any(1)
        use = row[~done]
        if len(use)==0:
            break
        options = proposals(mats[use],base[use],bias[use],points[use])
        guesses = explore(base[use],bias[use],points[use],options)
        errs = errors(guesses,known[use])
        # Inactive rows receive inert duplicates only, never extra experiments.
        child = pool[:,-1].copy()
        for u,i in enumerate(use):
            if kind=='direct':
                law = None
            elif kind=='static' and g:
                law = fixed[i]
            else:
                law = witness(e[i],linear=kind=='linear')
                fixed[i] = law
            k,log = choose(options[u],errs[u],law,kind)
            j,a,delta = options[u,k]
            j,a = int(j),int(a)
            check(bias[i,j,a]==0,'reused location')
            bias[i,j,a] = delta
            child[i] = guesses[u,k]
            log['edit'] = [j,a,delta]
            logs[i].append(log)
        pool = np.concatenate((pool,child[:,None]),axis=1)
    chosen = election(pool,known)
    result = pool[row,chosen,0]
    programs = []
    for i,k in enumerate(chosen):
        depth = max(0,int(k)-prior_size+1)
        root = int(parent[i]) if depth else int(k)
        check(depth<=len(logs[i]),'missing choice')
        programs.append(dict(root=root,parent=int(parent[i]),depth=depth,steps=logs[i]))
    return result,programs,pool
