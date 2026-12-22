"""Induce temporal filters and compose bilinear measurements of residuals.

FRAME: readout
OFF-FRAME: counterfactual prefix training snapshots on isolated Eigen Buddy V2 adapters
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_linden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a measuring program from partial predictions of actual weight changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: training telemetry in software, no deployed edits or language quality claim
"""
from itertools import product,combinations
import numpy as np
from numpy.linalg import norm
from banyan import eliminate

FILTERS = list(product((0,1,2),(0,1,-1)))
POWERS = (0,-1,1,-2,2)
SETS = [idx for k in range(3) for idx in combinations(range(5),k)]
ARMS = ('live','direct','right','bare','strip','random','persist','full','lowrank')
TINY = 1e-30


def filtered(seq,f):
    p,s = f
    t = len(seq)
    return t**p*seq[-1]-(s*(t-1)**p*seq[-2] if t>1 else 0)


def dictionary(V,Q,f):
    # V contains the present, Q stops before it.
    d = len(V[-1])
    zero = np.zeros((d,d),complex)
    prev = len(Q)>0
    return (filtered(V,f),filtered(V[:-1],f) if prev else zero,
            filtered(Q,f) if prev else zero,V[-1],V[-2] if prev else zero,
            Q[-1] if prev else zero)


def directions(source):
    bases = []
    for m in source:
        u,_,vh = np.linalg.svd(m)
        bases.extend((u,vh.conj().T))
    d = len(source[0])
    # Householder basis with constant first direction.
    h = np.eye(d)[0]-np.ones(d)/np.sqrt(d)
    bases.append(np.eye(d)-2*np.outer(h,h)/(h@h))
    return bases


def fit(traces,old):
    losses = []
    for f in FILTERS:
        errs = []
        for pair in traces:
            for series in pair:
                for t in range(2,len(series)+1):
                    s = np.linalg.svd(filtered(series[:t],f),compute_uv=False)
                    errs.append(float(s[1:]@s[1:]/max(s@s,TINY)))
        losses.append(sum(errs)/len(errs))
    f = FILTERS[int(np.argmin(losses))]
    samples = []
    for V,Q in traces:
        for t in range(1,len(V)+1):
            src = dictionary(V[:t],Q[:t-1],f)
            w = filtered(Q[:t],f)
            scale = max(norm(w),TINY)
            samples.append((t,src[0]/scale,w/scale,[u[:,0] for u in directions(src)]))
    scores = []
    best = float('inf')
    for a,b in product(range(13),repeat=2):
        design,truth = [],[]
        for t,u,w,axes in samples:
            if t>1:
                g = np.outer(axes[a],axes[b].conj())
                u,w = u-g*np.vdot(g,u),w-g*np.vdot(g,w)
            design.append(np.stack([(t**p*u).reshape(-1) for p in POWERS],axis=1))
            truth.append(w.reshape(-1))
        x,z = np.vstack(design),np.concatenate(truth)
        x,z = np.vstack((x.real,x.imag)),np.concatenate((z.real,z.imag))
        for subset in SETS:
            mat = x[:,list(subset)]
            c = np.linalg.lstsq(mat,z,rcond=None)[0] if subset else np.empty(0)
            loss = float(norm(z-mat@c)**2/len(samples)+1e-8*len(c))
            scores.append(loss)
            if loss<best:
                best = loss
                refit = eliminate(old,mat.T@mat,mat.T@z,False) if subset else c
                program = dict(filter=list(f),left=a,right=b,
                               terms=[[POWERS[j],float(v)] for j,v in zip(subset,refit,strict=True)],
                               discrepancy=float(norm(refit-c)),loss=loss)
    return dict(program=program,filters=losses,errors=scores)


def analytic():
    return dict(filter=[1,1],left=0,right=5,terms=[[-1,5/9]])


def gaussian(g,d,n):
    return g.normal(size=(d,n))+1j*g.normal(size=(d,n))


def basis(p,V,Q):
    # Either side may be drawn from either space. Channel count agrees.
    src = dictionary(V,Q,p['filter'])
    D = directions(src)
    return D[p['left']],D[p['right']]


def predict(p,V,Q):
    t = len(V)
    power,lag = p['filter']
    innovation = filtered(V,p['filter'])
    factor = sum(v*t**order for order,v in p['terms'])
    return (factor*innovation+(lag*(t-1)**power*Q[-1] if Q else 0))/t**power


def add(q,l,r,y):
    return q+l@(y-l.conj().T@q@r)@r.conj().T


def estimate(mode,program,V,Q,b,seed,measure):
    t,d = len(V),len(V[-1])
    g = np.random.default_rng(seed*100+t)
    h = np.random.default_rng(seed*100+t+100000000)
    eye = np.eye(d,dtype=complex)
    if mode=='persist':
        return (Q[-1] if Q else np.zeros_like(V[-1])),{}
    if mode=='full':
        return measure('matrix',eye,eye),{}
    if mode=='lowrank':
        k = min(b*t,d)
        l,r = [np.linalg.qr(gaussian(h,d,d))[0] for _ in range(2)]
        # Reuse the intersection. A column strip and the unmeasured
        # portion of the row strip determine a generic rank-k matrix.
        y = measure('column',eye,r[:,:k])
        z = l[:,:k].conj().T@y
        tail = measure('rest',l[:,:k],r[:,k:]) if k<d else np.empty((k,0))
        return y@np.linalg.pinv(z,rcond=1e-7)@np.hstack((z,tail))@r.conj().T,{}
    p = program if mode=='live' else analytic()
    base = predict(p,V,Q)
    l,r = basis(p,V,Q)
    if mode=='random':
        l,r = [np.linalg.qr(gaussian(h,d,d))[0] for _ in range(2)]
    L,R = l[:,:b],r[:,:b]
    out = base
    y = None
    info = dict(extended=False,dense=False)
    if t>1:
        y = measure('block',L,R)
        out = add(out,L,R,y)
    if mode=='strip':
        if t>1:
            out = add(out,L,r[:,b:],measure('strip',L,r[:,b:]))
        else:
            out = add(out,L,r,measure('strip',L,r))
        return out,info
    if mode=='bare':
        return out,info
    tests = []
    for j in range(2):
        a,c = [gaussian(g,d,1) for k in range(2)]
        a,c = a/norm(a),c/norm(c)
        tests.append((a,c,measure('check',a,c)))

    def error(z):
        return float(d*max(abs(val-a.conj().T@z@c).item()
                           for a,c,val in tests)/max(norm(z),TINY))
    info['first'] = error(out)
    if info['first']>.001:
        info['extended'] = True
        if t==1:
            y = measure('block',L,R)
            out = add(out,L,R,y)
        col = mode=='right'
        a,c = (l[:,b:],R) if col else (L,r[:,b:])
        out = add(out,a,c,measure('strip',a,c))
        info['second'] = error(out)
        if info['second']>.001:
            info['dense'] = True
            a,c = (l,r[:,b:]) if col else (l[:,b:],r)
            out = add(out,a,c,measure('rest',a,c))
    return out,info
