"""Induce small arithmetic programs. Only x and y enter synthesis.

FRAME: readout
OFF-FRAME: prediction on real archived precision interventions, no installed changes
CARRIER: software_orbit
REPRO: bash register.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a common representation from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed experimental software models and inputs
"""
import base64
import ctypes as ct
import errno
import json
import os
import sys
import zlib
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

# Identical to 103's boundary and wire format. No old predictor import.
def confine():
    # Fresh interpreter, no inherited data handles. Only stdin/out/err stay open.
    assert sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__
    assert len(os.listdir('/proc/self/task'))==1
    lib = ct.CDLL('libseccomp.so.2')
    lib.seccomp_init.argtypes = [ct.c_uint32]
    lib.seccomp_init.restype = ct.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ct.c_char_p]
    lib.seccomp_rule_add.argtypes = [ct.c_void_p,ct.c_uint32,ct.c_int,ct.c_uint]
    lib.seccomp_load.argtypes = [ct.c_void_p]
    ctx = lib.seccomp_init(0x7fff0000)
    assert ctx
    for name in ('open openat openat2 creat open_by_handle_at socket socketpair connect bind listen '
                 'accept accept4 sendto sendmsg ptrace process_vm_readv process_vm_writev '
                 'clone clone3 fork vfork execve execveat io_uring_setup pidfd_getfd').split():
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        assert nr>=0 and lib.seccomp_rule_add(ctx,0x50000|errno.EPERM,nr,0)==0
    assert lib.seccomp_load(ctx)==0
    try:
        os.open(__file__,os.O_RDONLY)
    except PermissionError as exc:
        assert exc.errno==errno.EPERM
    else:
        raise RuntimeError('input boundary failed')


def encode(a):
    a = np.ascontiguousarray(a)
    return [a.dtype.str,list(a.shape),base64.b64encode(zlib.compress(a.tobytes(),1)).decode('ascii')]


def decode(buf):
    kind,shape,body = buf
    return np.frombuffer(zlib.decompress(base64.b64decode(body)),dtype=kind).reshape(shape)


def pack(y):
    assert y.shape[1]<63
    return (y.astype('int64')@(1<<np.arange(y.shape[1]))).tolist()



def fit(x, y, routes, charge, start, steps):
    """Compile positive/negative instructions jointly. Intercepts are free."""
    h, k = x.shape[1], len(routes)
    width = h*k
    def join(b, w):
        return np.concatenate((b, w.ravel(), (-w).ravel()))

    def split(p):
        return p[:-2*width], (p[-2*width:-width]-p[-width:]).reshape(h, k)

    if start is None:
        p = (y.sum(0)+.5)/(len(y)+1.)
        start = np.log(p/(1-p)), np.zeros((h,k))
    init = join(*start)
    np.maximum(init[-2*width:], 0., out=init[-2*width:])
    toll = charge.ravel()
    a = 2.*y-1.
    def value(p):
        b, w = split(p)
        s = (x @ (w @ routes) + b) * a
        f = -log_expit(s).sum() + toll @ (p[-2*width:-width]+p[-width:])
        r = -a*expit(-s)
        g = join(r.sum(0), (x.T @ r) @ routes.T)
        g[-2*width:] += np.tile(toll,2)
        return f, g

    opt = minimize(value, init, jac=True, method='L-BFGS-B',
                   bounds=[(None,None)]*y.shape[1]+[(0.,None)]*(2*width),
                   options={'maxiter':400,'ftol':1.e-8,'maxcor':7})
    assert np.isfinite(opt.fun) and np.isfinite(opt.x).all()
    steps.append([int(opt.status),int(opt.nit),int(opt.nfev),float(opt.fun)])
    return split(opt.x)


def factors(x, words):
    out = np.empty((len(x),len(words)), order='F')
    for j,t in enumerate(words):
        out[:,j] = x[:,t[0]]
        for key in t[1:]:
            out[:,j] *= x[:,key]
    return out


def grow(x, y, steps):
    words = [(i,) for i in range(x.shape[1])]
    lookup = set(words)
    routes = np.eye(y.shape[1])
    start = None
    trace = []
    for degree in (1,2,3):
        data = factors(x,words)
        fee = np.array([len(t) for t in words])[:,None]*np.ones(len(routes))
        b, w = fit(data,y,routes,fee,start,steps)
        if degree==3:
            break
        r = y-expit(data @ w+b)
        use = np.abs(w).sum(1)
        parents = sorted((i for i,t in enumerate(words) if len(t)==degree),
                         key=lambda i:-use[i])[:16]
        pool = {}
        for i in parents:
            # Multiplication by an already-used bit reduces to a previous degree.
            strength = np.max(np.abs(x.T @ (r*data[:,i,None])),axis=1)
            for j,v in enumerate(strength):
                term = tuple(sorted(set(words[i]) ^ {j}))
                if len(term)==degree+1 and term not in lookup:
                    pool[term] = float(v)
        extra = sorted(pool,key=lambda t:(-pool[t],t))[:32]
        if not extra:
            break
        trace.append([len(pool), [[t,pool[t]] for t in extra]])
        words.extend(extra)
        lookup.update(extra)
        start = b, np.pad(w,((0,len(extra)),(0,0)))
    return words, data, (b,w), trace


def extract(w):
    # Recurring uses of an instruction, up to reversing all its destinations.
    count = defaultdict(int)
    saved = defaultdict(float)
    for row in w:
        order = np.argsort(-np.abs(row),kind='stable')
        uses = [0]*len(row)
        for length,j in enumerate(order,1):
            if not row[j]:
                break
            uses[j] = 1 if row[j]*row[order[0]]>0 else -1
            if length>1:
                first = next(a for a in uses if a)
                dest = tuple(a*first for a in uses)
                count[dest] += 1
                saved[dest] += abs(row[j])*(length-length**(1/3))
    rank = sorted((k for k in count if count[k]>=2),key=lambda k:(-saved[k],k))[:w.shape[1]]
    return [(k,count[k],float(saved[k])) for k in rank]


def layouts(size, menu):
    eye = np.eye(size)
    shared = [t for t,n,s in menu]
    used = np.zeros(size,dtype=bool)
    reuse = []
    for t in shared:
        bits = np.array(t)!=0
        if not np.any(used & bits):
            reuse.append(t)
            used |= bits
    return dict(private=eye,
                overlap=np.vstack([eye,*shared]),
                rewrite=np.vstack([eye[~used],*reuse]))


def synthesize(x, y, choices=None):
    idx = np.flatnonzero(np.any(y!=y[:1],axis=0))
    result = dict(base=y[0].tolist(),idx=idx.tolist(),steps=[],programs={},validation={})
    if len(idx)==0:
        return result
    y = y[:,idx]
    steps = result['steps']
    words,data,root,trace = grow(x,y,steps)
    menu = extract(root[1])
    result.update(terms=words,proposals=menu,trace=trace)
    for name,routes in layouts(len(idx),menu).items():
        for unit in (1.,.25):
            tag = name+'_'+str(unit)
            if choices is not None and not any(c.startswith(tag+'_') for c in choices):
                continue
            fee = (unit*np.array([len(t) for t in words])[:,None]
                   * np.abs(routes).sum(1)**(1/3))
            if name=='private' and unit==1.:
                first = root
            else:
                first = fit(data,y,routes,fee,None,steps)
            for m in (0,1):
                key = tag+'_'+str(m)
                if choices is not None and key not in choices:
                    continue
                if m:
                    price = 1/np.sqrt(1+np.abs(first[1]).sum(1))
                    price /= np.median(price)
                    b,w = fit(data,y,routes,fee*price[:,None],first,steps)
                else:
                    b,w = first
                result['programs'][key] = dict(b=b.tolist(), emit=routes.astype(int).tolist(),
                                               weights=encode(w))
    return result


def evaluate(x, model, key, drop=False, inspect=False):
    ans = np.tile(model['base'],(len(x),1))
    active = []
    if model['idx']:
        part = model['programs'][key]
        routes = np.array(part['emit'])
        w = decode(part['weights'])
        registers = factors(x,model['terms']) @ w
        shared = np.abs(routes).sum(1)>1
        if drop:
            registers[:,shared] = 0.
        score = registers @ routes + part['b']
        ans[:,model['idx']] = score>0.
        if inspect:
            for j in np.flatnonzero(shared):
                if np.count_nonzero(w[:,j])<2 or np.ptp(registers[:,j])==0.:
                    continue
                alt = score-registers[:,j,None]*routes[j]
                changed = ((alt>0.)!=(score>0.)).any(0)
                if changed.sum()>=2:
                    active.append([model['idx'][i] for i in np.flatnonzero(changed)])
    return ans,active


def solve(x, y):
    n = len(x)//5
    trial = synthesize(x[n:], y[n:])
    metrics = {}
    for i,(key,rule) in enumerate(trial['programs'].items()):
        wrong = evaluate(x[:n],trial,key)[0]!=y[:n]
        metrics[key] = [int(wrong.any(1).sum()),int(wrong.sum()),
                        int(np.count_nonzero(decode(rule['weights']))),i]
    winner = min(metrics,key=metrics.get,default='private_1.0_0')
    solo = min((k for k in metrics if k.startswith('private')),key=metrics.get,
               default='private_1.0_0')
    model = synthesize(x,y,{winner,solo})
    check = evaluate(x,model,winner,inspect=True)[1]
    shuffled = synthesize(x,y[np.random.default_rng(104).permutation(len(x))],{winner})
    return dict(winner=winner,solo=solo,metrics=metrics,validation_steps=trial['steps'],
                model=model,shuffled=shuffled,active=check)


def forecast(x, fit):
    key = fit['winner']
    winner = fit['model']
    return dict(candidate=pack(evaluate(x,winner,key)[0]),
                private=pack(evaluate(x,winner,fit['solo'])[0]),
                delete=pack(evaluate(x,winner,key,drop=True)[0]),
                rotate=pack(evaluate(np.roll(x,x.shape[1]//2,axis=1),winner,key)[0]),
                sham=pack(evaluate(x,fit['shuffled'],key)[0]))


def main():
    # Resolve lazy imports before denying every file open.
    np.random.default_rng(104)
    expit(np.zeros(1))
    log_expit(np.zeros(1))
    zlib.decompress(zlib.compress(b'1'))
    minimize(lambda v:(v@v,2*v),np.ones(1),jac=True,bounds=[(0,None)],method='L-BFGS-B')
    confine()
    payload = json.loads(sys.stdin.buffer.read())
    if set(payload)=={'x','y'}:
        x = 2.*decode(payload['x'])-1.
        y = decode(payload['y']).astype(np.int64)
        assert np.all(x*x==1) and np.all((y==0)|(y==1))
        ref = np.zeros_like(y)
        negative = np.count_nonzero(evaluate(x,synthesize(x,ref),None)[0])
        out = dict(fit=solve(x,y),negative=int(negative))
    elif set(payload)=={'q','fit'}:
        out = dict(forecasts=forecast(2.*decode(payload['q'])-1.,payload['fit']))
    else:
        assert set(payload)=={'check'}
        out = {'ready':True}
    print(json.dumps(dict(out,denied=True),sort_keys=True,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    main()
