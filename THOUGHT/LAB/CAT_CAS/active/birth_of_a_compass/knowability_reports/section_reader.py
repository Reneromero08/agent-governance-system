"""Isolated, anonymous learner. No archive, model state or ground truth interface.

FRAME: readout
OFF-FRAME: blind forecasts of measured CatOS V4 interventions on archived releases
CARRIER: software_orbit
REPRO: bash section.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared experimental coordinates from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software responses, supplied hypothesis classes, no installed changes
"""
import base64
from collections import Counter
import ctypes as ct
import errno
import json
import os
import sys
import warnings
import zlib

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import LinearSVC

NAMES = ['modal','nearest','forest','dense','sparse','dense_shared','sparse_shared']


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


def unpack(lst,n):
    return (np.array(lst,dtype=np.int64)[:,None]>>np.arange(n))&1


def fit_linear(x,y,group,kind):
    # One projection with free offsets for any number of oriented outputs.
    n,p = x.shape
    design = np.empty((n*len(group),p+len(group)))
    target = []
    for i,(j,sign) in enumerate(group):
        data = design[i*n:(i+1)*n]
        data[:,:p] = x
        data[:,p:] = 0.
        data[:,p+i] = 1.
        target.append(sign*(2*y[:,j]-1))
    svm = LinearSVC(penalty=('l1' if kind=='sparse' else 'l2'),loss='squared_hinge',dual=False,
                    C=.25,tol=.001,fit_intercept=False,max_iter=2000,random_state=103)
    svm.fit(design,np.concatenate(target))
    w = svm.coef_[0]
    return dict(group=group,normal=encode(w[:p]),bias=w[p:].tolist(),steps=int(svm.n_iter_))


def cluster(singles,y):
    # Learn the signs and order from the full empirical implications.
    # Neither addresses nor any known number of coordinates is available.
    heads = {r['group'][0][0]:decode(r['normal']) for r in singles}
    groups = {i:[(i,1)] for i in heads}
    valid = {}
    for i,a in heads.items():
        for j,b in heads.items():
            if i>=j:
                continue
            t = float((a@b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-40))
            if abs(t)<.30:
                continue
            u,v = y[:,i],y[:,j] if t>=0 else 1-y[:,j]
            if min(u.sum(),v.sum(),len(y)-u.sum(),len(y)-v.sum())<6:
                continue
            if np.all(u<=v) or np.all(v<=u):
                valid[i,j] = t
    def link(i,j):
        return valid.get(tuple(sorted((i,j))),0.)
    for i,j in sorted(valid,key=lambda p:(-abs(valid[p]),p)):
        roots = {k:(g,s) for g,group in groups.items() for k,s in group}
        a,sa = roots[i]
        b,sb = roots[j]
        if a==b:
            continue
        flip = sa*sb*(1 if valid[i,j]>0 else -1)
        if all(s*t*flip*link(k,l)>0 for k,s in groups[a] for l,t in groups[b]):
            groups[a].extend((l,t*flip) for l,t in groups.pop(b))
    return list(groups.values())


def cuts(x,y,kind,shared=True):
    ids = np.flatnonzero(np.any(y!=y[:1],axis=0)).tolist()
    singles = [fit_linear(x,y,[(i,1)],kind) for i in ids]
    fixed = y[0].copy()
    fixed[ids] = 0
    out = {kind:dict(base=fixed.tolist(),cuts=singles)}
    if shared:
        lookup = {r['group'][0][0]:r for r in singles}
        merged = [lookup[g[0][0]] if len(g)==1 else fit_linear(x,y,g,kind)
                  for g in cluster(singles,y)]
        out[kind+'_shared'] = dict(base=fixed.tolist(),cuts=merged)
    return out


def forest(x,y):
    ids = np.flatnonzero(np.any(y!=y[:1],axis=0))
    if not len(ids):
        return dict(value=pack(y[:1])[0])
    # Binary input splits and pure leaves permit a compact, pickle-free export.
    target = y[:,ids] if len(ids)>1 else y[:,ids[0]]
    fit = ExtraTreesClassifier(n_estimators=96,n_jobs=1,random_state=103).fit(x,target)
    trees = []
    for est in fit.estimators_:
        t = est.tree_
        use = t.children_left>=0
        assert np.all((-1<=t.threshold[use]) & (t.threshold[use]<1))
        assert np.all(t.impurity[~use]<1e-10)
        leaves = np.argmax(t.value,axis=-1)@(1<<ids)
        trees.append(np.stack([t.feature,t.children_left,t.children_right,leaves],axis=1))
    return dict(base=(y.min(axis=0)).tolist(),size=[len(t) for t in trees],
                nodes=encode(np.concatenate(trees).astype('<i8')))


def fit(x,y,only=None):
    out = {}
    if only in (None,'modal'):
        out['modal'] = dict(value=Counter(pack(y)).most_common(1)[0][0])
    if only in (None,'nearest'):
        out['nearest'] = dict(neighbors=True)
    if only in (None,'forest'):
        out['forest'] = forest(x,y)
    for kind in ('dense','sparse'):
        if only is None or only.startswith(kind):
            out.update(cuts(x,y,kind,only!=kind))
    return out


def apply(rule,x,y,q):
    n,p = len(q),y.shape[1]
    if 'value' in rule:
        return unpack([rule['value']]*n,p)
    if 'neighbors' in rule:
        return y[np.argmax(q@x.T,axis=1)]
    if 'nodes' in rule:
        votes = np.zeros((n,p),dtype=np.int64)
        nodes = decode(rule['nodes'])
        at = 0
        for size in rule['size']:
            pos = np.zeros(n,dtype=np.int64)
            while True:
                head = nodes[at+pos]
                active = np.flatnonzero(head[:,1]>=0)
                if not len(active):
                    break
                cur = head[active]
                pos[active] = np.where(q[active,cur[:,0]]<0,cur[:,1],cur[:,2])
            votes += unpack(head[:,3],p)
            at += size
        return np.maximum(rule['base'],(2*votes>len(rule['size'])).astype(np.int64))
    ans = np.tile(rule['base'],(n,1))
    for row in rule['cuts']:
        z = q@decode(row['normal'])
        for (j,s),bias in zip(row['group'],row['bias'],strict=True):
            ans[:,j] = s*(z+bias)>0
    return ans


def train(x,y):
    n = len(x)//5
    options = fit(x[n:],y[n:])
    val = {}
    for name in NAMES:
        use = options[name]
        error = apply(use,x[n:],y[n:],x[:n])!=y[:n]
        val[name] = [int(error.any(axis=1).sum()),int(error.sum()),
                     len(use.get('cuts',[])),NAMES.index(name)]
    elected = min(NAMES,key=val.get)
    simple = min(NAMES[:5],key=val.get)
    rules = fit(x,y)
    perm = np.random.default_rng(103).permutation(len(y))
    sham = fit(x,y[perm],elected)[elected]
    return dict(elected=elected,simple=simple,validation=val,rules=rules,
                sham=sham,perm=perm.tolist())


def forecast(model,x,y,q):
    rules = model['rules']
    ans = {name:pack(apply(r,x,y,q)) for name,r in rules.items()}
    use = model['elected']
    ans.update(candidate=ans[use],unshared=ans[model['simple']],zero=[0]*len(q),
               rotate=pack(apply(rules[use],x,y,np.roll(q,q.shape[1]//2,axis=1))),
               sham=pack(apply(model['sham'],x,y[model['perm']],q)))
    return ans

def negative():
    # Library and serialization self-check. No intervention responses are used.
    x = 2.*np.eye(12)-1
    q = x[:3]
    y = np.zeros((12,3),dtype=np.int64)
    assert not any(any(v) for v in forecast(train(x,y),x,y,q).values())
    return 0


def warm():
    # Import lazy numeric backends before permanently denying open(2).
    x = 2.*np.eye(16)-1
    y = (x[:,:2]>0).astype('int64')
    forest(x,y)
    for k in ('dense','sparse'):
        fit_linear(x,y,[(0,1)],k)
    zlib.decompress(zlib.compress(b'a'))
    warnings.formatwarning('test',UserWarning,'local',0,line='')


def work():
    confine()
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        packet = json.loads(sys.stdin.buffer.readline())
        assert set(packet) in ({'x','y'},{'x','y','test','model'},{'preflight'})
        if 'preflight' in packet:
            x = 2.*np.eye(32)-1
            y = (x[:,:4]>0).astype('int64')
            assert len(forecast(train(x,y),x,y,x[:2]))==12
            result = dict(checked=True,negative=negative())
        else:
            x = decode(packet['x']).astype(float)*2-1
            y = decode(packet['y']).astype(np.int64)
            assert set(np.unique(x))<={-1.,1.} and set(np.unique(y))<={0,1}
            if 'test' in packet:
                q = decode(packet['test']).astype(float)*2-1
                result = dict(forecasts=forecast(packet['model'],x,y,q))
            else:
                result = dict(model=train(x,y),negative=negative())
    result.update(denied=True,warnings=Counter(str(w.message) for w in notes))
    print(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False),flush=True)


if __name__=='__main__':
    warm()
    if sys.argv[1:]==['serve']:
        # The supervisor reads one command byte only. A fresh child reads
        # each anonymous payload after restricting its own kernel access.
        assert len(os.listdir('/proc/self/task'))==1
        while os.read(0,1)==b'!':
            pid = os.fork()
            if pid==0:
                work()
                sys.exit(0)
            assert os.waitpid(pid,0)==(pid,0)
    else:
        work()
