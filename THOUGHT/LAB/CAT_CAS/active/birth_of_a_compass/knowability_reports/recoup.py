"""Compile questions about the receiver's own trajectory and send an executable context tree.

FRAME: readout
OFF-FRAME: exact loan return across a CatOS model change
CARRIER: catalytic_tape
REPRO: bash recoup.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a learned failure measurement into a portable recovery experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace and coding interface, no hardware or space bound
"""
import struct
import numpy as np

import interchange as parent
from recoup_code import Encoder

CUTS = ('whole','block','half','shear')
MARGINS = ('margin','norm','input','column')


def columns(values,words):
    reg = list(values)
    if words:
        old,head = parent.decode(words)
        if head:
            raise ValueError('unsupported neural program')
        for expr in old['code']:
            reg.append(parent.compute(reg,expr))
    return [r.astype(np.float32) for r in reg]+[np.abs(r).astype(np.float32) for r in reg]


def contexts(values,policy):
    mode = policy.get('fixed')
    if mode:
        z,q,n,_,u,c = values
        dist = .5-np.abs(z-q)
        scale = dict(margin=1.,norm=n,input=n*u,column=c)[mode]
        log = np.log2(np.maximum(dist,1e-12)/np.maximum(scale,1e-12))
        return np.floor(log).clip(-20,4).astype(int)+20+25*(z<q)
    labels = np.zeros(values.shape[1:],dtype=np.int64)
    if policy['tree']:
        cols = columns(values,policy['words'])
        for i,(src,feature,threshold) in enumerate(policy['tree'],1):
            labels[(labels==src)&(cols[feature]>threshold)] = i
    return labels


def score_data(rows,policy):
    coder = Encoder()
    for x,delta in rows:
        coder.send(contexts(x,policy),delta)
    return coder.finish()


def entropy(hist,phi):
    return phi[hist.sum(axis=-1)]-phi[hist].sum(axis=-1)


def proposal(xs,labels,idx,phi):
    n = len(idx)
    if n<32:
        return None
    target = labels[idx]
    counts = np.bincount(target,minlength=4)
    prior = entropy(counts,phi)
    if prior<=56:
        return None
    optimum = 56.
    result = None
    for f,col in enumerate(xs):
        vals = col[idx]
        order = np.argsort(vals,kind='stable')
        v = vals[order]
        where = np.flatnonzero(v[15:n-16]<v[16:n-15])+15
        if not len(where):
            continue
        c = np.eye(4,dtype=np.int32)[target[order]].cumsum(axis=0)[where]
        gain = prior-entropy(c,phi)-entropy(counts-c,phi)
        k = int(gain.argmax())
        if gain[k]>optimum:
            pos = where[k]
            low,high = v[pos:pos+2]
            mid = np.float32((float(low)+float(high))/2)
            threshold = low if mid>=high else mid
            optimum = float(gain[k])
            result = optimum,f,float(threshold)
    return result


def grow(rows,words,rotate):
    vals = np.concatenate([x.reshape(6,-1) for x,_ in rows],axis=1)
    d = np.concatenate([(np.roll(y,1,axis=0) if rotate else y).ravel() for _,y in rows])
    labels = np.select([d==0,d==1,d==-1],[0,1,2],default=3)
    xs = columns(vals,words)
    if not all(np.isfinite(x).all() for x in xs):
        raise ArithmeticError('nonfinite feature')
    numbers = np.arange(len(labels)+1)
    phi = numbers*np.log2(np.maximum(numbers,1))
    tree,log = [],[]
    leaves = {0:np.arange(len(labels))}
    proposals = {}
    for i in range(1,13):
        for leaf,idx in leaves.items():
            if leaf not in proposals:
                proposals[leaf] = proposal(xs,labels,idx,phi)
        active = [leaf for leaf,p in proposals.items() if p]
        if not active:
            break
        leaf = min(active,key=lambda k:(-proposals[k][0],proposals[k][1],k))
        gain,f,threshold = proposals.pop(leaf)
        idx = leaves[leaf]
        right = xs[f][idx]>threshold
        leaves[leaf],leaves[i] = idx[~right],idx[right]
        tree.append([leaf,f,threshold])
        log.append(dict(gain=round(gain,6),size=len(idx),failures=int(np.count_nonzero(d[idx]))))
    return tree,log


def compile_policy(train,valid,words,rotate=False):
    best,report = None,[]
    for cut in CUTS:
        tree,log = grow(train[cut],words,rotate)
        check = [(x,np.roll(y,1,axis=0) if rotate else y) for x,y in valid[cut]]
        lengths = []
        for body in [[],tree]:
            p = dict(cut=cut,tree=body,words=words)
            size = len(score_data(check,p))
            lengths.append(size)
            key = size,len(body),CUTS.index(cut)
            if best is None or key<best[0]:
                best = key,p
        report.append(dict(cut=cut,questions=tree,splits=log,bytes=lengths))
    return best[1],report


def pack(p):
    words,tree = p['words'],p['tree']
    data = struct.pack('<BBBB',1,CUTS.index(p['cut']),len(words),len(tree))
    data += b''.join(struct.pack('<I',w) for w in words)
    data += b''.join(struct.pack('<BBf',*node) for node in tree)
    if len(data)>160:
        raise ValueError('frame overflow')
    return data.ljust(160,b'\x00')


def unpack(data):
    version,cut,a,b = struct.unpack('<BBBB',data[:4])
    if version!=1 or len(data)!=160 or b>12 or 4+4*a+6*b>160:
        raise ValueError('unknown program')
    words = list(struct.unpack_from('<%dI'%a,data,4))
    tree = [list(struct.unpack_from('<BBf',data,4+4*a+6*i)) for i in range(b)]
    return dict(cut=CUTS[cut],words=words,tree=tree)
