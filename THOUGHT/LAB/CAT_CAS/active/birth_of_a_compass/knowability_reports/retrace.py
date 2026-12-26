"""Extend a queue of executable forward and backward readers using only a fixed reply log.

FRAME: readout
OFF-FRAME: recover prior native paths and improve later loan returns from a fixed log
CARRIER: catalytic_tape
REPRO: bash retrace.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether a learned observer opens a previously unreadable experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software controllers and a forward-only service, no deployed change
"""
import numpy as np
import torch

import weft as wt
from weft import cap,tape
from recoup_bank import check,sha,random_parameters

SEARCH = ('queue','self','replace','rotate','sample')
ALL = (*SEARCH,'canonical','joint','first','rollback')
REMOVAL = ('first','self','rotate','rollback')
LIMIT = 5


def trace(model,u,q,y):
    ops = tape.coefficients(model,u)
    x = [t*65536 for t in q.chunk(2,1)]
    left = [torch.cat(x,1)]
    raw = []
    for j,op in enumerate(ops):
        z = torch.bmm(x[j%2][:,None],op).squeeze(1)
        raw.append(z)
        x[1-j%2] = x[1-j%2]+z.round()
        left.append(torch.cat(x,1))
    x = [t*65536 for t in y.chunk(2,1)]
    right = [torch.cat(x,1)]
    for j in reversed(range(len(ops))):
        z = torch.bmm(x[j%2][:,None],ops[j]).squeeze(1)
        x[1-j%2] = x[1-j%2]-z.round()
        right.append(torch.cat(x,1))
    check(torch.equal(left[-1]/65536,tape.native(model,u,q)) and
          torch.equal(right[-1]/65536,tape.rewind(model,u,y)),'local reader')
    paths = [torch.stack(v,1).long().numpy() for v in (left,right[::-1])]
    z = torch.stack(raw,1).numpy()
    return *paths,z-np.rint(z)


def bridge(left,right):
    a,_,r = left
    _,b,_ = right
    n,l,d = r.shape
    diff = (b[:,1:]-a[:,1:]).reshape(n,l,2,d)
    j = np.arange(l)
    error = np.abs(diff).sum((2,3))
    signed = (r*diff[:,j,1-j%2,:]).sum(2)
    cost = np.where(error==0,-1.,np.where((error==1)&(signed>=.375),.5-signed,np.inf))
    cut = cost.argmin(1)
    return cost[np.arange(n),cut],cut


def propose(readers,u,q,y,ids,pairs):
    n = len(ids)
    if not n:
        return [],None
    history = {k:trace(readers[k],wt.subset(u,ids),q[ids],y[ids])
               for k in sorted({k for ab in pairs for k in ab})}
    best = np.full(n,np.inf)
    diagonal = np.zeros(n,dtype=bool)
    idx = np.zeros((n,3),int)
    for i,j in sorted(pairs):
        cost,cut = bridge(history[i],history[j])
        if i==j:
            diagonal |= np.isfinite(cost)
        win = cost<best
        idx[win,0],idx[win,1],idx[win,2] = i,j,cut[win]
        best[win] = cost[win]
    rows,paths = [],[]
    for a in np.flatnonzero(np.isfinite(best)):
        i,j,t = map(int,idx[a])
        state = np.concatenate((history[i][0][a,:t+1],history[j][1][a,t+1:]))
        check(np.array_equal(state[0],tape.tape(q[ids[a]])) and
              np.array_equal(state[-1],tape.tape(y[ids[a]])),'wrong endpoints')
        rows.append([int(ids[a]),i,j,t,bool(diagonal[a]),sha(state.astype('<i8').tobytes())])
        paths.append(state)
    return rows,np.stack(paths) if paths else None


def evidence(c,u,paths):
    # Every inferred path is evaluated in the same native C coordinates.
    n,l,width = paths.shape
    d = width//2
    state = torch.from_numpy(paths).double().reshape(n,l,2,d)
    j = torch.arange(l-1)
    src = state[:,j,j%2]
    shifts = state[:,j+1,1-j%2]-state[:,j,1-j%2]
    check(torch.equal(src,state[:,j+1,j%2]),'modified input half')
    mats = torch.stack(tape.coefficients(c,u),1)
    z = (src.unsqueeze(2)@mats).squeeze(2).numpy().reshape(n,-1)
    gap = shifts.numpy().reshape(n,-1)-np.rint(z)
    frac = z-np.rint(z)
    distances = .5-np.abs(frac)
    k = np.argsort(distances,axis=1,kind='stable')[:,:8].ravel()
    i = np.arange(n).repeat(8)
    cut,col = np.divmod(k,d)
    h = torch.stack(u,1)[i,cut//4]
    g = wt.slopes(c,h,src[i,cut],cut%4,col)
    norm = np.linalg.norm(g,axis=1)
    check(np.isfinite(norm).all(),'nonfinite slopes')
    sign = np.where(frac[i,k]>=0,1.,-1.)
    delta = gap[i,k]*sign
    keep = (norm>0)&(distances[i,k]<=2.5*norm)&((delta==0)|(delta==1))
    out = (g[keep]*(sign[keep]/norm[keep])[:,None], distances[i,k][keep]/norm[keep],
           2*delta[keep]-1.)
    return out,np.bincount(i[keep],minlength=n)


def view(c,packet,kind,seed,generation):
    p = packet.copy()
    if kind=='rotate':
        offset = 0
        for t in random_parameters(c):
            sl = slice(offset,offset+t.numel())
            p[sl] = np.roll(p[sl],1)
            offset += t.numel()
        assert offset==len(packet)
    if kind=='sample':
        rng = np.random.default_rng(10000000+seed+generation)
        p = rng.integers(-32767,32768,size=len(p)).astype('<i2')
    return wt.model(c,p)


@torch.no_grad()
def extend(kind,seed,c,u,q,y,validate,transfer):
    # No access to test cases or sender traces. New instruments appear only
    # through this loop. Validation returns one integer per remounted proposal.
    readers = [c]
    accepted = [wt.zero(c)]
    remaining = np.ones(len(q),bool)
    batches,log = [],[]
    count = 0
    score = validate(c)
    while len(log)<LIMIT:
        k = len(readers)-1
        ids = np.flatnonzero(remaining)
        pairs = [(k,k)] if kind in ('self','replace') else (
            [(i,k) for i in range(k)]+[(k,i) for i in range(k+1)])
        count += len(pairs)
        check(count<=25 and k==len(log),'agenda cost')
        rows,paths = propose(readers,u,q,y,ids,pairs)
        rec = dict(parent=k,examined=len(ids),agenda=pairs,paths=rows,previous=score,accepted=False)
        log.append(rec)
        if not rows:
            rec['stop'] = 'empty'
            break
        used = np.array([r[0] for r in rows])
        check(len(used)==len(set(used)) and remaining[used].all(),'reused observation')
        data,hist = evidence(c,wt.subset(u,used),paths)
        for row,n in zip(rows,hist,strict=True):
            row.append(int(n))
        rec.update(labels=len(data[1]),positive=int((data[2]>0).sum()),
                   evidence=[sha(t.tobytes()) for t in data])
        if not len(data[1]):
            rec['stop'] = 'no labels'
            break
        if kind=='replace':
            batches = [data]
        else:
            remaining[used] = False
            batches.append(data)
        packet,receipt = transfer(kind,k+1,wt.fit(batches,'adaptive'))
        candidate = wt.model(c,packet)
        quality = validate(candidate)
        rec.update(frame=receipt,quality=quality)
        if quality<=score:
            rec['stop'] = 'validation'
            break
        score = quality
        rec['accepted'] = True
        accepted.append(packet)
        readers.append(view(c,packet,kind,seed,k+1))
        if not remaining.any():
            rec['stop'] = 'complete'
            break
    return accepted,log
