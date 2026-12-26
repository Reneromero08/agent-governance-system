"""Sender and recipient for interrupted EigenBuddy trajectories. The recipient sees only its own block.

FRAME: readout
OFF-FRAME: exact loan return across a CatOS model change
CARRIER: catalytic_tape
REPRO: bash recoup.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a learned failure measurement into a portable recovery experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace and coding interface, no hardware or space bound
"""
from hashlib import sha256
import zlib

import numpy as np
import torch

from recoup_bank import (check,sha,precision_bytes,restore_precision,previous)
from recoup_code import Decoder
import recoup

UNIT = 65536.


def tape(x):
    out = (x*UNIT).long().numpy()
    check(np.array_equal(x.numpy(),out/UNIT),'outside tape lattice')
    return out


def fingerprint(x):
    return sha(tape(x).astype('<i8').tobytes())


def equal(x,y):
    return previous.same(x,y).all().item()


def family(seed):
    if seed<114090:
        return 'ordinary',4,4,2048 if seed==112090 else 1024
    if seed<116090:
        return 'euler',5,3,1024
    return 'analytic',6,5,1024


def inputs(seed):
    mode,d,t,n = family(seed)
    rng = np.random.default_rng(seed)
    u = torch.from_numpy(rng.standard_normal((n,t,3))*3.)
    w = torch.from_numpy(rng.integers(-524288,524289,(n,2*d))).double()/UNIT
    return w,tuple(u.unbind(1))


def coefficients(model,u):
    return [m for h in u for m in model.shear_blocks(h)]


def rewind(model,u,x):
    for h in reversed(u):
        x = model.step_inverse(x,h)
    return x


def native(model,u,w):
    x = w
    for h in u:
        x = model.step_forward(x,h)
    return x


def trajectory(model,u,w):
    states = [w]
    ops = coefficients(model,u)
    for i,m in enumerate(ops):
        halves = list(states[-1].chunk(2,dim=1))
        delta = model._quant(torch.bmm(halves[i%2].unsqueeze(1),m).squeeze(1))
        halves[1-i%2] = halves[1-i%2]+delta
        states.append(torch.cat(halves,dim=1))
    check(equal(states[-1],native(model,u,w)),'native forward')
    check(equal(w,rewind(model,u,states[-1])),'native return')
    return states


def segments(total,cut):
    width = dict(whole=total,block=4,half=2,shear=1)[cut]
    for end in range(total,0,-width):
        yield end-width,end


def predict(endpoint,ops,u,start,end):
    x = list(endpoint.chunk(2,dim=1))
    cols = {}
    for step in range(end-1,start-1,-1):
        src = step%2
        dst = 1-src
        m = ops[step]
        z = torch.bmm(x[src].unsqueeze(1),m).squeeze(1)*UNIT
        q = torch.round(z)
        # A coordinate can be touched repeatedly. Retain its last
        # receiver-side reading before the question at this boundary.
        if step<start+2:
            norm = x[src].norm(dim=1,keepdim=True).expand_as(z)
            inputs = u[step//4].norm(dim=1,keepdim=True).expand_as(z)
            cols[dst] = torch.stack((z,q,norm,x[dst]*UNIT,inputs,m.norm(dim=1)))
        x[dst] = x[dst]-q/UNIT
    part = slice(None)
    if end-start==1:
        d = x[0].shape[1]
        part = slice(0,d) if start%2 else slice(d,2*d)
    return torch.cat(x,dim=1),part,torch.cat([cols[i] for i in sorted(cols)],dim=2).numpy()


def examples(states,ops,u,cut):
    rows = []
    for start,end in segments(len(ops),cut):
        forecast,part,values = predict(states[end],ops,u,start,end)
        delta = tape(states[start][:,part]-forecast[:,part])
        forecast[:,part] += torch.from_numpy(delta)/UNIT
        check(equal(forecast,states[start]),'segment correction')
        rows.append((values,delta))
    return rows


def load(archive,seed):
    mode,d,t,n = family(seed)
    w,u = inputs(seed)
    a,b,inv = archive.capture(seed,mode,d,(w,u))
    states = trajectory(a,u,w)
    x = states[-1]
    check((~previous.same(w,x)).all().item(),'no disturbance')
    check(equal(w,rewind(b,u,native(b,u,w))),'recipient undo')
    unpaid = rewind(b,u,x)
    changes = ~previous.same(w,unpaid)
    check(equal(native(b,u,unpaid),x),'foreign redo')
    ops = coefficients(b,u)
    rows = {cut:examples(states,ops,u,cut) for cut in recoup.CUTS}
    check(np.array_equal(rows['whole'][0][1],tape(w-unpaid)),'native inverse mismatch')
    old = recast(a,seed,inv['prior'])
    noise = int((~previous.same(w,rewind(old,u,x))).sum())
    if changes.any():
        first = int(torch.nonzero(changes)[0,0])
        witness = dict(row=first,w=tape(w)[first].tolist(),endpoint=tape(x)[first].tolist(),
                       unpaid=tape(unpaid)[first].tolist(),
                       repairs=[(n,np.flatnonzero(delta[first]).tolist(),delta[first][delta[first]!=0].tolist())
                             for n,(_,delta) in enumerate(rows['shear']) if delta[first].any()])
    else:
        witness = None
    meta = dict(seed=seed,mode=mode,d=d,steps=t,count=n,bank=inv,noise=noise,
              divergent=int(changes.sum()),damaged=int(torch.count_nonzero(w-unpaid)),
              input=fingerprint(w),endpoint=fingerprint(x),foreign=fingerprint(unpaid),
              states_bytes=sum(v.numel()*v.element_size() for v in states),
              corpus_bytes=sum(z.nbytes+r.nbytes for seq in rows.values() for z,r in seq),
              witness=witness,nonzero={k:sum(int(np.count_nonzero(y)) for _,y in v) for k,v in rows.items()})
    return rows,meta,(w,x,u,a,b)


def recast(a,seed,prior):
    import recoup_bank as reg
    old = reg.make_block(family(seed)[0],a.d_half)
    reg.CatOSHoloV5Vault(reg.FILE,'block'+str(seed),reg.NONCE).cold_mount_into(old,generation=prior)
    return old


def decode(record,x,u,b,policy):
    # Recipient boundary. No sender states, labels, replay seed or A.
    reader = Decoder(record)
    ops = coefficients(b,u)
    for start,end in segments(len(ops),policy['cut']):
        x,part,data = predict(x,ops,u,start,end)
        delta = reader.read(recoup.contexts(data,policy))
        x[:,part] += torch.from_numpy(delta)/UNIT
    reader.finish()
    return x


def direct(name,raw,x,u,b,mode):
    if name=='precision':
        reconstructed = restore_precision(raw,b,mode,b.d_half)
        return rewind(reconstructed,u,x)
    if name=='raw':
        body = raw
    else:
        body = zlib.decompress(raw)
    add = torch.from_numpy(np.frombuffer(body,dtype='<i8').copy().reshape(x.shape))/UNIT
    if name=='zdelta':
        return rewind(b,u,x)+add
    return add


def controls(w,delta,a,b):
    data = tape(w).astype('<i8').tobytes()
    return dict(precision=precision_bytes(a,b),raw=data,zraw=zlib.compress(data,9),
                zdelta=zlib.compress(delta.astype('<i8').tobytes(),9))
