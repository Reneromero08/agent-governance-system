"""Exact author checks, calibration-independent observables and a local derivative service.

FRAME: readout
OFF-FRAME: identify conflicting native tape returns at a fixed promoted model
CARRIER: catalytic_tape
REPRO: bash afterimage.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a successful return to generate an experiment on missing information
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model handoff, supplied experiment interface and local derivatives
"""
from copy import deepcopy
import numpy as np
import torch
import recoup
import recoup_bank as bank
import recoup_lab as lab
from recoup_bank import check,sha,previous,HERE,LAB
from afterimage import PREFIX

FILE = HERE/'afterimage.holo'
NONCE = b'compass-091-demo'
OLD = HERE/'recoup.holo'
OLD_HASH = 'a378d726133bf060ade26a7392f9e2558944938736937483d9b964293e58ac4d'


def memory():
    check(sha(OLD.read_bytes())==OLD_HASH,'changed parent')
    disk,_ = bank.HoloDriveV5.mount(OLD,master_nonce=b'compass-090-demo',full_audit=True)
    try:
        raw = disk.get_slot('recoup','candidate')
        check(len(raw)==256,'bad 090 packet')
        return bank.receive(raw,118090)
    finally:
        disk.close()


def archive(mode):
    # Redirect only the reused capture helper in this standalone process.
    bank.FILE,bank.NONCE = FILE,NONCE
    return bank.Archive(mode)


def same_wire(a,b):
    return bank.fingerprints(deepcopy(a).float().double())==bank.fingerprints(b)


def vector(a):
    return np.concatenate([p.detach().numpy().ravel() for p in bank.random_parameters(a)])


def radius(c):
    x = vector(c).astype('f4')
    up = np.nextafter(x,np.float32(np.inf)).astype('f8')-x
    dn = x.astype('f8')-np.nextafter(x,np.float32(-np.inf))
    return .49*np.minimum(up,dn)


@torch.no_grad()
def move(c,delta):
    a = deepcopy(c)
    k = 0
    for p in bank.random_parameters(a):
        p.add_(torch.from_numpy(delta[k:k+p.numel()]).reshape_as(p))
        k += p.numel()
    check(k==delta.size,'bad edit length')
    return a


def boundary(x):
    t = lab.tape(x)
    check(np.abs(t).max()<2**45,'out of range')
    return x


@torch.no_grad()
def restore(a,u,x):
    w = x
    for h in reversed(u):
        w = boundary(a.step_inverse(w,h))
    y = w
    for h in u:
        y = boundary(a.step_forward(y,h))
    check(torch.equal(x,y),'full endpoint mismatch')
    return w


@torch.no_grad()
def origin(seed,mode,d,store):
    rng = np.random.default_rng(seed)
    u = tuple(torch.from_numpy(rng.standard_normal((64,3,3))*3.).unbind(1))
    w = torch.from_numpy(rng.integers(-524288,524289,(64,2*d))).double()/lab.UNIT
    a,b,meta = store.capture(seed,mode,d,(w,u))
    x = w
    for h in u:
        x = boundary(a.step_forward(x,h))
    check(torch.equal(restore(a,u,x),w),'lossless rollback')
    c = bank.make_block(mode,d)
    for p,q in zip(c.parameters(),b.parameters(),strict=True):
        p.copy_(q)
    check(same_wire(c,b),'canonical wire')
    wrong = np.zeros_like(vector(c))
    wrong[0] = 1.
    check(not same_wire(move(c,wrong),b),'accepted out-of-cell')
    base = restore(c,u,x)
    meta.update(seed=seed,family=mode,width=d,source_tape=lab.fingerprint(w),
                endpoint=lab.fingerprint(x),center=lab.fingerprint(base))
    return dict(c=c,b=b,x=x,u=u,base=base),~(w!=base).any(dim=1).numpy(),meta


def derivatives(c,u,x,base,prior):
    # For each output column, reverse-mode through the two linear outputs.
    # Rows do not interact, so a sum gives all per-row derivatives at once.
    reads,grads = [],[]
    rad = radius(c)
    halves = list(x.chunk(2,dim=1))
    for h in reversed(u):
        saved = {}
        def capture(key):
            def hook(module,args,out):
                saved[key] = (args[0],out)
            return hook
        first = c.shear_net[0].register_forward_hook(capture('first'))
        last = c.shear_net[2].register_forward_hook(capture('last'))
        try:
            blocks = c.shear_blocks(h)
        finally:
            first.remove()
            last.remove()
        hidden,end = saved['last']
        first_value = saved['first'][1]
        local,totals = [],[]
        for s in reversed(range(4)):
            a = halves[s%2]
            dst = 1-s%2
            m = blocks[s]
            z = torch.bmm(a.unsqueeze(1),m).squeeze(1)*lab.UNIT
            q = torch.round(z.detach())
            def norm(v):
                return v.norm(dim=1,keepdim=True).expand_as(z)
            reads.append(torch.stack((z.detach(),q,norm(a),halves[dst]*lab.UNIT,
                                      norm(h),m.detach().norm(dim=1))))
            halves[dst] = halves[dst]-q/lab.UNIT
            if not z.requires_grad:
                local.append(torch.zeros(len(h),z.shape[1],len(rad),dtype=torch.float64))
                continue
            grads_by_column = []
            totals.append(z.sum())
            for val in z.unbind(1):
                g1,g2 = torch.autograd.grad(val.sum(),(first_value,end),retain_graph=True)
                v1 = (g1[:,:,None]*h[:,None,:]).flatten(1)
                v2 = (g2[:,:,None]*hidden.detach()[:,None,:]).flatten(1)
                grads_by_column.append(torch.cat([v1,g1,v2],dim=1))
            local.append(torch.stack(grads_by_column,dim=1))
        joined = torch.cat(local,dim=1)
        exact = torch.cat([g.flatten() for g in torch.autograd.grad(sum(totals),bank.random_parameters(c))])
        torch.testing.assert_close(joined.sum((0,1)),exact,rtol=1.e-9,atol=1.e-6)
        grads.append(joined)
    check(torch.equal(torch.cat(halves,dim=1),base),'inverse telemetry disagreement')
    j = torch.cat(grads,dim=1).numpy()*rad
    flat = j.reshape(-1,len(rad))
    values = torch.cat(reads,dim=2).numpy()
    regs = recoup.columns(values,prior['words'])
    ids = recoup.contexts(values,prior)
    columns = dict(zip(PREFIX,values,strict=True))
    columns.update(r=regs[6].astype(float),score=regs[7].astype(float),
                   l1=np.abs(j).sum(axis=2),l2=np.linalg.norm(j,axis=2),
                   one=np.ones_like(values[0]))
    for i in range(4):
        columns['leaf'+str(i)] = (ids==i).astype(float)
    check(np.isfinite(j).all(),'invalid derivative')
    return columns,flat


@torch.no_grad()
def test(world,direction):
    c,b,u,x,base = [world[k] for k in ('c','b','u','x','base')]
    check(np.max(np.abs(direction))<=1,'actuator limits')
    alt = move(c,radius(c)*direction)
    check(same_wire(alt,b),'incompatible tensors')
    y = restore(alt,u,x)
    zero = torch.zeros_like(x)
    check(torch.equal(restore(alt,u,zero),zero),'unexpected zero endpoint change')
    return (y!=base).any(dim=1).numpy(),y,vector(alt)
