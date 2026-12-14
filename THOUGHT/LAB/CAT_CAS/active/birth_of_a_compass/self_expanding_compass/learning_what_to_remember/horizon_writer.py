"""Extend the 28-channel reader while preserving its entire earlier response bank.

FRAME: bridge
CONSTRUCTION INPUTS: inherited weights, protected response banks and a proposed program
VERIFICATION INPUTS: exact reversal of writable columns, protected drift and independent decode
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from evidence import check,ident
from extend_writer import (locked,projection,retained,readout,recover,torch,w,live,
                           rights,decode,digits,widen,DIM,WIDTH,prompt,rank)


def banks(stage):
    check(stage>=23,'Wrong bank')
    return [(prompt(),0)]+[(w.random_phasors(WIDTH,DIM,807149+i),i-23)
                            for i in range(24,stage+1)]


@torch.no_grad()
def response(net,views):
    return torch.cat([w.observe_wide_view(net,x,v) for x,v in views])


@torch.no_grad()
def programs(net,stage):
    base = widen(projection(net))
    views = banks(stage)[1:]
    diff = (response(net,views)-response(base,views))*3/live.UNIT
    return readout(net)+[decode(i,row.tolist()) for i,row in
                         enumerate(diff.view(-1,WIDTH),24)]


@torch.no_grad()
def undo(net,saved):
    import numpy as np
    old = recover(net.export())
    mask = rights(old)
    values = torch.from_numpy(np.frombuffer(bytes.fromhex(saved),dtype='<f8').copy())
    check(len(values)==int(mask.sum()) and torch.isfinite(values).all(),'Invalid journal')
    vector = torch.cat([p.flatten() for p in old.parameters()])
    vector[mask] = values
    for p,z in zip(old.parameters(),vector.split([p.numel() for p in old.parameters()]),strict=True):
        p.copy_(z.view_as(p))
    return old


def install(original,reader,program):
    stage = len(reader)
    views = banks(stage)
    original_state = original.export()
    net = recover(original_state)
    mask = rights(net)
    check(mask.sum().item()==896,'Rights')
    old = torch.cat([p.detach().flatten() for p in original.parameters()])[mask]
    journal = old.numpy().astype('<f8').tobytes().hex()
    preserved = response(original,views[:-1])
    goal = response(widen(projection(original)),views[-1:])
    goal += torch.tensor(digits(stage,program),dtype=torch.double)*live.UNIT/3
    target = torch.cat((preserved,goal))
    errors = []
    for _ in range(10):
        delta = target-response(net,views)
        errors.append(float(delta.abs().max()).hex())
        if delta.abs().max()<3.e-12:
            break
        grad = torch.cat([w.vmap_jacobian_wide(net,x,v).detach()[:,mask] for x,v in views])
        check(rank(grad)==len(target),'No independent writable slots')
        update = torch.zeros(len(mask),dtype=torch.double)
        update[mask] = torch.linalg.lstsq(grad,delta,driver='gels').solution
        with torch.no_grad():
            for p,z in zip(net.parameters(),update.split([p.numel() for p in net.parameters()]),strict=True):
                p.add_(z.view_as(p))
    drift = (response(net,views[:-1])-preserved).abs().max().item()
    check(delta.abs().max()<3.e-12 and locked(net)==locked(original)
          and undo(net,journal).export()==original_state==original.export()
          and programs(net,stage)==reader+[program],'Incorrect write')
    audit = dict(retained=retained(projection(original),net),protected=[len(preserved),drift.hex()],
                 steps=errors,owner=locked(net),old=ident(original_state),state=ident(net.export()),
                 journal=ident(journal),size=len(mask),allowed=int(mask.sum()),
                 changed=int((old!=torch.cat([p.detach().flatten() for p in net.parameters()])[mask]).sum()))
    print('write',audit,flush=True)
    return net,journal,audit
