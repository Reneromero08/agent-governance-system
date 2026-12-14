"""Detect an overfull response request and try the inherited decoder's active positions.

FRAME: bridge
CONSTRUCTION INPUTS: inherited weights and rights, active digit addresses, paid program
VERIFICATION INPUTS: all old responses, full cold decode, rollback and mutation checks
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors
"""
from evidence import check,ident
from extend_writer import locked,projection,retained,address,digits,widen,torch,w,live,rights,rank
from horizon_writer import banks,programs,recover,undo,response


def install(original,reader,program):
    stage = len(reader)
    views = banks(stage)
    net = recover(original.export())
    mask = rights(net)
    check(mask.sum().item()==896,'Rights changed')
    old = torch.cat([p.detach().flatten() for p in original.parameters()])[mask]
    journal = old.numpy().astype('<f8').tobytes().hex()
    preserved = response(original,views[:-1])
    goal = response(widen(projection(original)),views[-1:])
    goal += torch.tensor(digits(stage,program),dtype=torch.double)*live.UNIT/3
    target = torch.cat((preserved,goal))
    active = address(stage,len(program))
    subset = list(range(len(preserved)))+[len(preserved)+i for i in active]
    errors = []
    for iteration in range(10):
        residual = target-response(net,views)
        grad = None
        if not iteration:
            grad = torch.cat([w.vmap_jacobian_wide(net,x,v).detach()[:,mask] for x,v in views])
            total = rank(grad)
            keep = list(range(len(target))) if total==len(target) else subset
            diagnosis = dict(previous=rank(grad[:len(preserved)]),requested=len(target),
                             rank=total,selected=len(keep),used=rank(grad[keep]),active=active)
            print('diagnosis',diagnosis,flush=True)
        delta = residual[keep]
        errors.append(float(delta.abs().max()).hex())
        if delta.abs().max()<3.e-12:
            break
        if grad is None:
            grad = torch.cat([w.vmap_jacobian_wide(net,x,v).detach()[:,mask] for x,v in views])
        jac = grad[keep]
        check(rank(jac)==len(keep),'No independent slots even after omitting new padding')
        update = torch.zeros(len(mask),dtype=torch.double)
        update[mask] = torch.linalg.lstsq(jac,delta,driver='gels').solution
        with torch.no_grad():
            for p,z in zip(net.parameters(),update.split([p.numel() for p in net.parameters()]),strict=True):
                p.add_(z.view_as(p))
    drift = (response(net,views[:-1])-preserved).abs().max().item()
    check(delta.abs().max()<3.e-12 and drift<3.e-12 and locked(net)==locked(original)
          and undo(net,journal).export()==original.export() and programs(net,stage)==reader+[program],
          'Incorrect write')
    audit = dict(retained=retained(projection(original),net),protected=[len(preserved),drift.hex()],
                 steps=errors,owner=locked(net),old=ident(original.export()),state=ident(net.export()),
                 journal=ident(journal),size=len(mask),allowed=int(mask.sum()),diagnosis=diagnosis,
                 changed=int((old!=torch.cat([p.detach().flatten() for p in net.parameters()])[mask]).sum()))
    print('write',audit,flush=True)
    return net,journal,audit
