"""Probe which response coordinates vary with a payload. Leave constant padding implicit.

FRAME: bridge
CONSTRUCTION INPUTS: protected weights, the inherited byte formatter and measured writer failure
VERIFICATION INPUTS: independent cold decode, legacy readings, rollback and a length sweep
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from functools import lru_cache
from evidence import check,ident
from slots_new import (instructions,windows,torch,WIDTH,parent,w,digits,unpack,live,
                       open_parent,lock,reopen,install)


@lru_cache(maxsize=16)
def address(stage,length):
    check(0<length<=13,'No length')
    blank = digits(stage,[0]*length)
    keep = set(range(8))  # version and length must be self-describing
    for j in range(length):
        x = [0]*length
        for v in range(256):
            x[j] = v
            keep.update(i for i,(a,b) in enumerate(zip(blank,digits(stage,x),strict=True)) if a!=b)
    return sorted(keep)


def decode(stage,row):
    def quad(j):
        check(abs(row[j]-round(row[j]))<.005,'Read noise')
        return int(round(row[j]))
    length = sum(quad(4+i)<<(2*i) for i in range(4))
    base = digits(stage,[0]*length) if 0<length<=13 else []
    for i in address(stage,length):
        base[i] = quad(i)
    return unpack(stage,base)


@torch.no_grad()
def read(net):
    old = instructions(net,21)
    last = windows(22)[-1:]
    z = (parent.fresh_read(net,last)-parent.fresh_read(open_parent(),last))*3/live.UNIT
    return old+[decode(22,z.tolist())]


def prepare(net,stage,proposal):
    reads = windows(stage)
    mask = torch.cat([torch.arange(p.numel())%24>=16
                     if '.attn.' in name and p.shape==(24,24)
                     else torch.zeros(p.numel(),dtype=torch.bool)
                     for name,p in net.named_parameters()])
    check(mask.sum().item()==1536,'Rights changed')
    with torch.no_grad():
        goal = parent.fresh_read(net,reads).clone()
        goal[-WIDTH:] = (parent.fresh_read(open_parent(),reads[-1:])+
                        torch.tensor(digits(stage,proposal),dtype=torch.double)*live.UNIT/3)
    return reads,mask,goal


def jac(net,reads,mask):
    return torch.cat([w.vmap_jacobian_wide(net,x,v) for v,x in reads]).detach()[:,mask]


def diagnose(net,stage,proposal):
    # Replay the rejected update only in a disposable model in memory.
    original = net.export()
    shadow = reopen(original)
    try:
        install(shadow,stage,proposal)
    except ValueError as exc:
        check(str(exc)=='Insufficient precision','Different write failure')
        message = str(exc)
    else:
        raise ValueError('Writer succeeded unexpectedly')
    reads,mask,goal = prepare(net,stage,proposal)
    with torch.no_grad():
        drift = (goal-parent.fresh_read(shadow,reads)).abs()
    check(net.export()==original and drift.max().item()>=3e-12,'Wrong failure')
    J = jac(net,reads,mask)
    def rank(matrix):
        return int((torch.linalg.svdvals(matrix)>1.e-10).sum().item())
    before,total = rank(J[:-WIDTH]),rank(J)
    selected = address(stage,len(proposal))
    report = dict(rejected=message,maximum=float(drift.max()).hex(),
                  earlier=float(drift[:-WIDTH].max()).hex(),protected=len(J)-WIDTH,
                  original=before,requested=len(J),joint=total,headroom=total-before,
                  active=selected,used=len(selected),mask=int(mask.sum()))
    print('writer',report,flush=True)
    return report


def write(net,prior,proposal):
    stage = len(prior)
    check(stage==22 and instructions(net,21)==prior,'Wrong parent')
    initial = net.export()
    report = diagnose(net,stage,proposal)
    reads,mask,goal = prepare(net,stage,proposal)
    keep = torch.tensor(list(range(len(goal)-WIDTH))+
                        [len(goal)-WIDTH+i for i in report['active']])
    check(report['requested']>report['joint'] and len(keep)<=report['joint'],
          'A different mechanism is required')
    history = []
    for _ in range(8):
        with torch.no_grad():
            residual = (goal-parent.fresh_read(net,reads))[keep]
        error = residual.abs().max().item()
        history.append(error.hex())
        print('residual',error,flush=True)
        if error<3e-12:
            break
        J = jac(net,reads,mask)[keep]
        delta = torch.zeros(len(mask),dtype=torch.double)
        delta[mask] = torch.linalg.lstsq(J,residual,driver='gels').solution
        with torch.no_grad():
            for p,h in zip(net.parameters(),delta.split([p.numel() for p in net.parameters()]),strict=True):
                p.add_(h.view_as(p))
    check(error<3e-12,'No accurate write')
    rebuilt,reverse = reopen(net.export()),reopen(initial)
    check(lock(rebuilt)==lock(reverse)==lock(open_parent()),'Protected coefficients')
    check(read(rebuilt)==prior+[proposal] and instructions(reverse,21)==prior and
          reverse.export()==initial,'Round trip')
    return dict(ancestor=ident(initial),installed=ident(net.export()),locked=lock(net),
                earlier=ident(prior),write=ident(proposal),residuals=history,
                rollback=ident(reverse.export()),diagnosis=report)
