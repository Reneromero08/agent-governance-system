"""A reversible extension of the protected writer for subsequent search edits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from probe_history import check,source,ident
from recover_view import THIRD,recover_reader
from third_slot import slots,decode
from native_store import (torch,w,live,parent,WIDTH,open_parent,reopen,lock,digits,unpack)

check(source('../learning_to_turn_the_frame/third_slot.py',
             '../learning_to_turn_the_frame/recover_view.py',
             '../learning_to_bound_search/native_store.py',
             '../learning_to_bound_search/trees.py')=={
    '../learning_to_turn_the_frame/third_slot.py':'1dd8c3a20b1f69b1eda0a0d629071fe32f9284d831c3ded8ab4198301bc69ca2',
    '../learning_to_turn_the_frame/recover_view.py':'bfc77083c5374b53605db5f488b99a697e2b3d52a5d9e41be268541985fe1d12',
    '../learning_to_bound_search/native_store.py':'9e2da19a8dccd567e20ef7ef1028aeb716e4a16adf8e7ff3ee0b7dd6ca9ef5c6',
    '../learning_to_bound_search/trees.py':'b4c7239eb1f7d77ed070f57f00e82e13187fe433229787afc7c74e6b48e6184c'},
    'Parent changed')


def windows(stage):
    return slots()+[(i,w.random_phasors(WIDTH,24,807150+i)) for i in range(3,stage)]


@torch.no_grad()
def instructions(model,stage):
    inherited = list(decode(model))
    base = open_parent()
    for j,window in enumerate(windows(stage)[3:],4):
        x = parent.fresh_read(model,[window])-parent.fresh_read(base,[window])
        a = x*3/live.UNIT
        check((a-a.round()).abs().max().item()<.005,'Noisy slot')
        inherited.append(unpack(j,a.round().int().tolist()))
    return inherited


def install(net,stage,proposal):
    before = net.export()
    carried = instructions(net,stage-1)
    check(all(carried) and len(carried)==stage,'Broken ancestry')
    reads = windows(stage)
    mask = torch.cat([torch.arange(p.numel())%24>=16
                      if '.attn.' in name and p.shape==(24,24)
                      else torch.zeros(p.numel(),dtype=torch.bool)
                      for name,p in net.named_parameters()])
    check(mask.sum().item()==1536,'Write rights')
    with torch.no_grad():
        goal = parent.fresh_read(net,reads).clone()
        goal[-WIDTH:] = (parent.fresh_read(open_parent(),reads[-1:])+
                         torch.tensor(digits(stage,proposal),dtype=torch.double)*live.UNIT/3)
    history = []
    for _ in range(8):
        with torch.no_grad():
            residual = goal-parent.fresh_read(net,reads)
        error = residual.abs().max().item()
        history.append(error.hex())
        if error<3e-12:
            break
        J = torch.cat([w.vmap_jacobian_wide(net,x,v) for v,x in reads]).detach()[:,mask]
        gram = J@J.T
        gram.diagonal().add_(gram.diagonal().mean()*1.e-12)
        delta = torch.zeros(len(mask),dtype=torch.double)
        delta[mask] = J.T@torch.linalg.solve(gram,residual)
        with torch.no_grad():
            for p,h in zip(net.parameters(),delta.split([p.numel() for p in net.parameters()]),strict=True):
                p.add_(h.view_as(p))
    check(error<3e-12,'Insufficient precision')
    rebuilt = reopen(net.export())
    reverse = reopen(before)
    check(lock(rebuilt)==lock(reverse)==lock(open_parent()),'Locked coefficients changed')
    check(instructions(rebuilt,stage)==carried+[proposal],'Instruction mismatch')
    check(instructions(reverse,stage-1)==carried,'Rollback')
    return dict(ancestor=ident(before),installed=ident(net.export()),locked=lock(rebuilt),
                earlier=ident(carried),write=ident(proposal),residuals=history,
                gradients=WIDTH*stage*(len(history)-1),rollback=ident(reverse.export()))
