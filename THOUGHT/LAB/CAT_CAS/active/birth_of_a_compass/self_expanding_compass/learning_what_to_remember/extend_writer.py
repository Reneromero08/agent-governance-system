"""Test the old numerical rank, then offer one more four-channel attention head.

FRAME: bridge
CONSTRUCTION INPUTS: proposed instruction, inherited responses and measured available rank
VERIFICATION INPUTS: restricted update, parent projection and cold readout from the new weights
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from evidence import check,ident,digest
from short_write import (torch,live,parent,w,read,decode,address,prepare,jac,
                         windows,WIDTH,reopen,open_parent,digits)

DIM = 28
SEED = 603041


def rank(J):
    return int((torch.linalg.svdvals(J)>1.e-10).sum().item())


def diagnose(net,reader,code):
    check(len(reader)==23 and read(net)==reader,'Different ancestry')
    reads,mask,_ = prepare(net,23,code)
    keep = list(range(21*WIDTH))+[21*WIDTH+j for j in address(22,len(reader[-1]))]
    desired = [22*WIDTH+j for j in address(23,len(code))]
    J = jac(net,reads,mask)
    old = rank(J[keep])
    both = rank(J[keep+desired])
    return dict(reserved=len(keep),rank=old,required=len(desired),available=both-old,
                combined=both,allowed=int(mask.sum()))


def fresh():
    return w.WidenedAperture(d=DIM,heads=DIM//4).eval()


def rect(tensor):
    return tuple(slice(0,n) for n in tensor.shape)


@torch.no_grad()
def widen(net):
    # Same block geometry as Neon's 16 to 24 lift, starting from the
    # actual trained 24 channels. Old prompts cannot drive the new ones.
    check(net.d==24,'Different parent')
    g = torch.Generator().manual_seed(SEED)
    large = fresh()
    previous = net.state_dict()
    for name,dst in large.state_dict().items():
        old = previous[name]
        dst.zero_()
        dst[rect(old)].copy_(old)
        if '.attn.' in name:
            extra = dst[:,24:]
        elif name=='head.weight':
            extra = dst[:,48:]
        elif '.phase.' in name:
            dst[...,24:].fill_(0.1)
            continue
        else:
            check(dst.shape==old.shape,'Changed scalar shape')
            continue
        extra.copy_(torch.randn(extra.shape,generator=g,dtype=dst.dtype)*0.05)
    return large


@torch.no_grad()
def projection(net):
    # Project the actual trained weights. No parent packet needed.
    prev = w.WidenedAperture(d=24,heads=6).eval()
    for name,dst in prev.state_dict().items():
        dst.copy_(net.state_dict()[name][rect(dst)])
    return prev


def rights(net):
    allowed = []
    for name,p in net.named_parameters():
        free = torch.zeros_like(p,dtype=torch.bool)
        if '.attn.' in name:
            free[:,24:] = True
        allowed.append(free.flatten())
    return torch.cat(allowed)


def locked(net):
    m = rights(net)
    p = torch.cat([q.detach().flatten() for q in net.parameters()])
    return digest(p[~m].numpy().astype('<f8').tobytes())


@torch.no_grad()
def recover(weights):
    net = fresh()
    check(net.state_dict().keys()==weights.keys(),'Unknown data')
    for name,dst in net.state_dict().items():
        a = parent.np.frombuffer(bytes.fromhex(weights[name]),dtype='<f8').copy()
        check(parent.np.isfinite(a).all() and a.size==dst.numel(),'Damaged weights')
        dst.copy_(torch.from_numpy(a).view_as(dst))
    check(net.export()==weights,'Non-canonical encoding')
    return net


def prompt():
    return w.random_phasors(WIDTH,DIM,807172)


@torch.no_grad()
def readout(net):
    prev = projection(net)
    base = widen(prev)
    check(locked(net)==locked(base),'Illegal weight change')
    x = prompt()
    diff = w.observe_wide_view(net,x)-w.observe_wide_view(base,x)
    return read(prev)+[decode(23,(diff*3/live.UNIT).tolist())]


@torch.no_grad()
def first_responses(after):
    # These fixtures reopen a version-locked proof and are checked
    # in the matching historical process, separate from live writing.
    legacy,pieces = parent.legacy()
    ref = live.Aperture.reopen(legacy)
    y = torch.cat([live.access.observe(ref,x,v) for v,x in pieces])
    z = torch.cat([w.observe_legacy_view(after,x,v) for v,x in pieces])
    e = float((y-z).abs().max())
    check(len(y)==1325 and e<3e-12,'Original responses moved')
    return [len(y),e.hex()]


@torch.no_grad()
def retained(before,after):
    old = windows(22)
    actual = []
    for shift,x in old:
        pad = torch.zeros(len(x),x.size(1),DIM-24,dtype=x.dtype)
        feat = after.core(torch.cat((x,pad),dim=-1))[0][:,-1,:]
        check(not feat[:,24:].count_nonzero(),'New features active in old view')
        view = torch.roll(feat[:,:24],shifts=shift,dims=-1)
        actual.append(torch.view_as_real(view).reshape(len(x),48)@after.head.weight[:,:48].T)
    raw = parent.fresh_read(before,old)
    delta = (raw-torch.cat(actual).flatten()).abs()
    e = float(delta.max())
    check(len(raw)==1408 and e<3e-12,'Earlier responses moved')
    return [len(raw),e.hex()]


def write(parent_net,reader,code):
    diagnosis = diagnose(parent_net,reader,code)
    check(diagnosis['available']<diagnosis['required'],'No cause to grow')
    original = parent_net.export()
    net = widen(parent_net)
    guard = locked(net)
    allowed = rights(net)
    x = prompt()
    positions = address(23,len(code))
    with torch.no_grad():
        target = w.observe_wide_view(net,x)
        target += torch.tensor(digits(23,code),dtype=torch.double)*live.UNIT/3
    steps = []
    for _ in range(8):
        with torch.no_grad():
            error = (target-w.observe_wide_view(net,x))[positions]
        residual = float(error.abs().max())
        steps.append(residual.hex())
        if residual<3.e-12:
            break
        J = w.vmap_jacobian_wide(net,x).detach()[positions][:,allowed]
        check(rank(J)==len(positions),'Underdetermined slot')
        update = torch.zeros(len(allowed),dtype=torch.double)
        update[allowed] = torch.linalg.lstsq(J,error,driver='gels').solution
        with torch.no_grad():
            for p,h in zip(net.parameters(),update.split([p.numel() for p in net.parameters()]),strict=True):
                p.add_(h.view_as(p))
    check(residual<3.e-12 and locked(net)==guard,'Faulty write')
    opened = recover(net.export())
    back = projection(opened)
    check(back.export()==original==parent_net.export() and readout(opened)==reader+[code],
          'Wrong instruction or rollback')
    audit = retained(back,opened)
    report = dict(diagnosis=diagnosis,owner=guard,previous=ident(original),added=DIM-24,
                  allowed=int(allowed.sum()),positions=positions,phases=steps,retained=audit,
                  state=ident(opened.export()),rollback=ident(back.export()),
                  before=sum(p.numel() for p in back.parameters()),after=len(allowed))
    print('write',report,flush=True)
    return opened,report
