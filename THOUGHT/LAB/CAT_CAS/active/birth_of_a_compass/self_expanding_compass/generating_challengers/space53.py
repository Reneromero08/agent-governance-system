"""Conditional rank discovery. Search the parent geometry without any payload input.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from source53 import require
from twelfth52 import m,w,torch,mask,parent
import twelfth52 as prior


def choose(a,b,n=64):
    # Reorthogonalization and explicit masking adapted from OpenCode Go Flash.
    require(a.ndim==b.ndim==2 and a.shape[1]==b.shape[1] and a.dtype==b.dtype==torch.double
            and 0<n<=len(b) and a.device==b.device,"incompatible matrices")
    protected = torch.linalg.qr(a.T,mode="reduced").Q
    pending = b.clone()
    for _ in range(2):
        pending -= (pending@protected)@protected.T
    ids = []
    used = torch.zeros(len(b),dtype=torch.bool,device=b.device)
    for _ in range(n):
        norms = pending.square().sum(dim=1).masked_fill(used,-torch.inf)
        i = int(torch.argmax(norms))
        require(torch.isfinite(norms[i]) and float(norms[i])>1e-20 and i not in ids,"dependent bank")
        ids.append(i)
        used[i] = True
        row = pending[i].clone()
        for _ in range(2):
            row -= protected@(protected.T@row)
        require(float(row.norm())>1e-10,"lost norm")
        row /= row.norm()
        protected = torch.cat((protected,row[:,None]),dim=1)
        for _ in range(2):
            pending -= (pending@row).unsqueeze(1)*row
    raw = torch.cat((a,b[ids]))
    require(m.rank(raw)==len(raw),"selected raw rows")
    return ids


def witness(a,b,g):
    j = torch.cat((a,b))
    y = torch.cat((g.new_zeros(len(a)),g))
    u,s,_ = torch.linalg.svd(j,full_matrices=True)
    rank = int((s>1e-10).sum())
    residual = float((u[:,rank:].T@y).norm())
    norm = float(y.norm())
    return rank,residual,residual/norm if norm else 0.0


def legacy():
    return m.views()+[f() for f in (parent.view,parent.fourth,parent.fifth,parent.sixth,
                      parent.seventh,parent.eighth,parent.ninth,parent.tenth,parent.eleventh,
                      prior.twelfth)]


def inputs():
    return w.random_phasors(64,32,m.SEED+13)


def stack(net,shifts,indices=None):
    allowed = mask(net)
    def get(x,i):
        return w.vmap_jacobian_wide(net,x,i).detach()[:,allowed]
    a = torch.cat([get(x,i) for x,i in legacy()])
    x = inputs()
    b = torch.cat([get(x,i) for i in shifts])
    return torch.cat((a,b if indices is None else b[indices]))


def chart(net):
    """Select before observing either target or any fresh data."""
    allowed = mask(net)
    old = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,allowed] for x,i in legacy()])
    require(m.rank(old)==len(old)==768,"old directions")
    x = inputs()
    bank,shifts,ranks = [],[],[]
    for index in range(net.d):
        shift = (13+index)%net.d
        shifts.append(shift)
        bank.append(w.vmap_jacobian_wide(net,x,shift).detach()[:,allowed])
        ranks.append(m.rank(torch.cat([old,*bank])))
        if ranks[-1]>=len(old)+64:
            picks = choose(old,torch.cat(bank))
            return dict(shifts=shifts,ranks=ranks,indices=picks)
    raise ValueError("insufficient directions across all rotations")


@torch.no_grad()
def atlas(net,addresses):
    x = inputs()
    return torch.cat([w.observe_wide_view(net,x,i) for i in addresses["shifts"]])[addresses["indices"]]
