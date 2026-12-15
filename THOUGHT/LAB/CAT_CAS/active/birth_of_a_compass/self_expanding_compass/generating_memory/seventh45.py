"""A seventh EIGEN_BUDDY instruction with numerical and semantic retention checks.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from link45 import previous, require
from inherit44 import (parent, cold, m, w, torch, mask, vector, verify, reopen,
                       read_slot, digits, old_views, view, fourth, fifth, sixth, response)
from memory45 import decode


def lineage():
    src = parent()
    writer = previous()
    edit = cold(writer,src)
    return writer,edit,src[1],src[-1]


def seventh():
    return w.random_phasors(64,32,m.SEED+7),7


@torch.no_grad()
def output(net):
    return w.observe_wide_view(net,*seventh())


def preserve(net):
    return torch.cat((old_views(net),response(net)))


def recover(obj, base):
    writer,_,policy,_ = base
    net,old = reopen(obj["weights"]),reopen(writer["weights"])
    require(obj["parent"] == writer["state"] == m.ident(old.export()) and
            obj["state"] == m.ident(net.export()),"state")
    verify(net,old,policy,obj["journal"])
    require(float((preserve(net)-preserve(old)).abs().max())<3e-12,"changed earlier views")
    require(read_slot(net,45,response)==read_slot(old,45,response),"lost filter")
    return decode(read_slot(net,46,output))


def save(raw, base):
    writer = base[0]
    old = reopen(writer["weights"])
    net = reopen(old.export())
    enabled = mask(net)
    original = vector(old)[enabled]
    value = torch.tensor(digits(46,raw),dtype=torch.double)*m.live.UNIT/3
    target = torch.cat((preserve(old),output(m.extend(m.project(old)))+value))
    ranks = []
    for _ in range(12):
        gap = target-torch.cat((preserve(net),output(net)))
        if float(gap.abs().max()) < 3e-12:
            break
        channels = m.views()+[view(),fourth(),fifth(),sixth(),seventh()]
        jac = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,enabled] for x,i in channels])
        ranks.append(m.rank(jac))
        require(ranks[-1]==448,"seventh view rank")
        v = vector(net)
        v[enabled] += torch.linalg.lstsq(jac,gap,driver="gels").solution
        m.write(net,v)
    else:
        raise ValueError("write failed")
    obj = dict(parent=writer["state"],state=m.ident(net.export()),weights=net.export(),
               journal=original.numpy().astype("<f8").tobytes().hex(),ranks=ranks,
               changed=int((vector(net)[enabled]!=original).sum()),allowed=int(enabled.sum()))
    require(recover(obj,base)==decode(raw),"failed to recover")
    blank = dict(obj,weights=writer["weights"],state=writer["state"])
    try:
        recover(blank,base)
    except (ValueError,RuntimeError,AssertionError,TypeError):
        return obj
    raise ValueError("stale neural code")
