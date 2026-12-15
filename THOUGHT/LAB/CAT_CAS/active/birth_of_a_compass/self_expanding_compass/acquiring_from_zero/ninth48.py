"""Reversible ninth EIGEN_BUDDY view for the sensor and acquisition program.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from transfer48 import HERE,previous,fetch,pin,seal,require,PREV,lineage
from fit48 import sources
from buyer48 import decode
from eighth47 import (m,w,torch,verify,vector,mask,reopen,read_slot,digits,view,fourth,
                      fifth,sixth,seventh,eighth,response,output,protect as old_views,
                      readout as earlier)


def ninth():
    return w.random_phasors(64,32,m.SEED+9),9


@torch.no_grad()
def readout(net):
    return w.observe_wide_view(net,*ninth())


def protect(net):
    return torch.cat((old_views(net),earlier(net)))


def unpack(obj,prior,base):
    parent = reopen(prior["weights"])
    net = reopen(obj["weights"])
    require(m.ident(parent.export())==obj["parent"]==prior["state"] and
            m.ident(net.export())==obj["state"],"state changed")
    verify(net,parent,base[2],obj["journal"])
    require(float((protect(net)-protect(parent)).abs().max())<3e-12,"lost earlier channels")
    for k,fn in ((45,response),(46,output),(47,earlier)):
        require(read_slot(net,k,fn)==read_slot(parent,k,fn),"lost an earlier program")
    return decode(read_slot(net,48,readout))


def write(plan,prior,base):
    parent = reopen(prior["weights"])
    net = reopen(parent.export())
    allowed = mask(net)
    before = vector(parent)[allowed]
    target_value = torch.tensor(digits(48,list(plan)),dtype=torch.double)*m.live.UNIT/3
    goal = torch.cat((protect(parent),readout(m.extend(m.project(parent)))+target_value))
    ranks = []
    for _ in range(12):
        gap = goal-torch.cat((protect(net),readout(net)))
        if float(gap.abs().max())<3e-12:
            break
        taps = m.views()+[view(),fourth(),fifth(),sixth(),seventh(),eighth(),ninth()]
        matrix = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,allowed] for x,i in taps])
        ranks.append(m.rank(matrix))
        require(ranks[-1]==576,"insufficient independent directions")
        state = vector(net)
        state[allowed] += torch.linalg.lstsq(matrix,gap,driver="gels").solution
        m.write(net,state)
    else:
        raise ValueError("ninth write did not converge")
    obj = dict(parent=prior["state"],weights=net.export(),state=m.ident(net.export()),
               ranks=ranks,changed=int((vector(net)[allowed]!=before).sum()),
               journal=before.numpy().astype("<f8").tobytes().hex(),allowed=int(allowed.sum()))
    require(unpack(obj,prior,base)==decode(plan),"instruction damaged")
    try:
        unpack(dict(obj,weights=prior["weights"],state=prior["state"]),prior,base)
    except (ValueError,TypeError,AssertionError,RuntimeError):
        return obj
    raise ValueError("did not reject stale weights")



def load():
    plan,params = lineage()
    prior,ref = previous("reader47")
    obj,sha = fetch("reader48")
    require(ref==PREV==obj["source"] and obj["writer_code"]==pin(HERE/"ninth48.py") and
            obj["files"]==sources(),"ancestor drift")
    return unpack(obj["writer"],prior["writer"],params[0]),plan,params,sha


def record(mode):
    plan,params = lineage()
    prior,ref = previous("reader47")
    obj,tag = fetch("school48")
    require(ref==PREV==obj["source"] and obj["files"]==sources(),"lesson drift")
    msg = obj["lesson"]["message"]
    writer = write(msg,prior["writer"],params[0])
    print(msg,writer["ranks"],writer["changed"],writer["allowed"])
    seal("reader48",dict(writer=writer,source=ref,files=sources(),
                         writer_code=pin(HERE/"ninth48.py"),lesson=tag),mode)


if __name__=="__main__":
    record(sys.argv[1])
