"""Write only the learned promotion threshold. No discovered period enters the reader.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from blind50 import HERE,earlier,fetch,pin,seal,require,PREV,lineage
from fit50 import sources
from tenth49 import (m,w,torch,verify,vector,mask,reopen,read_slot,digits,view,fourth,
                     fifth,sixth,seventh,eighth,ninth,tenth,response,output,earlier as seventh_read,
                     last as ninth_read,protect as old_views,readout as last)


def eleventh():
    return w.random_phasors(64,32,m.SEED+11),11


@torch.no_grad()
def readout(net):
    return w.observe_wide_view(net,*eleventh())


def protect(net):
    return torch.cat((old_views(net),last(net)))


def decode(raw):
    level, = raw
    require(0<level<256,"invalid level")
    return level


def unpack(obj,prior,base):
    parent,net = reopen(prior["weights"]),reopen(obj["weights"])
    require(m.ident(parent.export())==obj["parent"]==prior["state"] and
            m.ident(net.export())==obj["state"],"state changed")
    verify(net,parent,base[2],obj["journal"])
    require(float((protect(net)-protect(parent)).abs().max())<3e-12,"lost earlier channels")
    for k,fn in ((45,response),(46,output),(47,seventh_read),(48,ninth_read),(49,last)):
        require(read_slot(net,k,fn)==read_slot(parent,k,fn),"lost inherited instruction")
    return decode(read_slot(net,50,readout))


def write(message,prior,base):
    parent = reopen(prior["weights"])
    net = reopen(parent.export())
    allowed = mask(net)
    before = vector(parent)[allowed]
    delta = torch.tensor(digits(50,list(message)),dtype=torch.double)*m.live.UNIT/3
    goal = torch.cat((protect(parent),readout(m.extend(m.project(parent)))+delta))
    taps = m.views()+[view(),fourth(),fifth(),sixth(),seventh(),eighth(),ninth(),tenth(),eleventh()]
    ranks = []
    for _ in range(12):
        gap = goal-torch.cat((protect(net),readout(net)))
        if float(gap.abs().max())<3e-12:
            break
        matrix = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,allowed] for x,i in taps])
        ranks.append(m.rank(matrix))
        require(ranks[-1]==704,"insufficient independent directions")
        state = vector(net)
        state[allowed] += torch.linalg.lstsq(matrix,gap,driver="gels").solution
        m.write(net,state)
    else:
        raise ValueError("threshold write did not converge")
    obj = dict(parent=prior["state"],weights=net.export(),state=m.ident(net.export()),
               ranks=ranks,changed=int((vector(net)[allowed]!=before).sum()),
               journal=before.numpy().astype("<f8").tobytes().hex(),allowed=int(allowed.sum()))
    require(unpack(obj,prior,base)==decode(message),"threshold damaged")
    try:
        unpack(dict(obj,weights=prior["weights"],state=prior["state"]),prior,base)
    except (ValueError,TypeError,AssertionError,RuntimeError):
        return obj
    raise ValueError("stale weights")


def load():
    feature,learner,plan,params = lineage()
    prior,ref = earlier("reader49")
    obj,sha = fetch("reader50")
    require(ref==PREV==obj["source"] and obj["writer_code"]==pin(HERE/"eleventh50.py") and
            obj["files"]==sources(),"ancestor drift")
    return unpack(obj["writer"],prior["writer"],params[0]),feature,learner,plan,params,sha


def record(mode):
    _,_,_,params = lineage()
    prior,ref = earlier("reader49")
    obj,tag = fetch("school50")
    require(ref==PREV==obj["source"] and obj["files"]==sources(),"lesson drift")
    msg = obj["study"]["message"][:1]
    writer = write(msg,prior["writer"],params[0])
    print(msg,writer["ranks"],writer["changed"],writer["allowed"])
    seal("reader50",dict(writer=writer,source=ref,files=sources(),
                         writer_code=pin(HERE/"eleventh50.py"),lesson=tag),mode)


if __name__=="__main__":
    record(sys.argv[1])
