"""Reversibly write the selected refutation program into the eighth neural view.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from links47 import HERE,old,fetch,pin,seal,require,LESSON,instructions
from fit47 import files
from rivals47 import decode
from seventh45 import (m,w,torch,verify,vector,mask,reopen,read_slot,digits,view,fourth,
                       fifth,sixth,seventh,preserve,output)
from inherit44 import response

PARENT = "0cf1d18c5d4b90e5ab5fceb759ed3271da662d7b3351e6330a2d88cb10c862e6"


def eighth():
    return w.random_phasors(64,32,m.SEED+8),8


@torch.no_grad()
def readout(net):
    return w.observe_wide_view(net,*eighth())


def protect(net):
    return torch.cat((preserve(net),output(net)))


def unpack(obj,prior,base):
    parent = reopen(prior["weights"])
    net = reopen(obj["weights"])
    require(m.ident(parent.export())==obj["parent"]==prior["state"] and
            m.ident(net.export())==obj["state"],"state changed")
    verify(net,parent,base[2],obj["journal"])
    require(float((protect(net)-protect(parent)).abs().max())<3e-12,"altered ancestor")
    for k,fn in ((45,response),(46,output)):
        require(read_slot(net,k,fn)==read_slot(parent,k,fn),"lost a lower program")
    return decode(read_slot(net,47,readout))


def write(plan,prior,base):
    parent = reopen(prior["weights"])
    net = reopen(parent.export())
    allowed = mask(net)
    before = vector(parent)[allowed]
    target_value = torch.tensor(digits(47,list(plan)),dtype=torch.double)*m.live.UNIT/3
    goal = torch.cat((protect(parent),readout(m.extend(m.project(parent)))+target_value))
    ranks = []
    for _ in range(12):
        gap = goal-torch.cat((protect(net),readout(net)))
        if float(gap.abs().max())<3e-12:
            break
        taps = m.views()+[view(),fourth(),fifth(),sixth(),seventh(),eighth()]
        matrix = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,allowed] for x,i in taps])
        ranks.append(m.rank(matrix))
        require(ranks[-1]==512,"insufficient independent directions")
        state = vector(net)
        state[allowed] += torch.linalg.lstsq(matrix,gap,driver="gels").solution
        m.write(net,state)
    else:
        raise ValueError("eighth write did not converge")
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
    prior,ref = old("reader45")
    obj,sha = fetch("reader47")
    require(ref==PARENT==obj["parent"] and obj["writer_code"]==pin(HERE/"eighth47.py")
            and obj["inputs"]==files() and obj["lesson"]==LESSON,"ancestor drift")
    params = instructions()
    return unpack(obj["writer"],prior["writer"],params[0]),params,sha


def install(mode):
    prior,ref = old("reader45")
    lesson,tag = fetch("practice47")
    require(PARENT==ref and lesson["inputs"]==files() and lesson["lesson"]==LESSON,"wrong lesson")
    params = instructions()
    plan = lesson["program"]["winner"]
    writer = write(plan,prior["writer"],params[0])
    print(plan,writer["ranks"],writer["changed"],writer["allowed"],flush=True)
    seal("reader47",dict(parent=ref,course=tag,writer=writer,lesson=LESSON,inputs=files(),
                         writer_code=pin(HERE/"eighth47.py")),mode)


if __name__=="__main__":
    install(sys.argv[1])
