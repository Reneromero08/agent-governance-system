"""Carry an unpadded instruction using the inherited rotation selector and exact rollback.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid chronologies, reassembled words, erasures and synthetic interventions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run54.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how to schedule measurements before committing to a law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from source54 import require,HERE,pin,base,fetch,seal,sources,PREVIOUS
from invent54 import decode
import thirteenth53 as prior
from thirteenth53 import m,w,torch,vector,mask,reopen,verify,digits,read_slot,atlas,stack
from space53 import choose

LENGTH = 7
IDS = list(range(8+4*LENGTH))+list(range(60,64))


def prompts():
    return w.random_phasors(64,32,m.SEED+14)


def prior_rows(net,addr):
    return stack(net,addr["shifts"],addr["indices"])


def select(net,addr):
    allowed = mask(net)
    locked = prior_rows(net,addr)
    require(m.rank(locked)==len(locked)==832,"dependency")
    groups,shifts,ranks = [],[],[]
    x = prompts()
    for k in range(net.d):
        i = (k+1+addr["shifts"][-1])%net.d
        shifts.append(i)
        groups.append(w.vmap_jacobian_wide(net,x,i).detach()[:,allowed])
        ranks.append(m.rank(torch.cat([locked,*groups])))
        if ranks[-1]>=len(locked)+len(IDS):
            return dict(shifts=shifts,ranks=ranks,indices=choose(locked,torch.cat(groups),len(IDS)))
    raise ValueError("no space")


def matrix(net,old,new):
    allowed = mask(net)
    x = prompts()
    extra = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,allowed] for i in new["shifts"]])
    return torch.cat((prior_rows(net,old),extra[new["indices"]]))


def protect(net,old):
    return torch.cat((prior.protect(net),atlas(net,old)))


@torch.no_grad()
def observe(net,new):
    x = prompts()
    return torch.cat([w.observe_wide_view(net,x,i) for i in new["shifts"]])[new["indices"]]


def unpack(obj,parent,params):
    old = parent["addresses"]
    original,net = reopen(parent["weights"]),reopen(obj["weights"])
    require(obj["parent"]==m.ident(original.export())==parent["state"] and
            m.ident(net.export())==obj["state"],"weight digest")
    verify(net,original,params[0][2],obj["journal"])
    require(float((protect(net,old)-protect(original,old)).abs().max())<3e-12,"lost readout")
    require(read_slot(net,53,lambda r:atlas(r,old))==read_slot(original,53,lambda r:atlas(r,old)),
            "parent drift")
    new = select(original,old)
    require(new==obj["addresses"],"address drift")
    values = (observe(net,new)-observe(m.extend(m.project(net)),new))*3/m.live.UNIT
    raw = [0.]*64
    for i,x in zip(IDS,values.tolist(),strict=True):
        raw[i] = x
    return decode(m.read(54,raw))


def write(program,parent,params):
    require(len(program)==LENGTH,"message")
    old = parent["addresses"]
    original = reopen(parent["weights"])
    net = reopen(original.export())
    allowed = mask(net)
    before = vector(net)[allowed]
    new = select(original,old)
    delta = torch.tensor(digits(54,program),dtype=torch.double)[IDS]*m.live.UNIT/3
    target = torch.cat((protect(original,old),observe(m.extend(m.project(original)),new)+delta))
    ranks,errors = [],[]
    for _ in range(12):
        gap = target-torch.cat((protect(net,old),observe(net,new)))
        peak = float(gap.abs().max())
        errors.append(peak.hex())
        if peak<3e-12:
            break
        j = matrix(net,old,new)
        ranks.append(m.rank(j))
        require(ranks[-1]==len(j)==832+len(IDS),"rank loss")
        theta = vector(net)
        theta[allowed] += torch.linalg.lstsq(j,gap,driver="gels").solution
        m.write(net,theta)
    else:
        raise ValueError("failed convergence")
    obj = dict(parent=parent["state"],weights=net.export(),state=m.ident(net.export()),ranks=ranks,
               addresses=new,errors=errors,changed=int((vector(net)[allowed]!=before).sum()),
               allowed=int(allowed.sum()),journal=before.numpy().astype("<f8").tobytes().hex())
    require(unpack(obj,parent,params)==decode(program),"payload")
    try:
        unpack(dict(obj,weights=parent["weights"],state=parent["state"]),parent,params)
    except (ValueError,TypeError,AssertionError,RuntimeError):
        return obj
    raise ValueError("stale state accepted")


def load():
    *config,ref = prior.load()
    old,sha = base.fetch("reader53")
    obj,tag = fetch("reader54")
    require(sha==ref==PREVIOUS==obj["source"] and obj["files"]==sources()
            and obj["writer_code"]==pin(HERE/"fourteenth54.py"),"source drift")
    plan = unpack(obj["writer"],old["writer"],config[-1])
    return plan,*config,tag


def record(mode):
    *config,ref = prior.load()
    old,tag = base.fetch("reader53")
    study,key = fetch("school54")
    require(tag==ref==PREVIOUS==study["reader"] and study["inputs"]==sources(),"bad lesson")
    program = study["study"]["program"]
    writer = write(program,old["writer"],config[-1])
    print("program",program,"found",writer["addresses"]["ranks"],"solves",writer["ranks"],
          "changed",writer["changed"],writer["allowed"],flush=True)
    seal("reader54",dict(source=ref,files=sources(),lesson=key,writer=writer,
                        writer_code=pin(HERE/"fourteenth54.py")),mode)


if __name__=="__main__":
    record(sys.argv[1])
