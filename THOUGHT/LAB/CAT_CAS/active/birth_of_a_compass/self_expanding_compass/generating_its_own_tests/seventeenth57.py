"""Create a fresh readout by reversible intervention in a saturated aperture.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from source57 import require,HERE,pin,base,fetch,seal,sources,PREVIOUS

import sixteenth56 as prior
from sixteenth56 import m,w,torch,vector,mask,reopen,verify,digits,read_slot,atlas,stack
from space53 import choose

def positions(n):
    require(2<=n<=12,"size")
    return list(range(8+4*n))+list(range(60,64))


def previous():
    return prior.base.fetch("reader55")[0]["writer"]["addresses"]


def prompts():
    return w.random_phasors(64,32,m.SEED+17)


def prior_rows(net,addr):
    return prior.matrix(net,previous(),addr)


def cut(i):
    # A reproducible family of interventions, independent of payload bytes.
    if i==0:
        return torch.zeros(1024,dtype=torch.bool)
    if 1<=i<=4:
        return torch.arange(1024)//256==i-1
    if 5<=i<=8:
        return torch.arange(1024)//4%4==i-5
    return torch.rand(1024,generator=torch.Generator().manual_seed(m.SEED+57*i))<0.25


def probe(net,i,jacobian=False):
    # Operate on a reversible copy. The input/output network stays immutable.
    snapshot = net.export()
    model = reopen(snapshot)
    allowed = mask(model)
    theta = vector(model)
    discount = cut(i)
    saved = theta[allowed].clone()
    require(len(saved)==len(discount),"mask")
    theta[allowed] = saved.masked_fill(discount,0)
    m.write(model,theta)
    try:
        if jacobian:
            # Chain rule for the zeroed entries.
            j = w.vmap_jacobian_wide(model,prompts(),0).detach()[:,allowed]
            j[:,discount] = 0.
            return j
        with torch.no_grad():
            return w.observe_wide_view(model,prompts(),0).detach()
    finally:
        theta[allowed] = saved
        m.write(model,theta)
        require(model.export()==snapshot==net.export(),"disturbance")


def select(net,addr,n):
    ids = positions(n)
    locked = prior_rows(net,addr)
    require(m.rank(locked)==len(locked)==952,"dependency")
    groups,ranks,accepted = [],[],[]
    # Try a free read, then omit a projection pair or one coordinate of
    # each head. Greedy by standalone rank, then added rank.
    options = [probe(net,i,True) for i in range(10)]
    single = [m.rank(torch.cat([locked,j])) for j in options]
    order = sorted(range(len(options)),key=lambda i:(-single[i],int(cut(i).sum()),i))
    for i in order:
        rank = m.rank(torch.cat([locked,*groups,options[i]]))
        if rank<=max([952,*ranks]):
            continue
        ranks.append(rank)
        groups.append(options[i])
        accepted.append(i)
        if rank>=len(locked)+len(ids):
            return dict(probes=accepted,ranks=ranks,single=single,
                        indices=choose(locked,torch.cat(groups),len(ids)))
    raise ValueError("no space")


def matrix(net,old,new):
    extra = torch.cat([probe(net,i,True) for i in new["probes"]])
    return torch.cat((prior_rows(net,old),extra[new["indices"]]))


def protect(net,old):
    return torch.cat((prior.protect(net,previous()),prior.observe(net,old)))


@torch.no_grad()
def observe(net,new):
    return torch.cat([probe(net,i) for i in new["probes"]])[new["indices"]]


def unpack(obj,parent,params):
    old = parent["addresses"]
    original,net = reopen(parent["weights"]),reopen(obj["weights"])
    require(obj["parent"]==m.ident(original.export())==parent["state"] and
            m.ident(net.export())==obj["state"],"weight digest")
    verify(net,original,params[0][2],obj["journal"])
    require(float((protect(net,old)-protect(original,old)).abs().max())<3e-12,"lost readout")
    def parent_read(z):
        vec = (prior.observe(z,old)-prior.observe(m.extend(m.project(z)),old))*3/m.live.UNIT
        raw = [0.]*64
        for i,x in zip(prior.positions(parent['size']),vec.tolist(),strict=True):
            raw[i] = x
        return m.read(56,raw)
    require(parent_read(net)==parent_read(original),"parent drift")
    ids = positions(obj["size"])
    new = select(original,old,obj["size"])
    require(new==obj["addresses"],"address drift")
    values = (observe(net,new)-observe(m.extend(m.project(net)),new))*3/m.live.UNIT
    raw = [0.]*64
    for i,x in zip(ids,values.tolist(),strict=True):
        # Nearest member of a four-level cyclic lattice.
        raw[i] = round(x)%4 + (x-round(x))
    return m.read(57,raw)


def write(program,parent,params):
    ids = positions(len(program))
    old = parent["addresses"]
    original = reopen(parent["weights"])
    net = reopen(original.export())
    allowed = mask(net)
    before = vector(net)[allowed]
    new = select(original,old,len(program))
    code = torch.tensor(digits(57,program),dtype=torch.double)[ids]
    origin = observe(m.extend(m.project(original)),new)
    unit = m.live.UNIT/3
    home = (observe(original,new)-origin)/unit
    delta = (code+4*torch.round((home-code)/4))*unit
    target = torch.cat((protect(original,old),origin+delta))
    ranks,errors = [],[]
    for _ in range(12):
        gap = target-torch.cat((protect(net,old),observe(net,new)))
        peak = float(gap.abs().max())
        errors.append(peak.hex())
        if peak<3e-12:
            break
        j = matrix(net,old,new)
        ranks.append(m.rank(j))
        require(ranks[-1]==len(j)==952+len(ids),"rank loss")
        theta = vector(net)
        theta[allowed] += torch.linalg.lstsq(j,gap,driver="gels").solution
        m.write(net,theta)
    else:
        raise ValueError("failed convergence")
    obj = dict(size=len(program),parent=parent["state"],weights=net.export(),state=m.ident(net.export()),ranks=ranks,
               addresses=new,errors=errors,changed=int((vector(net)[allowed]!=before).sum()),
               allowed=int(allowed.sum()),journal=before.numpy().astype("<f8").tobytes().hex())
    require(unpack(obj,parent,params)==program,"payload")
    try:
        unpack(dict(obj,weights=parent["weights"],state=parent["state"]),parent,params)
    except (ValueError,TypeError,AssertionError,RuntimeError):
        return obj
    raise ValueError("stale state accepted")


def load():
    *config,ref = prior.load()
    old,sha = base.fetch("reader56")
    obj,tag = fetch("reader57")
    require(sha==ref==PREVIOUS==obj["source"] and obj["files"]==sources()
            and obj["writer_code"]==pin(HERE/"seventeenth57.py"),"source drift")
    plan = unpack(obj["writer"],old["writer"],config[-1])
    from induct57 import decode
    return decode(plan),*config,tag


def record(mode):
    *config,ref = prior.load()
    old,tag = base.fetch("reader56")
    study,key = fetch("school57")
    require(tag==ref==PREVIOUS==study["reader"] and study["inputs"]==sources(),"bad lesson")
    program = study["study"]["program"]
    writer = write(program,old["writer"],config[-1])
    print("program",program,"found",writer["addresses"]["ranks"],"solves",writer["ranks"],
          "changed",writer["changed"],writer["allowed"],flush=True)
    seal("reader57",dict(source=ref,files=sources(),lesson=key,writer=writer,
                        writer_code=pin(HERE/"seventeenth57.py")),mode)


if __name__=="__main__":
    record(sys.argv[1])
