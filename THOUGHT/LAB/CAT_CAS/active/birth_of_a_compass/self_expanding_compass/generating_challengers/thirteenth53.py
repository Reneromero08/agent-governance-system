"""One reversible EIGEN_BUDDY write. Transport only the three induced bytes.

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
import sys
from source53 import HERE,base,pin,fetch,seal,sources,PREVIOUS,require
import twelfth52 as prior
from twelfth52 import parent,m,w,torch,verify,vector,mask,reopen,read_slot,digits
from induct53 import decode
from space53 import chart,atlas,stack,witness


def thirteenth():
    return w.random_phasors(64,32,m.SEED+13),13


@torch.no_grad()
def observe(net):
    return w.observe_wide_view(net,*thirteenth())


def protect(net):
    return torch.cat((prior.protect(net),prior.observe(net)))


def unpack(obj,old,params):
    net,original = reopen(obj["weights"]),reopen(old["weights"])
    require(m.ident(original.export())==old["state"]==obj["parent"] and
            m.ident(net.export())==obj["state"],"bad state")
    verify(net,original,params[0][2],obj["journal"])
    require(float((protect(net)-protect(original)).abs().max())<3e-12,"parent drift")
    for k,fn in ((45,parent.response),(46,parent.output),(47,parent.seventh_read),
                 (48,parent.ninth_read),(49,parent.last),(50,parent.readout),(52,prior.observe)):
        require(read_slot(net,k,fn)==read_slot(original,k,fn),"changed legacy slot")
    addresses = chart(original)
    require(addresses==obj["addresses"],"address drift")
    return decode(read_slot(net,53,lambda x:atlas(x,addresses)))


def write(program,old,params):
    original = reopen(old["weights"])
    net = reopen(original.export())
    allowed = mask(net)
    before = vector(original)[allowed]
    addresses = chart(original)
    delta = torch.tensor(digits(53,list(program)),dtype=torch.double)*m.live.UNIT/3
    default = m.extend(m.project(original))
    raw = stack(original,[13])
    proof = witness(raw[:-64],raw[-64:],observe(default)+delta-observe(original))
    print("one rotation",proof,"selected",addresses["ranks"],flush=True)
    require(proof[0]<832 and proof[1]>3e-12*(832**.5),"missing local obstruction")
    target = torch.cat((protect(original),atlas(default,addresses)+delta))
    ranks = []
    errors = []
    for _ in range(12):
        gap = target-torch.cat((protect(net),atlas(net,addresses)))
        errors.append(float(gap.abs().max()).hex())
        if float(gap.abs().max())<3e-12:
            break
        jac = stack(net,addresses["shifts"],addresses["indices"])
        ranks.append(m.rank(jac))
        require(ranks[-1]==832,"dependent slot")
        state = vector(net)
        state[allowed] += torch.linalg.lstsq(jac,gap,driver="gels").solution
        m.write(net,state)
    else:
        raise ValueError("write failed")
    obj = dict(parent=old["state"],weights=net.export(),state=m.ident(net.export()),ranks=ranks,
               addresses=addresses,errors=errors,obstruction=[proof[0],proof[1].hex(),proof[2].hex()],
               changed=int((vector(net)[allowed]!=before).sum()),allowed=int(allowed.sum()),
               journal=before.numpy().astype("<f8").tobytes().hex())
    require(unpack(obj,old,params)==decode(program),"drift")
    try:
        unpack(dict(obj,weights=old["weights"],state=old["state"]),old,params)
    except (ValueError,TypeError,AssertionError,RuntimeError):
        return obj
    raise ValueError("stale weights accepted")


def load():
    *config,ref = prior.load()
    old,sha = base.fetch("reader52")
    obj,tag = fetch("reader53")
    require(sha==ref==PREVIOUS==obj["source"] and obj["files"]==sources()
            and obj["writer_code"]==pins(),"source drift")
    relation = unpack(obj["writer"],old["writer"],config[-1])
    return relation,*config,tag


def pins():
    return {name:pin(HERE/name) for name in ("thirteenth53.py","space53.py")}


def record(mode):
    *config,ref = prior.load()
    old,tag = base.fetch("reader52")
    study,key = fetch("school53")
    require(tag==ref==PREVIOUS==study["reader"] and study["inputs"]==sources(),"bad lesson")
    program = study["study"]["program"]
    a,b,p,q = decode(program)
    require(b==1 and p**a==q,"not a nesting")
    writer = write(program,old["writer"],config[-1])
    print("program",program,"ranks",writer["ranks"],"changed",writer["changed"],writer["allowed"])
    seal("reader53",dict(source=ref,files=sources(),lesson=key,writer=writer,
                        writer_code=pins()),mode)


if __name__=="__main__":
    record(sys.argv[1])
