"""Store only the induced measurement program. Preserve eleven existing readouts.

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from lesson52 import HERE,sources,pin,fetch,seal,previous,require,READER
import eleventh50 as parent
from eleventh50 import m,w,torch,verify,vector,mask,reopen,read_slot,digits
from family52 import decode


def twelfth():
    return w.random_phasors(64,32,m.SEED+12),12


@torch.no_grad()
def observe(net):
    return w.observe_wide_view(net,*twelfth())


def protect(net):
    return torch.cat((parent.protect(net),parent.readout(net)))


def unpack(obj,prior,base):
    net,old = reopen(obj["weights"]),reopen(prior["weights"])
    require(m.ident(old.export())==prior["state"]==obj["parent"] and
            m.ident(net.export())==obj["state"],"bad state")
    verify(net,old,base[2],obj["journal"])
    require(float((protect(net)-protect(old)).abs().max())<3e-12,"parent view changed")
    for k,fn in ((45,parent.response),(46,parent.output),(47,parent.seventh_read),
                 (48,parent.ninth_read),(49,parent.last),(50,parent.readout)):
        require(read_slot(net,k,fn)==read_slot(old,k,fn),"parent instruction changed")
    return decode(read_slot(net,52,observe))


def write(program,prior,base):
    old = reopen(prior["weights"])
    net = reopen(old.export())
    allowed = mask(net)
    before = vector(old)[allowed]
    delta = torch.tensor(digits(52,list(program)),dtype=torch.double)*m.live.UNIT/3
    target = torch.cat((protect(old),observe(m.extend(m.project(old)))+delta))
    taps = m.views()+[f() for f in (parent.view,parent.fourth,parent.fifth,parent.sixth,
                      parent.seventh,parent.eighth,parent.ninth,parent.tenth,parent.eleventh,twelfth)]
    ranks = []
    for _ in range(12):
        gap = target-torch.cat((protect(net),observe(net)))
        if float(gap.abs().max())<3e-12:
            break
        jac = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,allowed] for x,i in taps])
        ranks.append(m.rank(jac))
        require(ranks[-1]==768,"twelfth slot not independent")
        state = vector(net)
        state[allowed] += torch.linalg.lstsq(jac,gap,driver="gels").solution
        m.write(net,state)
    else:
        raise ValueError("sensor write failed")
    obj = dict(parent=prior["state"],weights=net.export(),state=m.ident(net.export()),
               ranks=ranks,changed=int((vector(net)[allowed]!=before).sum()),
               journal=before.numpy().astype("<f8").tobytes().hex(),allowed=int(allowed.sum()))
    require(unpack(obj,prior,base)==decode(program),"program drift")
    try:
        unpack(dict(obj,weights=prior["weights"],state=prior["state"]),prior,base)
    except (ValueError,TypeError,AssertionError,RuntimeError):
        return obj
    raise ValueError("stale weights accepted")


def load():
    level,feature,learner,plan,params,ref = parent.load()
    prior,sha = previous("reader50")
    obj,tag = fetch("reader52")
    require(sha==ref==READER==obj["source"] and obj["files"]==sources()
            and obj["writer_code"]==pin(HERE/"twelfth52.py"),"source drift")
    rules = unpack(obj["writer"],prior["writer"],params[0])
    return rules,level,feature,learner,params,tag


def record(mode):
    level,feature,learner,plan,params,ref = parent.load()
    prior,tag = previous("reader50")
    study,key = fetch("school52")
    require(tag==ref==READER==study["source"] and study["files"]==sources(),"bad lesson")
    program = study["study"]["program"]
    require(decode(program) and not study["study"]["placebo"],"no reliable new reading")
    writer = write(program,prior["writer"],params[0])
    print("program",program,"ranks",writer["ranks"],"changed",writer["changed"],writer["allowed"])
    seal("reader52",dict(source=ref,files=sources(),lesson=key,writer=writer,
                        writer_code=pin(HERE/"twelfth52.py")),mode)


if __name__=="__main__":
    record(sys.argv[1])
