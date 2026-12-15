"""Transmit a variable predicate using the remaining directions of the old menu.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
from functools import lru_cache
import sys
from source59 import HERE,require,base,fetch,seal,sources,PREVIOUS,pin
import eighteenth58 as prior
from eighteenth58 import torch,m,w,probe,mask,vector,verify,reopen
from space53 import choose
from grammar59 import expand

UNIT = m.live.UNIT/3


@lru_cache(None)
def before():
    return base.base.fetch("reader57")[0]["writer"]["addresses"]


def locks(net,parent):
    return torch.cat((prior.protect(net,before()),prior.observe(net,parent["addresses"])))


def jac(net,parent):
    return prior.matrix(net,before(),parent["addresses"])


def addresses(net,parent):
    a = jac(net,parent)
    b = torch.cat([probe(net,i,True) for i in range(14)])
    require(m.rank(a)==len(a)==1008 and m.rank(torch.cat((a,b)))==1016,"capacity")
    return choose(a,b,8)


def watch(net,ids,gradient=False):
    gather = {i:probe(net,i,gradient) for i in sorted({v//64 for v in ids})}
    return torch.stack([gather[v//64][v%64] for v in ids])


def readings(net,ids):
    return (watch(net,ids)-watch(m.extend(m.project(net)),ids))/UNIT


def symbols(k,last):
    expand(k)
    # The eight fixed addresses remove per-message length and version.
    # Encode 14 bits plus a check digit distinct from the old last digit.
    data = [(k>>(2*j))&3 for j in range(7)]
    return data+[(last+1+sum(data)%3)%4]


def decode(net,ids,last):
    y = readings(net,ids)
    require(torch.isfinite(y).all() and float((y-y.round()).abs().max())<.005,"signal")
    code = [round(v)%4 for v in y.tolist()]
    k = sum(a<<(2*i) for i,a in enumerate(code[:-1]))
    require(code==symbols(k,last),"checksum")
    return k


def unpack(child,parent,params):
    old,net = reopen(parent["weights"]),reopen(child["weights"])
    require(child["parent"]==parent["state"]==m.ident(old.export())
            and child["state"]==m.ident(net.export()),"weight hash")
    verify(net,old,params[0][2],child["journal"])
    require(float((locks(net,parent)-locks(old,parent)).abs().max())<3e-12,"forgot")
    ids = addresses(old,parent)
    require(ids==child["addresses"],"payload-dependent addresses")
    last = round(float(readings(old,ids)[-1]))
    require(m.project(net).export()==m.project(old).export(),"old projection")
    def read58(model):
        addr = parent["addresses"]
        raw = [0.]*64
        y = (prior.observe(model,addr)-prior.observe(m.extend(m.project(model)),addr))/UNIT
        for i,x in zip(prior.positions(parent["size"]),y.tolist(),strict=True):
            raw[i] = round(x)%4+x-round(x)
        return m.read(58,raw)
    require(read58(old)==read58(net),"calendar")
    return decode(net,ids,last)


def install(k,parent,params):
    old = reopen(parent["weights"])
    net = reopen(old.export())
    allowed = mask(net)
    initial = vector(net)[allowed]
    ids = addresses(old,parent)
    base = readings(old,ids)
    digits = torch.tensor(symbols(k,round(float(base[-1]))),dtype=base.dtype)
    new = watch(old,ids)+UNIT*(digits+4*((base-digits)/4).round()-base)
    goal = torch.cat((locks(old,parent),new))
    errors,ranks = [],[]
    for _ in range(12):
        gap = goal-torch.cat((locks(net,parent),watch(net,ids)))
        error = float(gap.abs().max())
        errors.append(error.hex())
        if error<3e-12:
            break
        j = torch.cat((jac(net,parent),watch(net,ids,True)))
        ranks.append(m.rank(j))
        require(ranks[-1]==len(j)==1016,"degenerate readout")
        theta = vector(net)
        theta[allowed] += torch.linalg.lstsq(j,gap,driver="gels").solution
        m.write(net,theta)
    else:
        raise ValueError("no convergence")
    child = dict(parent=parent["state"],weights=net.export(),state=m.ident(net.export()),
                 ranks=ranks,addresses=ids,errors=errors,changed=int((vector(net)[allowed]!=initial).sum()),
                 journal=initial.numpy().astype("<f8").tobytes().hex())
    require(unpack(child,parent,params)==k,"payload")
    try:
        decode(old,ids,round(float(base[-1])))
    except (ValueError,AssertionError,RuntimeError):
        return child
    raise ValueError("stale weights accepted")


def load():
    *config,ref = prior.load()
    parent,key = base.fetch("reader58")
    obj,tag = fetch("reader59")
    require(ref==PREVIOUS==key==obj["source"] and obj["files"]==sources() and
            obj["writer_code"]==pin(HERE/"nineteenth59.py"),"input binding")
    k = unpack(obj["writer"],parent["writer"],config[-1])
    return k,*config,tag


def run(mode):
    *config,ref = prior.load()
    parent,key = base.fetch("reader58")
    study,sha = fetch("school59")
    require(ref==key==study["reader"]==PREVIOUS and study["inputs"]==sources(),"lesson")
    obj = install(study["study"]["program"],parent["writer"],config[-1])
    print("writer",obj["addresses"],obj["ranks"],obj["changed"],obj["errors"],flush=True)
    seal("reader59",dict(source=ref,files=sources(),lesson=sha,writer=obj,
                      writer_code=pin(HERE/"nineteenth59.py")),mode)


if __name__=="__main__":
    run(sys.argv[1])
