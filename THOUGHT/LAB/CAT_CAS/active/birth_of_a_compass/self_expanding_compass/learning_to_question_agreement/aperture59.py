"""Reconstruct the instruction, inherited locks and local capacity independently.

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
import struct
import sys
from source59 import HERE,base,require,seal,fetch,pin
from nineteenth59 import prior,m,torch,UNIT,mask,vector,reopen,probe,jac,locks
from grammar59 import BOOK,BANK


def peak(t):
    return float(t.abs().max())


def trial(mode):
    prev,parent = base.fetch("reader58")
    obj,child = fetch("reader59")
    study,school = fetch("school59")
    require(obj["lesson"]==school and obj["source"]==parent,"binding")
    wr = obj["writer"]
    old = prev["writer"]
    ids = wr["addresses"]
    net,after = reopen(old["weights"]),reopen(wr["weights"])
    theta = vector(net)
    allowed = mask(net)
    snapshot = net.export()
    names = sorted(set(i//64 for i in ids))
    def rows(model,gradient=False):
        groups = {k:probe(model,k,gradient) for k in names}
        return torch.stack([groups[u//64][u%64] for u in ids])
    a = jac(net,old)
    b = rows(net,True)
    full = torch.cat((a,b))
    s = torch.linalg.svdvals(full)
    require(m.rank(a)==1008 and m.rank(full)==1016,"rank")
    matrix = torch.cat((jac(after,old),rows(after,True)))
    require(m.rank(matrix)==1016,"post-write")
    drift = peak(locks(after,old)-locks(net,old))
    require(drift<3e-12 and m.project(net).export()==m.project(after).export(),"drift")
    origin = rows(m.extend(m.project(net)))
    observed = rows(after)
    start = rows(net)
    def read(t):
        return min((abs((float(t)/UNIT-r+2)%4-2),r) for r in range(4))
    digits = [read(t) for t in observed-origin]
    error = max(x for x,v in digits)
    values = [v for x,v in digits]
    oldlast = read((start-origin)[-1])[1]
    value = 0
    for v in reversed(values[:-1]):
        value = 4*value+v
    require(value==study["study"]["program"] and values[-1]!=oldlast and
            (values[-1]-oldlast)%4==sum(values[:7])%3+1 and error<.005,"signal")
    require(peak(start-observed)<=2*UNIT+3e-12,"distant symbol")
    # Substitutions within the digit alphabet. A payload hash is still
    # required. The check digit cannot repair arbitrary corruptions.
    mutable = []
    for j in range(8):
        for r in range(4):
            if values[j]==r:
                continue
            c = values.copy()
            c[j] = r
            k = sum(v*4**i for i,v in enumerate(c[:7]))
            if (c[-1]-oldlast)%4==sum(c[:7])%3+1 and k<len(BANK)*len(BOOK):
                mutable.append((j,r,k))
    gen = torch.Generator().manual_seed(59071)
    errors = []
    for j in names:
        keep = prior.cut(j)
        axis = torch.randn(1024,dtype=theta.dtype,generator=gen)
        h = 1.e-5
        derivative = probe(net,j,True)
        require(not derivative[:,keep].count_nonzero(),"masked derivative")
        for first in (True,False):
            y = axis.clone()
            if first:
                y[~keep] = 0.
            y /= y.norm()
            def perturbed(k):
                copy = reopen(snapshot)
                q = vector(copy)
                q[allowed] += k*y
                m.write(copy,q)
                return probe(copy,j)
            fd = (perturbed(h)-perturbed(-h))/(2*h)
            err = peak(fd-derivative@y)
            require(err<1e-8 and (not first or err==0.),"derivative")
            errors.append(err.hex())
    oldvalues = torch.tensor(struct.unpack("<1024d",bytes.fromhex(wr["journal"])),dtype=theta.dtype)
    restored = reopen(wr["weights"])
    z = vector(restored)
    require(torch.equal(z[~allowed],theta[~allowed]) and torch.equal(oldvalues,theta[allowed]),
            "forbidden change")
    z[allowed] = oldvalues
    m.write(restored,z)
    require(restored.export()==net.export()==snapshot,"journal")
    # Diagnostic only. Separate an exhausted menu from a full model.
    views = [probe(after,j,True) for j in range(14)]
    menu = m.rank(torch.cat([matrix,*views]))
    extra = [probe(after,j,True) for j in range(14,22)]
    wider = m.rank(torch.cat([matrix,*views,*extra]))
    require(after.export()==wr["weights"],"view")
    result = dict(code=pin(HERE/"aperture59.py"),reader=child,source=parent,
            values=values,program=value,probes=names,errors=errors,step=peak(start-observed).hex(),
            margin=error.hex(),lock=drift.hex(),weight=peak(vector(after)-theta).hex(),
            size=len(full),old=m.rank(a),menu=menu,wider=wider,undetected=mutable,
            condition=float(s[0]/s[-1]).hex(),minimum=float(s[-1]).hex())
    print({k:float.fromhex(v) if isinstance(v,str) and v.startswith("0x") else v
           for k,v in result.items()},flush=True)
    seal("aperture59",result,mode)


if __name__=="__main__":
    trial(sys.argv[1])
