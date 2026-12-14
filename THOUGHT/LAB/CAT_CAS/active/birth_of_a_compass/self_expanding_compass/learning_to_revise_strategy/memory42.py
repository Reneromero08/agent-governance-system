"""Store a development edit without changing any inherited instruction.

FRAME: bridge
CONSTRUCTION INPUTS: Reader 41 weights and one accepted causal development patch
VERIFICATION INPUTS: old views, journal, independent decoding and cold continuation
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect and repair a limitation of an inherited learning rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
import json
from bench42 import HERE, PREV, GUARD, require
from grade40 import cold
from guard41 import peer27
from test41 import READER, recover_lag
from slot40 import view, verify, decode_lag, extra
from reader40 import (w, torch, views, SEED, reopen, outputs, mask, vector, write, project,
                      extend, ident, read, digits, live, rank, load, digest, pack, envelope,
                      transition, open_record)


def source(*files):
    return {f:digest((HERE/f).read_bytes()) for f in files}


def record(name,mode,obj):
    data = json.loads(pack(obj))
    kind = "compass.revise."+name
    raw = envelope(kind,data,[transition({},data,"test the cost of a proposed inference rule",0)],
                   "keep chosen outcomes separate from the evaluator and restore the parent")
    dest = HERE/name
    if mode=="record" and not dest.exists():
        with dest.open("xb") as out:
            out.write(raw)
    pin = digest(raw)
    require(dest.read_bytes()==raw and open_record(raw,pin,kind)==data,name)
    print(name,pin,len(raw),flush=True)
    return pin


def fetch(name,pin):
    return open_record((HERE/name).read_bytes(),pin,"compass.revise."+name)


def parent():
    (_,code),(rule,_,_),policy,_,_ = cold()
    params,_ = recover_lag(READER,policy)
    cutoff = load("guard41.holo",GUARD)
    require(cutoff["reader"]==READER,"wrong guard")
    return code,rule,policy,params,tuple(cutoff["params"]),peer27()


def fourth():
    return w.random_phasors(64,32,SEED+4),4


@torch.no_grad()
def peek(net):
    return w.observe_wide_view(net,*fourth())


def recover(obj,policy,params):
    old = reopen(load("reader41.holo",READER)["weights"])
    net = reopen(obj["weights"])
    require(obj["reader"]==READER and ident(net.export())==obj["state"],"weights")
    verify(net,old,policy,obj["journal"])
    require(decode_lag(net)==params,"reader41 changed")
    raw = read(42,((peek(net)-peek(extend(project(net))))*3/live.UNIT).tolist())
    require(len(raw)==2 and raw[0]>0 and raw[1] in (0,1),"edit")
    return raw[0],2*raw[1]-1


def save_edit(patch,policy,params):
    old = reopen(load("reader41.holo",READER)["weights"])
    net = reopen(old.export())
    m = mask(net)
    initial = vector(old)[m]
    payload = [patch[0],int(patch[1]>0)]
    add = torch.tensor(digits(42,payload),dtype=torch.double)*live.UNIT/3
    def inherited(model):
        return torch.cat((outputs(model),extra(model)))
    target = torch.cat((inherited(old),peek(extend(project(old)))+add))
    ranks,errors = [],[]
    for _ in range(12):
        gap = target-torch.cat((inherited(net),peek(net)))
        peak = float(gap.abs().max())
        errors.append(peak.hex())
        if peak<3e-12:
            break
        jac = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,m]
                         for x,i in views()+[view(),fourth()]])
        ranks.append(rank(jac))
        require(ranks[-1]==256,"fourth view not writable")
        v = vector(net)
        v[m] += torch.linalg.lstsq(jac,gap,driver="gels").solution
        write(net,v)
    else:
        raise ValueError("unconverged")
    resp = dict(reader=READER,state=ident(net.export()),weights=net.export(),ranks=ranks,
                errors=errors,changed=int((vector(net)[m]!=initial).sum()),
                journal=initial.numpy().astype("<f8").tobytes().hex())
    require(recover(resp,policy,params)==patch,"failed edit")
    return resp
