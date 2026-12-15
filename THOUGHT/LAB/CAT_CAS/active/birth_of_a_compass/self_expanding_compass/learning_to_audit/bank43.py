"""Store the search instruction in Reader 41's next view and reverse every change.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
import json
import sys

from books43 import HERE, require, historical, pin, PREV
import memory42 as m
from memory42 import torch, w, view, fourth, extra, peek, vector, mask, read, digits, reopen
from slot40 import decode_lag, verify
from geometry import move

KIND = "compass.audit."


def seal(name,mode,data):
    item = json.loads(m.pack(data))
    raw = m.envelope(KIND+name,item,[m.transition({},item,"learn a clock search from paid evidence",0)],
                     "recover an instruction, keep private outcomes outside the reader")
    carried,proof = move(raw)
    require(proof["restored"] and carried==raw,"borrowing")
    dest = HERE/name
    if mode=="record" and not dest.exists():
        with dest.open("xb") as f:
            f.write(carried)
    result = m.digest(raw)
    require(dest.read_bytes()==raw and m.open_record(raw,result,KIND+name)==item,"packet "+name)
    print(name,result,len(raw),flush=True)
    return result


def fetch(name,expected):
    raw,proof = move((HERE/name).read_bytes())
    require(proof["pre_hash"]==proof["post_hash"],"transfer")
    return m.open_record(raw,expected,KIND+name)


def ancestor():
    code,rule,policy,params = m.parent()[:4]
    require((tuple(code),rule,policy,params)==historical(),"wrong ancestor")
    return policy,params


def parent_net():
    return reopen(m.load("reader41.holo",m.READER)["weights"])


def recover(record,policy,params):
    old = parent_net()
    net = reopen(record["weights"])
    require(record["parent"]==m.READER and m.ident(net.export())==record["state"],"state")
    verify(net,old,policy,record["journal"])
    require(decode_lag(net)==params,"lost lag")
    raw = read(43,((peek(net)-peek(m.extend(m.project(net))))*3/m.live.UNIT).tolist())
    require(len(raw)==7 and raw[0]<=4 and raw[1]<=3 and 2<=raw[3]<=24 and
            0<=raw[4]<=96 and 1<=raw[5]<=62 and raw[6] in (0,1),"invalid procedure")
    return tuple(raw[:3]),tuple(raw[3:])


def save(program,policy,params):
    # Same restricted columns as the Reader 42 demonstration, starting from
    # Reader 41. This packet is a sibling of the earlier unsuccessful trial.
    old = parent_net()
    net = reopen(old.export())
    allowed = mask(net)
    initial = vector(old)[allowed]
    delta = torch.tensor(digits(43,list(program)),dtype=torch.double)*m.live.UNIT/3
    def protected(model):
        return torch.cat((m.outputs(model),extra(model)))
    target = torch.cat((protected(old),peek(m.extend(m.project(old)))+delta))
    ranks = []
    for _ in range(12):
        gap = target-torch.cat((protected(net),peek(net)))
        if float(gap.abs().max())<3e-12:
            break
        jac = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,allowed]
                         for x,i in m.views()+[view(),fourth()]])
        ranks.append(m.rank(jac))
        require(ranks[-1]==256,"Jacobian rank")
        v = vector(net)
        v[allowed] += torch.linalg.lstsq(jac,gap,driver="gels").solution
        m.write(net,v)
    else:
        raise ValueError("writer")
    result = dict(parent=m.READER,state=m.ident(net.export()),weights=net.export(),ranks=ranks,
                  allowed=int(allowed.sum()),changed=int((vector(net)[allowed]!=initial).sum()),
                  journal=initial.numpy().astype("<f8").tobytes().hex())
    a,b = recover(result,policy,params)
    require(a+b==tuple(program),"write")
    return result
