"""Persist one verified rule and its learned controller in the inherited weight bank.

FRAME: bridge
CONSTRUCTION INPUTS: frozen Reader 38, paid practice and new instruction
VERIFICATION INPUTS: reversible journal, independent weight read and legacy decoding
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
import json

from operator39 import HERE, OLD, require
from feedback39 import decode, encode
from operator39 import JOINS, ACTIONS
import inherit38 as base
from test38 import MODEL, cold
from inherit38 import (torch, w, rights, locked, address, digits, banks, response,
                       projection, widen, live, rank, read, recover, undo, take,
                       TRAIN, digest, ident, pack, envelope, transition, open_record)


def sources(*names):
    return {n:digest((HERE/n).read_bytes()) for n in names}


def seal(name,mode,obj):
    data = json.loads(pack(obj))
    kind = "compass.change."+name
    blob = envelope(kind,data,[transition({},data,"preserve a paid choice of computation",0)],
                    "retain the earlier instructions and recover the parent exactly")
    path = HERE/name
    if mode=="record" and not path.exists():
        with path.open("xb") as f:
            f.write(blob)
    require(blob==path.read_bytes() and open_record(blob,digest(blob),kind)==data,name)
    print(name,digest(blob),len(blob),flush=True)
    return digest(blob)


def load(name,pin):
    return open_record((HERE/name).read_bytes(),pin,"compass.change."+name)


def parent():
    pair = cold()
    packet = base.reopen("reader38.holo",MODEL)
    net = recover(packet["weights"])
    prev, code = base.extract(net,3)
    require((prev[-1],code)==pair and packet["pool"]==3,"ancestor")
    return net, prev+[base.encode(code)],pair


def new_views(count,phase):
    return [(x,v,phase) for x,v in banks(47+count)[25:]]


@torch.no_grad()
def sample(model,extra):
    return torch.cat([w.observe_wide_view(model,x,v,ph) for x,v,ph in extra])


def compact(payload):
    # Losslessly code every possible two-method transition table using
    # the sizes of the finite alphabets, including all 10 decision bits.
    rule,initial,mode,a,b,lo,hi = payload
    k = len(ACTIONS)
    require(mode==1 and rule<len(JOINS) and hi<4 and max(initial,a,b)<k, "fields")
    number = (((rule*k+initial)*k+a)*k+b)*1024+256*hi+lo
    return list(number.to_bytes(4,"little"))


def expand(raw):
    val,bits = divmod(int.from_bytes(bytes(raw),"little"),1024)
    k = len(ACTIONS)
    val,b = divmod(val,k)
    val,a = divmod(val,k)
    rule,initial = divmod(val,k)
    require(rule<len(JOINS), "invalid mixed radix")
    return [rule,initial,1,a,b,bits%256,bits//256]


def extract(model,count,phase):
    extra = new_views(count,phase)
    x = (sample(model,extra)-sample(widen(projection(model)),extra))*3/live.UNIT
    z = x.reshape(-1,64).mean(dim=0).tolist()
    # Fixed-width ABI. Only the constant reader/version and length header
    # is implicit. The check digits and every payload digit are measured.
    z[:8] = digits(39,[0]*4)[:8]
    payload = expand(read(39,z))
    prev,code = base.extract(model,3)
    return prev+[base.encode(code)],payload


def install(net,programs,payload):
    original = net.export()
    child = recover(original)
    mask = rights(child)
    keep = list(take("discover36.holo",TRAIN)["event"]["write"]["protected"])
    for stage in (36,37,38):
        keep.extend((stage-23)*64+i for i in address(stage,len(programs[stage])))
    requested = address(39,len(payload))
    packed = compact(payload)
    require(expand(packed)==payload,"packing")
    want = [i for i in address(39,len(packed)) if i>=8]
    require(len(programs)==39 and len(keep)==804 and int(mask.sum())==896, "previous readings")
    def writable():
        return torch.cat([p.detach().flatten() for p in child.parameters()])[mask]
    before = writable()
    journal = before.numpy().astype("<f8").tobytes().hex()
    front = banks(47)

    def fold(x):
        rows = [x[:13]]+[x[a:b].mean(dim=0,keepdim=True) for a,b in ((13,15),(15,22),(22,25))]
        return torch.cat(rows).flatten(0,1)[keep]

    def fixed(model):
        return fold(response(model,front).reshape(-1,64))

    def pool(model):
        return sample(model,extra).reshape(-1,64).mean(dim=0)[want]

    def jac(views):
        return torch.stack([w.vmap_jacobian_wide(child,*view).detach()[:,mask] for view in views])

    first = fold(jac(front))
    require(rank(first)==len(keep),"insufficient parent rank")
    attempts = []
    for phase,selected in ((1,requested),(1j,requested),(1,want)):
        ranks, gradients = [],[]
        for view in new_views(len(selected),phase):
            gradients.append(jac([view])[0][selected])
            j = torch.cat((first,torch.stack(gradients).mean(dim=0)))
            ranks.append(rank(j))
            if ranks[-1]==len(j):
                break
        attempts.append(ranks)
        print("phase",phase,"rank",ranks,"target",len(j),flush=True)
        if selected==want:
            break
    require(ranks[-1]==len(j),"no independent responses")
    extra = new_views(len(ranks),phase)
    goal = pool(widen(projection(net)))
    goal += torch.tensor(digits(39,packed),dtype=torch.double)[want]*live.UNIT/3
    target = torch.cat((fixed(net),goal))
    errors = []
    for i in range(12):
        residual = target-torch.cat((fixed(child),pool(child)))
        peak = residual.abs().max().item()
        errors.append(peak.hex())
        if peak<3e-12:
            break
        if i:
            j = torch.cat((fold(jac(front)),jac(extra).mean(dim=0)[want]))
            require(rank(j)==len(j),"rank changed")
        delta = torch.zeros(len(mask),dtype=torch.double)
        delta[mask] = torch.linalg.lstsq(j,residual,driver="gels").solution
        with torch.no_grad():
            for p,d in zip(child.parameters(),delta.split([p.numel() for p in child.parameters()]),strict=True):
                p.add_(d.view_as(p))
    else:
        raise ValueError("no convergence")
    require(extract(child,len(extra),phase)==(programs,payload), "failed decode")
    require(locked(child)==locked(net) and undo(child,journal).export()==original, "rollback")
    summary = dict(protected=len(keep),new=len(want),original=len(requested),
             ranks=attempts,errors=errors,retained=len(programs),
             drift=(fixed(child)-fixed(net)).abs().max().item().hex(),changed=int((writable()!=before).sum()))
    print("write",payload,summary,flush=True)
    return dict(stage=39, parent=MODEL, weights=child.export(), journal=journal, pool=len(extra), quarter=phase==1j,
                state=ident(child.export()), evidence=summary)


def restore(pin):
    packet = load("reader39.holo",pin)
    model = recover(packet["weights"])
    net,previous,pair = parent()
    require(packet["parent"]==MODEL and packet["state"]==ident(model.export()),"wrong lineage")
    require(locked(model)==locked(net) and undo(model,packet["journal"]).export()==net.export(),
            "undo failed")
    history,payload = extract(model,packet["pool"],1j if packet["quarter"] else 1)
    require(history==previous,"earlier programs")
    return pair,decode(payload)
