"""Carry the signed predictor in a reversible four-channel extension of Reader 39.

FRAME: bridge
CONSTRUCTION INPUTS: learned integer coefficients, inherited weights, generic byte formatter
VERIFICATION INPUTS: projection, all legacy reads, cold decoding, source pins and undo
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
import json
import numpy as np
from trust40 import HERE, LAST, PEER, decode, encode, require
import grade39 as old
import reader39 as prev
from reader39 import (torch, w, live, digits, read, rank, digest, ident, pack, envelope,
                      transition, open_record)
from extend_writer import rect

SEED = 4018000
NEON = "compass_reader38_39_bridge.py"
NEON_PIN = "cfe5133f751152b2d4a5a4cf3124d82e54d98bff7fd449fb389e93398a2e2714"


def sources(*files):
    return {f:digest((HERE/f).read_bytes()) for f in files}


def seal(name,mode,data):
    item = json.loads(pack(data))
    kind = "compass.trust."+name
    blob = envelope(kind,item,[transition({},item,"predict the next useful search",0)],
                   "roll back the new coordinates without changing the inherited solver")
    dest = HERE/name
    if mode=="record" and not dest.exists():
        with dest.open("xb") as f:
            f.write(blob)
    pin = digest(blob)
    require(dest.read_bytes()==blob and open_record(blob,pin,kind)==item,name)
    print(name,pin,len(blob),flush=True)
    return pin


def load(name,pin):
    return open_record((HERE/name).read_bytes(),pin,"compass.trust."+name)


def parent():
    pair,instruction,_ = old.cold()
    item = prev.load("reader39.holo",old.MODEL)
    model = prev.recover(item["weights"])
    history,code = prev.extract(model,item["pool"],1j if item["quarter"] else 1)
    require(len(history)==39 and prev.decode(code)==instruction,"legacy decode")
    return model,history+[code],pair,instruction


def new():
    return w.WidenedAperture(d=32,heads=8).eval()


@torch.no_grad()
def extend(model):
    require(model.d==28,"parent width")
    dst = new()
    rng = torch.Generator().manual_seed(SEED)
    for key,t in dst.state_dict().items():
        src = model.state_dict()[key]
        t.zero_()
        t[rect(src)].copy_(src)
        if ".attn." in key or key=="head.weight":
            extra = t[:,src.shape[1]:]
            extra.copy_(torch.randn(extra.shape,generator=rng,dtype=t.dtype)*0.05)
        elif ".phase." in key:
            t[...,28:].fill_(.1)
        else:
            require(t.shape==src.shape,"architecture")
    return dst


@torch.no_grad()
def project(model):
    prev28 = w.WidenedAperture(d=28,heads=7).eval()
    for key,t in prev28.state_dict().items():
        t.copy_(model.state_dict()[key][rect(t)])
    return prev28


@torch.no_grad()
def reopen(weights):
    model = new()
    for k,t in model.state_dict().items():
        u = torch.from_numpy(np.frombuffer(bytes.fromhex(weights[k]),dtype="<f8").copy())
        require(torch.isfinite(u).all() and t.numel()==len(u),"nonfinite")
        t.copy_(u.view_as(t))
    require(model.export()==weights,"canonical weights")
    return model


def mask(model):
    fields = []
    for k,t in model.named_parameters():
        enabled = torch.zeros_like(t,dtype=torch.bool)
        if ".attn." in k:
            enabled[:,28:] = True
        fields.append(enabled.flatten())
    return torch.cat(fields)


def vector(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


@torch.no_grad()
def write(model,v):
    params = list(model.parameters())
    for t,part in zip(params,v.split([p.numel() for p in params]),strict=True):
        t.copy_(part.view_as(t))


def verify_parent(child,ancestor,prior,journal):
    base = extend(ancestor)
    rights = mask(child)
    require(torch.equal(vector(base)[~rights],vector(child)[~rights]),"locked")
    restored = reopen(child.export())
    values = vector(restored)
    values[rights] = torch.from_numpy(np.frombuffer(bytes.fromhex(journal),dtype="<f8").copy())
    write(restored,values)
    require(restored.export()==base.export(),"rollback")
    oldnet = project(child)
    require(oldnet.export()==ancestor.export(),"old coordinates")
    item = prev.load("reader39.holo",old.MODEL)
    records,last = prev.extract(oldnet,item["pool"],1j if item["quarter"] else 1)
    require(records+[last]==prior,"retention")


def views():
    return [(w.random_phasors(64,32,SEED+i),i) for i in (1,2)]


@torch.no_grad()
def outputs(net):
    return torch.cat([w.observe_wide_view(net,x,i) for x,i in views()])


def extract(net):
    base = extend(project(net))
    rows = ((outputs(net)-outputs(base))*3/live.UNIT).reshape(2,64).tolist()
    # Two independently checksummed slots. A one-chunk program repeats.
    a,b = [read(40,row) for row in rows]
    raw = a if len(a)<13 else a+b
    require(len(a)==13 or a==b,"second copy")
    return decode(raw)


def install(ancestor,prior,policy):
    raw = encode(policy)
    chunks = (raw[:13],raw[13:] or raw)
    require(len(raw)%2==0 and len(raw)<=26,"encoding")
    parent32 = extend(ancestor)
    child = reopen(parent32.export())
    rights = mask(child)
    original = vector(child)[rights]
    journal = original.numpy().astype("<f8").tobytes().hex()
    target = outputs(parent32)+torch.tensor([n for c in chunks for n in digits(40,c)],
                                            dtype=torch.double)*live.UNIT/3
    ranks,errors = [],[]
    for _ in range(12):
        gap = target-outputs(child)
        peak = float(gap.abs().max())
        errors.append(peak.hex())
        if peak<3e-12:
            break
        J = torch.cat([w.vmap_jacobian_wide(child,x,i).detach()[:,rights] for x,i in views()])
        ranks.append(rank(J))
        require(ranks[-1]==128,"rank")
        delta = torch.linalg.lstsq(J,gap,driver="gels").solution
        v = vector(child)
        v[rights] += delta
        write(child,v)
    else:
        raise ValueError("writer did not converge")
    require(extract(child)==policy,"new instruction")
    verify_parent(child,ancestor,prior,journal)
    audit = dict(ranks=ranks,errors=errors,rights=int(rights.sum()),protected=len(prior),
               changed=int((vector(child)[rights]!=original).sum()),payload=len(raw),
               old=ident(ancestor.export()),grown=ident(parent32.export()),retained=ident(prior))
    print("writer",audit,flush=True)
    return dict(parent=old.MODEL,stage=40,state=ident(child.export()),weights=child.export(),
                journal=journal,audit=audit)


def restore(pin):
    packet = load("reader40.holo",pin)
    net = reopen(packet["weights"])
    require(packet["parent"]==old.MODEL and packet["state"]==ident(net.export()),"model")
    ancestor,prior,pair,instruction = parent()
    verify_parent(net,ancestor,prior,packet["journal"])
    return pair,instruction,extract(net)
