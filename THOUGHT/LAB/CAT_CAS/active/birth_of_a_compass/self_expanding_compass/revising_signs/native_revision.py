"""Record and restore both the learned vote subset and the surviving operation groups.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn from the mistakes of the ranking that selects the next sign operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from random import Random
import sys

from revision import FAILED,ROOT,Revised,baseline,check,compete,digest,groups,ident,previous,start
from order_weights import (Aperture,UNIT,bank,cli,context,digits,encode,open_record,original,
                           pack,parameter_changes,probes,prompts,queries,readout,recover,
                           signals,torch,unit_phasors,wrap)
from write_signs import certificate,new_prompts as old_prompts,read_groups
from sign_worlds import sources
from sign_functions import divided

KIND = "compass.revise_order.v1"
PICKS = "compass.revise_trial.v1"
PLANS = "compass.revise_moves.v1"
SOURCE = ("PROTOCOL.md","revision.py","native_revision.py","../combining_signs/PROTOCOL.md")


def seal(kind,data):
    return wrap(kind,dict(data=data,proof=certificate(),sources={
                k:digest((ROOT/k).read_bytes()) for k in SOURCE}))


def load(name,kind,pin):
    raw = (ROOT/name).read_bytes()
    data = open_record(raw,pin,kind)["data"]
    check(raw==seal(kind,data),"Changed order reader")
    return data


def save(name,data,write):
    path = ROOT/name
    raw = data if isinstance(data,bytes) else pack(data)+b"\n"
    if write and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,len(raw),digest(raw),flush=True)
    return digest(raw)


@lru_cache(None)
def new_prompts(width):
    count = (len(groups())+len(baseline()[1])+width-1)//width
    rng = Random(851430000)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(count*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def read_fields(weights):
    old,active = baseline()
    width = old["fit"]["width"]
    check(recover(weights,width)==active,"Earlier search program lost")
    q = new_prompts(width)
    z = (readout(Aperture.reopen(weights),q)-readout(
        Aperture.reopen(old["weights"]),q))*(2**width-1)/UNIT
    check(torch.isfinite(z).all() and (z-z.round()).abs().max().item()<.005,"Unstable record")
    digits = z.round().int().flatten().tolist()
    check(all(0<=v<2**width for v in digits),"Corrupt group")
    value = sum(v<<(width*j) for j,v in enumerate(digits))
    check(value<1<<(len(groups())+len(active)),"High bits")
    return ([k for k in range(len(groups())) if value>>k&1],
            [a for k,a in enumerate(active) if value>>(k+len(groups()))&1])


def fit(selected,kept):
    old,active = baseline()
    before = old["weights"]
    width = old["fit"]["width"]
    prior = digits(encode(active),width)
    bits = [int(i in selected) for i in range(len(groups()))]
    bits += [int(a in kept) for a in active]
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(prior)),old_prompts(width),new_prompts(width)])
    with torch.no_grad():
        target = readout(model,sample)
        target[-len(payload):] += UNIT*torch.tensor(payload,dtype=torch.double)/(2**width-1)
    params = [p for p in model.parameters() if p.requires_grad]
    errors,count = [],0
    for _ in range(7):
        with torch.no_grad():
            residual = target-readout(model,sample)
            error = residual.abs().max().item()
            print("Fit",width,len(bits),len(sample),error,flush=True)
            errors.append(error.hex())
            if error<3e-12:
                break
        rows = []
        for off in range(0,len(sample),32):
            y = readout(model,sample[off:off+32])
            for j,signal in enumerate(y):
                grad = torch.autograd.grad(signal,params,retain_graph=j+1<len(y),allow_unused=True)
                rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                       for p,g in zip(params,grad,strict=True)]))
        count += len(rows)
        mat = torch.stack(rows)
        gram = mat@mat.T
        step = torch.linalg.solve(gram+1e-12*gram.diag().mean()*torch.eye(
                                  len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            blocks = (mat.T@step).split([p.numel() for p in params])
            for p,block in zip(params,blocks,strict=True):
                p.add_(block.view_as(p))
    weights = model.export()
    check(error<3e-12 and read_fields(weights)==(selected,kept),"Failed admission")
    return weights,dict(errors=errors,derivatives=count,width=width,
                        prompts=len(payload),constraints=len(sample),
                        changes=parameter_changes(before,weights))


def reopen(pin):
    body = load("refit.holo",KIND,pin)
    check(body["source"]==FAILED and ident(body["weights"])==body["native"]
          and ident(body["state"])==ident(start()[1]),"Changed ancestry")
    parent = previous()
    fields = read_fields(body["weights"])
    check(fields==(body["selected"],body["active"]) and
          read_fields(parent["weights"])==([],[]) and not read_groups(body["weights"]),
          "Retention or rollback failure")
    return body,fields


def train(write):
    obj = compete()
    chosen = obj["selected"]
    weights,log = fit(chosen,obj["active"]) if chosen else (previous()["weights"],None)
    obj.update(weights=weights,native=ident(weights),fit=log,source=FAILED)
    pin = save("refit.holo",seal(KIND,obj),write)
    reopen(pin)


def bind(write,pin):
    body,(chosen,kept) = reopen(pin)
    check(chosen and kept,"Rejected")
    rows = []
    for level,seed,w in sources():
        divided(w)
        pool = Revised(w,seed,kept)
        picks = pool.choose(chosen)
        check(picks["random"]["options"]==picks["learned"]["options"],"Unequal budgets")
        rows.append(dict(level=level,seed=seed,source=ident(vars(w)),picks=picks,bill=pool.bill))
        if len(rows)%64==0:
            print("Bound",len(rows),flush=True)
    check(len(rows)==len({r["source"] for r in rows})==320,"Repeated source")
    save("picks.holo",seal(PICKS,dict(reader=pin,rows=rows)),write)


if __name__=="__main__":
    mode = sys.argv.pop(1)
    if mode=="train":
        train(*cli(0))
    elif mode=="bind":
        bind(*cli(1))
    else:
        raise ValueError("Use train or bind")
