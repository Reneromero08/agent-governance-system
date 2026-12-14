"""Select a readable set of directions and preserve it as part of the inherited procedure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
"""
import sys
from functools import lru_cache

from inherit import (Aperture,LANGUAGE,ROOT,PARENT_PIN,SOURCE,STAGES,UNIT,batch,check,
                     constraints,digest,envelope,ident,induce,lock,old,open_record,
                     prompts,readout,root,save,torch,transition)

KIND = "compass.observable_object_language.v1"
FILES = SOURCE+("WRITE_FAILURE.md","access.py")
VIEWS = [(0,1),(0,-1),(0,1j)]+[(k,1) for k in range(1,16)]


def observe(model,x,k):
    shift,phase = VIEWS[k]
    if not k:
        return readout(model,x)
    z = model.core(x)[0][:,-1]
    moved = torch.roll(z,shifts=shift,dims=-1)*phase
    return model.head(torch.view_as_real(moved).reshape(len(x),32)).flatten()


@torch.no_grad()
def recover(weights,view):
    original,codes = root()
    check(old.decode(weights)==codes,"Changed search")
    q = prompts()
    offset = (observe(Aperture.reopen(weights),q,view)-
              observe(Aperture.reopen(original["weights"]),q,view))*3/UNIT
    check(torch.isfinite(offset).all() and (offset-offset.round()).abs().max().item()<.005,
          "Unstable view")
    digits = offset.round().int().tolist()
    check(len(digits)==24 and all(0<=v<=3 for v in digits),"Bad digits")
    values = [sum(digits[i+j]<<(2*j) for j in range(12)) for i in (0,12)]
    check((values[0] or not values[1]) and max(values)<=len(LANGUAGE)*1024,"Bad address")
    return [list(divmod(x-1,1024)) for x in values if x]


def gradient(model,x,params,k):
    rows = []
    for off in range(0,len(x),32):
        y = observe(model,x[off:off+32],k)
        for j,signal in enumerate(y):
            grad = torch.autograd.grad(signal,params,retain_graph=j+1<len(y),allow_unused=True)
            rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                   for p,g in zip(params,grad,strict=True)]))
    return torch.stack(rows)


def diagnose(mat,k):
    s = torch.linalg.svdvals(mat)
    tol = s[0]*max(mat.shape)*torch.finfo(s.dtype).eps
    rank = int((s>tol).sum())
    print("view",k,"dimensions",list(mat.shape),"rank",rank,flush=True)
    return dict(view=k,rank=rank,shape=list(mat.shape),threshold=tol.item().hex(),
                last=s[rank-1].item().hex(),next=s[rank].item().hex() if rank<len(s) else None)


def fit(before,program,hint):
    model = Aperture.reopen(before)
    params = [p for p in model.parameters() if p.requires_grad]
    keep,fresh = constraints()[:-24],prompts()
    fixed = gradient(model,keep,params,0)
    records = []
    for k in (range(len(VIEWS)) if hint is None else [hint]):
        mat = torch.cat([fixed,gradient(model,fresh,params,k)])
        records.append(diagnose(mat,k))
        if records[-1]["rank"]==len(mat):
            break
    else:
        raise ValueError("No independent view")
    prior = recover(before,k)
    check(len(prior)<2,"No reserved space")
    value = 1+1024*program[0]+program[1]
    digits = [(value>>(2*i))&3 for i in range(12)]

    @torch.no_grad()
    def project():
        return torch.cat([readout(model,keep),observe(model,fresh,k)])

    target = project()
    index = len(keep)+12*len(prior)
    target[index:index+12] += UNIT*torch.tensor(digits,dtype=torch.double)/3
    history = []
    for i in range(8):
        residual = target-project()
        error = residual.abs().max().item()
        print("max error",error,flush=True)
        history.append(error.hex())
        if error<3e-12:
            break
        if i:
            mat = torch.cat([gradient(model,keep,params,0),gradient(model,fresh,params,k)])
        gram = mat@mat.T
        step = torch.linalg.solve(gram+1e-12*gram.diag().mean()*torch.eye(
                                  len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            blocks = (mat.T@step).split([p.numel() for p in params])
            for p,block in zip(params,blocks,strict=True):
                p.add_(block.view_as(p))
    weights = model.export()
    check(error<3e-12 and recover(weights,k)==prior+[program],"Rejected edit")
    try:
        erased = recover(weights,0)
    except ValueError:
        erased = None
    check(not k or erased!=prior+[program],"Unnecessary observation")
    return weights,k,dict(views=records,reused=hint is not None,history=history,original=erased,
                constraints=len(target),prompts=len(digits),changed=old.parameter_changes(before,weights),
                derivatives=(len(records)-1)*len(fresh)+(len(history)-1)*len(mat))


def seal(data):
    body = dict(data=data,proof=lock(),sources={k:digest((ROOT/k).read_bytes()) for k in FILES})
    return envelope(KIND,body,[transition({},body,"recover_and_extend_observation",0)],
                    "carry all viable programs, decode the selected one from the inherited view")


@lru_cache(None)
def reopen(stage,pin):
    if stage<0:
        check(pin==PARENT_PIN,"Bad prior pin")
        return root()[0]["weights"],[],None
    raw = (ROOT/STAGES[stage]).read_bytes()
    data = open_record(raw,pin,KIND)["data"]
    check(raw==seal(data) and data["stage"]==stage and data["native"]==ident(data["weights"]),
          "Changed evidence")
    before,prior,hint = reopen(stage-1,data["ancestor"])
    check(ident(before)==data["rollback"] and (hint is None or hint==data["view"]),"Bad rollback")
    rule = data["learned"]
    programs = recover(data["weights"],data["view"])
    check(programs==prior+([rule["program"]] if rule["adopt"] else []),"Bad inheritance")
    return data["weights"],programs,data["view"]


def train(mode,which,pin=PARENT_PIN):
    stage = int(which)
    check(stage in (0,1) and mode in ("record","check"),"Bad command")
    before,programs,hint = reopen(stage-1,pin)
    retained = [item for j in range(stage) for item in batch(j)]
    fresh = batch(stage)
    rule = induce(retained,fresh,programs[-1] if programs else None,old.decode(before)[-1])
    print("program",rule["program"],rule.get("form"),"failed",len(rule["failed"]),
          "stages",[s["remaining"][-1] for s in rule["stages"]],rule.get("work"),flush=True)
    weights,view,edit = before,hint,None
    if rule["adopt"]:
        check(not programs or rule["failed"],"Missing failure")
        weights,view,edit = fit(before,rule["program"],hint)
    check(view is not None,"No viable view")
    data = dict(stage=stage,ancestor=pin,rollback=ident(before),learned=rule,view=view,
                development=ident(retained+fresh),cases=[len(retained),len(fresh)],
                fit=edit,weights=weights,native=ident(weights))
    ref = save(STAGES[stage],seal(data),mode=="record")
    check(reopen(stage,ref)[0]==weights,"Changed serialized weights")


if __name__=="__main__":
    train(*sys.argv[1:])
