"""Encode and recover the stopping rule and cost predictor through native weight changes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request
"""
from functools import lru_cache
from pathlib import Path
from random import Random

from cost_pilot import check
from introspect_cost import FAMILIES,JOIN,STOPS,learn
from tree_memory import (Aperture,UNIT,bank,baseline,cli,context,decode as inherited,digits,
                         encode,fields,new_prompts,old_prompts,open_record,original,pack,
                         parameter_changes,probes,prompts,prompts_bank,queries,readout,
                         signals,torch,triggers,unit_phasors,wrap,feedback_prompts,
                         digest,ident,tree_prompts,reopen as restore)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

ROOT = Path(__file__).resolve().parent
PROOF = "0e4c448d41358fef843f94c5005439e12acf2d2c69a27aee5012c6595325e283"
PARENT = "3f50868d25ec93cd897e16eab46f6ad537afa94982a5262351eb2a2c968bd926"
KIND = "compass.stop_rule.v1"
FIRST = "compass.stop_first.v1"
LATER = "compass.stop_later.v1"
SOURCE = ("Decision.lean","PROTOCOL.md","decision_memory.py","cost_pilot.py",
          "introspect_cost.py","decision_tasks.py","issue_requests.py")


@lru_cache(None)
def previous():
    return restore(PARENT)


@lru_cache(None)
def certificate():
    source = (ROOT/"Decision.lean").read_text()
    locked,key = extract_locked_skeleton(source)
    check(digest(source.encode())==PROOF and locked.count("PROOF_SLOT:")==5 and
          verify_repair_preserves_lock(locked,source)[0],"Proof changed")
    result = certify_lean_source(source,original_locked_source=locked)
    lines = [f"'Decision.{k}' does not depend on any axioms" for k in
             ("release","forgotten","transport")]
    lines += ["'Decision.resume' depends on axioms: [propext]",
              "'Decision.trade' depends on axioms: [propext, Quot.sound]"]
    check(result.passed and result.status=="lean_kernel_verified" and
          result.lock_sha256==key and result.certificate_sha256==PROOF and
          result.compiler_output.splitlines()==lines,"Kernel result "+result.compiler_output[:300])
    return dict(proof=PROOF,lock=key,status=result.status,reports=lines)


def seal(kind,data):
    return wrap(kind,dict(data=data,proof=certificate(),sources={
                k:digest((ROOT/k).read_bytes()) for k in SOURCE}))


def load(name,kind,pin):
    raw = (ROOT/name).read_bytes()
    data = open_record(raw,pin,kind)["data"]
    check(raw==seal(kind,data),"Changed reply reader")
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


def encode_policy(policy):
    i,f,j = policy
    check(0<=i<len(STOPS) and 0<=f<len(FAMILIES) and 0<=j<len(JOIN),"Bad instruction")
    return 1+i+len(STOPS)*(j+len(JOIN)*f)


@lru_cache(None)
def model_prompts():
    rng = Random(912006811)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(6*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    p,old = previous()
    check(inherited(weights)==old,"Lost earlier strategy")
    qs = model_prompts()
    vals = (readout(Aperture.reopen(weights),qs)-
            readout(Aperture.reopen(p["weights"]),qs))*3/UNIT
    check(torch.isfinite(vals).all() and (vals-vals.round()).abs().max().item()<.005,
          "Unstable cost model")
    symbols = vals.round().int().flatten().tolist()
    check(len(symbols)==6 and all(0<=x<4 for x in symbols),"Damaged digit")
    word = sum(v<<(2*j) for j,v in enumerate(symbols))
    if not word:
        return None
    rest,i = divmod(word-1,len(STOPS))
    f,j = divmod(rest,len(JOIN))
    check(encode_policy((i,f,j))==word,"Invalid cost model")
    return i,f,j


def fit(policy):
    p = previous()[0]
    before = p["weights"]
    width = p["fit"]["width"]
    check(width==2,"Different precision")
    old = digits(encode(baseline()[1]),width)
    bits = [encode_policy(policy)>>j&1 for j in range(12)]
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(old)),old_prompts(width),
                        new_prompts(width),fields(),triggers(),prompts_bank(),feedback_prompts(),
                        tree_prompts(),model_prompts()])
    with torch.no_grad():
        target = readout(model,sample)
        target[-len(payload):] += UNIT*torch.tensor(payload,dtype=torch.double)/3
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
    check(error<3e-12 and decode(weights)==policy,"Failed admission")
    return weights,dict(errors=errors,derivatives=count,width=width,
                        prompts=len(payload),constraints=len(sample),
                        changes=parameter_changes(before,weights))


def reopen(pin):
    body = load("model.holo",KIND,pin)
    check(body["ancestor"]==PARENT and body["native"]==ident(body["weights"]),"Lineage")
    candidate = decode(body["weights"])
    check(decode(previous()[0]["weights"]) is None and candidate==tuple(body["winner"]),
          "Incorrect edit or rollback")
    return body,candidate


def train(write):
    result = learn(previous()[1])
    print("Selected",result["winner"],result["decoder"],result["stoppers"],flush=True)
    weights,fit_info = fit(result["winner"])
    result.update(weights=weights,native=ident(weights),fit=fit_info,ancestor=PARENT)
    pin = save("model.holo",seal(KIND,result),write)
    reopen(pin)


if __name__=="__main__":
    train(*cli(0))
