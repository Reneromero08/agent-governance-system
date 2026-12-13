"""Bind a family of operators to a native phase code while retaining inherited instructions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a diagnostic operation from the signs of three existing questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from random import Random

from sign_functions import HERE,PIN,baseline,check,digest,groups,ident
from order_weights import (Aperture,UNIT,bank,cli,context,digits,encode,open_record,original,
                           pack,parameter_changes,probes,prompts,queries,readout,recover,
                           signals,torch,unit_phasors,wrap)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "b737a24c9c07bd0f64da1b55c40d40088b6999ad6345b3cd5b1f6b5319b0661c"
SOURCE = ("PROTOCOL.md","Signs.lean","sign_functions.py","sign_worlds.py","rank_signs.py",
          "write_signs.py","choose_signs.py","test_signs.py")
KIND = "compass.new_sign_operation.v1"
PICKS = "compass.sign_operation_probe.v1"
PLANS = "compass.sign_operation_plan.v1"


@lru_cache(None)
def certificate():
    src = (HERE/"Signs.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(skeleton,src)[0],"Proof changed")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    reports = [f"'SignFunctions.{name}' does not depend on any axioms" for name in
               ("limit","complement","affine","obstruction")]
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.lock_sha256==key and
          vote.certificate_sha256==PROOF and vote.compiler_output.splitlines()==reports,
          "Kernel verification "+vote.compiler_output[:250])
    return dict(proof=PROOF,lock=key,status=vote.status,reports=reports)


def seal(kind,data):
    return wrap(kind,dict(data=data,proof=certificate(),sources={
                k:digest((HERE/k).read_bytes()) for k in SOURCE}))


def load(name,kind,pin):
    raw = (HERE/name).read_bytes()
    data = open_record(raw,pin,kind)["data"]
    check(raw==seal(kind,data),"Changed order reader")
    return data


def save(name,data,write):
    path = HERE/name
    raw = data if isinstance(data,bytes) else pack(data)+b"\n"
    if write and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,len(raw),digest(raw),flush=True)
    return digest(raw)


@lru_cache(None)
def new_prompts(width):
    count = (len(groups())+width-1)//width
    rng = Random(850810991)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(count*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def read_groups(weights):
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
    check(value<1<<len(groups()),"High bits")
    return [k for k in range(len(groups())) if value>>k&1]


def fit(selected):
    old,active = baseline()
    before = old["weights"]
    width = old["fit"]["width"]
    prior = digits(encode(active),width)
    bits = [int(i in selected) for i in range(len(groups()))]
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(prior)),new_prompts(width)])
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
    check(error<3e-12 and read_groups(weights)==selected,"Failed admission")
    return weights,dict(errors=errors,derivatives=count,width=width,
                        prompts=len(payload),constraints=len(sample),
                        changes=parameter_changes(before,weights))


def restore(pin):
    body = load("operations.holo",KIND,pin)
    check(digest(body["parent"].encode())==PIN and ident(body["weights"])==body["native"]
          and ident(groups())==ident(body["groups"]),"Incorrect lineage")
    chosen = read_groups(body["weights"])
    check(chosen==body["selected"] and not read_groups(baseline()[0]["weights"]),
          "Rollback or selection mismatch")
    return body,chosen
