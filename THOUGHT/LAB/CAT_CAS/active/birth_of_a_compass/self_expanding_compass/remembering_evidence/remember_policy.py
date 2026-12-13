"""Protect earlier responses while writing a surviving family to new phase prompts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, retain a learned family and seek a decisive earlier or constructed trial
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from random import Random

from prior_menus import (PARENT,ROOT,archive,check,digest,ident,
                         restart,start,syntax)
from policy_value import decode_policy,probes as original
from growth import (Aperture,UNIT,bank,context,parameter_changes,queries,readout,
                    signals,torch,unit_phasors)
from challenge import cli,pack,wrap,open_record
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "84616e6f7a6266c44dccef9c6bf6cfcaa6d2a7623ab0e3d986a8aac7df58152a"
SOURCES = ("PROTOCOL.md","Remember.lean","prior_menus.py","remember_policy.py",
           "build_challenge.py","deploy_remembered.py","test_remembered.py")
KIND = "compass.retained_family.v1"
PLANS = "compass.retained_choices.v1"


@lru_cache(None)
def certificate():
    src = (ROOT/"Remember.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(skeleton,src)[0],"Changed obligation")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    reports = [f"'Remember.{k}' does not depend on any axioms"
               for k in ("terminal","bounded","product","needed")]
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.lock_sha256==key and
          vote.certificate_sha256==PROOF and vote.compiler_output.splitlines()==reports,
          "Kernel failure "+vote.compiler_output[:200])
    return dict(proof=PROOF,lock=key,status=vote.status,reports=reports)


def seal(kind,data):
    return wrap(kind,dict(data=data,proof=certificate(),sources={
                k:digest((ROOT/k).read_bytes()) for k in SOURCES}))


def save(name,data,write):
    raw = data if isinstance(data,bytes) else pack(data)+b"\n"
    p = ROOT/name
    if write and not p.exists():
        with p.open("xb") as out:
            out.write(raw)
    check(p.read_bytes()==raw,"Replay mismatch "+name)
    print(name,len(raw),digest(raw),flush=True)
    return digest(raw)


def load(name,kind,pin):
    raw = (ROOT/name).read_bytes()
    body = open_record(raw,pin,kind)["data"]
    check(raw==seal(kind,body),"Changed interpreter")
    return body


def canonical(expr):
    lhs,op,rhs,inverted = expr
    # A nested pair count has atom weights a, a+b and a+b+c.
    # With nonnegative atom weights the split value is bounded above.
    a,b,c = lhs[1]
    if (lhs[0]=="unsplit" and rhs[0] in ("single","pair") and
        lhs[1]==rhs[1] and min(a,a+b,a+b+c)>=0 and op==">"):
        return ident([lhs,"=",rhs,1-inverted])
    return ident(expr)


def classes(mask):
    return {canonical(syntax(j)) for i,j in enumerate(archive()["second"]) if mask>>i&1}


@lru_cache(None)
def prompts():
    n = len(archive()["second"])
    rng = Random(832860012)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(n*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@lru_cache(None)
def parent():
    return restart(PARENT)[0]


@torch.no_grad()
def restore(weights):
    prior = parent()
    check(decode_policy(weights)==prior["winner"],"Inherited strategy damaged")
    baseline = readout(Aperture.reopen(prior["weights"]),prompts())
    bits = (readout(Aperture.reopen(weights),prompts())-baseline)/UNIT
    check(torch.isfinite(bits).all() and (bits-bits.round()).abs().max().item()<.005,
          "Unstable retained family")
    values = bits.round().int().tolist()
    check(set(values)<={0,1},"Invalid family")
    return sum(b<<j for j,b in enumerate(values))


def write_family(mask):
    before = parent()["weights"]
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts()])
    n = len(prompts())
    check(0<mask<1<<n,"No coherent comparison")
    with torch.no_grad():
        target = readout(model,sample)
        target[-n:] += UNIT*torch.tensor([(mask>>i)&1 for i in range(n)],dtype=torch.double)
    params = [p for p in model.parameters() if p.requires_grad]
    log,count = [],0
    for _ in range(7):
        with torch.no_grad():
            residual = target-readout(model,sample)
            error = residual.abs().max().item()
            log.append(error.hex())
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
    check(error<3e-12 and restore(weights)==mask,"Memory write failed")
    return weights,dict(errors=log,derivatives=count,changes=parameter_changes(before,weights))


def reopen(pin):
    obj = load("family.holo",KIND,pin)
    check(digest(obj["parent"].encode())==PARENT and ident(obj["weights"])==obj["native"],
          "Broken lineage")
    word = restore(obj["weights"])
    check(word==obj["state"] and restore(parent()["weights"])==0 and
          word & ~start()[1][1]==0,"Mismatched family or rollback")
    return obj,(0,word)
