"""Store the learned equations and stopping policy as an inherited native field.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from random import Random
import sys

from width_source import ANCESTOR,ROOT,LAWS,baseline,check,digest,ident,parent,start
from policy_width import ARMS,PROGRAMS,choose,learn
from switch_width import gate
from width_source import challenges
from native_revision import read_fields,new_prompts,old_prompts,read_groups
from order_weights import (Aperture,UNIT,bank,cli,context,digits,encode,open_record,original,
                           pack,parameter_changes,probes,prompts,queries,readout,
                           signals,torch,unit_phasors,wrap)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "be472c54b0a79307cae13f62abaaad462e2feb1ff8b28493605cd584e246408b"
SOURCE = ("PROTOCOL.md","Width.lean","width_source.py","project_signs.py","policy_width.py",
          "switch_width.py","width_memory.py","test_width.py","../revising_signs/native_revision.py")
KIND = "compass.learned_width.v1"
PICKS = "compass.width_questions.v1"
REPLIES = "compass.anonymous_port.v1"
MOVES = "compass.wired_actions.v1"


@lru_cache(None)
def certificate():
    src = (ROOT/"Width.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==5 and
          verify_repair_preserves_lock(skeleton,src)[0],"Changed proof")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    reports = [f"'Widen.{x}' does not depend on any axioms" for x in
               ("sealed","different","noInjection","minimal","sieve")]
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.lock_sha256==key and
          vote.certificate_sha256==PROOF and vote.compiler_output.splitlines()==reports,
          "Kernel verification "+vote.compiler_output[:250])
    return dict(proof=PROOF,lock=key,status=vote.status,reports=reports)


def seal(kind,data):
    return wrap(kind,dict(data=data,proof=certificate(),sources={
                k:digest((ROOT/k).read_bytes()) for k in SOURCE}))


def load(name,kind,pin):
    raw = (ROOT/name).read_bytes()
    data = open_record(raw,pin,kind)["data"]
    check(raw==seal(kind,data),"Changed width reader")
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


def parameters(record):
    return {k:record["rule"][k] for k in ("laws","stable","threshold")},record["winner"]


def code(rule,index):
    mask = sum(1<<k for k in rule["laws"])
    check(0<mask<256 and rule["stable"] in (0,1) and 0<rule["threshold"]<32 and
          0<=index<len(PROGRAMS),"Invalid program")
    return mask+(rule["stable"]<<8)+(rule["threshold"]<<9)+((index+1)<<14)


@lru_cache(None)
def fields():
    rng = Random(861221010)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(9*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    p,previous = parent()
    check(read_fields(weights)==previous and not read_groups(weights),"Inheritance lost")
    q = fields()
    change = (readout(Aperture.reopen(weights),q)-
              readout(Aperture.reopen(p["weights"]),q))*3/UNIT
    check(torch.isfinite(change).all() and (change-change.round()).abs().max().item()<.005,
          "Unstable width")
    values = change.round().int().flatten().tolist()
    check(all(0<=v<=3 for v in values),"Out of range digit")
    word = sum(v<<(2*j) for j,v in enumerate(values))
    if not word:
        return None
    rule = dict(laws=[i for i in range(len(LAWS)) if word>>i&1],stable=word>>8&1,
                threshold=word>>9&31)
    number = (word>>14)-1
    check(code(rule,number)==word,"Bad code")
    return rule,number


def fit(rule,index):
    p = parent()[0]
    before = p["weights"]
    width = p["fit"]["width"]
    check(width==2,"Different precision")
    prior = digits(encode(baseline()[1]),width)
    bits = [code(rule,index)>>j&1 for j in range(17)]
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(prior)),old_prompts(width),
                        new_prompts(width),fields()])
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
    check(error<3e-12 and decode(weights)==(rule,index),"Failed admission")
    return weights,dict(errors=errors,derivatives=count,width=width,
                        prompts=len(payload),constraints=len(sample),
                        changes=parameter_changes(before,weights))


def reopen(pin):
    data = load("model.holo",KIND,pin)
    check(data["ancestor"]==ANCESTOR and data["native"]==ident(data["weights"]) and
          ident(start()[1])==ident(data["state"]) and ident(gate())==ident(data["switch"]),
          "Broken lineage")
    policy = decode(data["weights"])
    check(decode(parent()[0]["weights"]) is None and
          policy==(parameters(data) if data["accepted"] else None),"Role or rollback drift")
    return data,policy


def train(write):
    record = learn(ANCESTOR)
    weights,log = fit(*parameters(record)) if record["accepted"] else (parent()[0]["weights"],None)
    record.update(weights=weights,native=ident(weights),ancestor=ANCESTOR,state=start()[1],
                  fit=log,switch=gate())
    pin = save("model.holo",seal(KIND,record),write)
    reopen(pin)


def bind(write,pin):
    _,policy = reopen(pin)
    check(policy is not None,"Policy rejected")
    rows = []
    for level,seed,n,w in challenges():
        picks = {a:choose(w,seed,*policy,arm=a) for a in ARMS}
        rows.append(dict(level=level,seed=seed,n=n,source=ident(vars(w)),picks=picks))
        if len(rows)%32==0:
            print("Bound",len(rows),flush=True)
    check(len(rows)==len({r["source"] for r in rows})==256,"Duplicate device")
    save("questions.holo",seal(PICKS,dict(parent=pin,rows=rows)),write)


if __name__=="__main__":
    mode = sys.argv.pop(1)
    if mode=="train":
        train(*cli(0))
    elif mode=="bind":
        bind(*cli(1))
    else:
        raise ValueError("Use train or bind")
