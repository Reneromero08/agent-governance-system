"""Rebuild the rule family with feedback in inherited weights and bind all searches.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to compare discovery procedures through trials selected by disagreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from random import Random
import sys

from instruments import PARENT,ROOT,check,diagnose,digest,ident,parent,start
from comparison_sources import panel,tests
from comparison_controls import choose_all
from learn_comparison import TRIALS,learn,restore
from bank_memory import (Aperture,UNIT,bank,baseline,cli,context,decode as inherited,digits,
                         encode,fields,new_prompts,old_prompts,open_record,original,pack,
                         parameter_changes,probes,prompts,prompts_bank,queries,readout,signals,
                         torch,triggers,unit_phasors,wrap)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "0e886d172642a0449a761bfc47fc768a0e154006b1a2c72f3373d515ec90f44f"
SOURCE = ("PROTOCOL.md","Comparison.lean","instruments.py","learn_comparison.py",
          "comparison_sources.py","comparison_controls.py","comparison_memory.py",
          "test_comparison.py","../beyond_calibration/bank_development.py")
KIND = "compass.learn_comparison.v1"
PICKS = "compass.comparison_searches.v1"
MOVES = "compass.comparison_actions.v1"


@lru_cache(None)
def certificate():
    src = (ROOT/"Comparison.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==5 and
          verify_repair_preserves_lock(skeleton,src)[0],"Changed proof")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    reports = [f"'Comparison.{lemma}' does not depend on any axioms" for lemma in
               ("consistent","split","clipping","control","delayed")]
    reports[1] = "'Comparison.split' depends on axioms: [propext, Quot.sound]"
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
    check(raw==seal(kind,data),"Changed comparison reader")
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
def feedback_prompts():
    rng = Random(891221899)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(10*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    p,earlier = parent()
    check(inherited(weights)==earlier,"Incompatible inherited fields")
    q = feedback_prompts()
    change = (readout(Aperture.reopen(weights),q)-
              readout(Aperture.reopen(p["weights"]),q))*3/UNIT
    check(torch.isfinite(change).all() and (change-change.round()).abs().max().item()<.005,
          "Unstable policy")
    values = change.round().int().flatten().tolist()
    check(all(0<=v<=3 for v in values),"Out of range digit")
    word = sum(v<<(2*j) for j,v in enumerate(values))
    if not word:
        return None
    check(word>>TRIALS==1,"Feedback marker missing")
    return [word>>j&1 for j in range(TRIALS)]


def fit(feedback):
    p = parent()[0]
    before = p["weights"]
    width = p["fit"]["width"]
    check(width==2,"Different precision")
    old = digits(encode(baseline()[1]),width)
    bits = feedback+[1,0]
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(old)),old_prompts(width),
                        new_prompts(width),fields(),triggers(),prompts_bank(),feedback_prompts()])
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
    check(error<3e-12 and decode(weights)==feedback,"Failed admission")
    return weights,dict(errors=errors,derivatives=count,width=width,
                        prompts=len(payload),constraints=len(sample),
                        changes=parameter_changes(before,weights))


def reopen(pin):
    data = load("model.holo",KIND,pin)
    check(data["ancestor"]==PARENT and data["native"]==ident(data["weights"]) and
          ident(start()[1])==ident(data["state"]) and ident(diagnose())==ident(data["diagnosis"]),
          "Broken lineage")
    bits = decode(data["weights"])
    check(decode(parent()[0]["weights"]) is None and bool(bits)==data["accepted"],
          "Invalid rollback")
    if bits is None:
        return data,None
    policies = {}
    for mode,record in data["learners"].items():
        evidence = [r["won"] for r in record["trials"]]
        feedback = bits if mode=="active" else evidence
        check(feedback==evidence,"Incorrect native responses")
        policies[mode] = record["universe"],restore(record,feedback)
    return data,policies


def train(write):
    record = learn()
    bits = [r["won"] for r in record["learners"]["active"]["trials"]]
    print("Changed",record["changed"],"accepted",record["accepted"],flush=True)
    if record["accepted"]:
        weights,log = fit(bits)
    else:
        weights,log = parent()[0]["weights"],None
    record.update(weights=weights,native=ident(weights),ancestor=PARENT,state=start()[1],fit=log)
    pin = save("model.holo",seal(KIND,record),write)
    reopen(pin)


def bind(write,pin):
    _,policies = reopen(pin)
    check(policies is not None,"Candidate rejected")
    rows = []
    for case in tests():
        w = panel(case,0)
        selection = choose_all(w,case[3],policies)
        rows.append(dict(seed=case[0],**selection))
        if len(rows)%32==0:
            print("Bound",len(rows),flush=True)
    check(len(rows)==len({r["source"] for r in rows})==160,"Repeated source")
    save("questions.holo",seal(PICKS,dict(parent=pin,rows=rows)),write)


if __name__=="__main__":
    mode = sys.argv.pop(1)
    {"train":train,"bind":bind}[mode](*cli(0 if mode=="train" else 1))
