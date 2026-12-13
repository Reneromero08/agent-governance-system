"""Fit and restore the discovered reply profiles and their prioritization in the inherited reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from random import Random
import sys

from continuation_device import PARENT,ROOT,check,digest,ident,previous,start
from plan_replies import ORDERS,dictionary,learn
from truth_census import independent
from comparison_memory import (Aperture,UNIT,bank,baseline,cli,context,decode as inherited,digits,
                               encode,fields,new_prompts,old_prompts,open_record,original,pack,
                               parameter_changes,probes,prompts,prompts_bank,queries,readout,
                               signals,torch,triggers,unit_phasors,wrap,feedback_prompts)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "cfe0ad283e882d35462a690d8a13f4da54fc916e79bea2b0d1f8cc846d42fbb8"
SOURCE = ("PROTOCOL.md","Replies.lean","local_menus.py","truth_census.py","plan_replies.py",
          "continuation_device.py","tree_memory.py","test_replies.py","tree_bind.py",
          "../question_width/switch_width.py","../question_width/port_reader.py")
KIND = "compass.reply_strategy.v1"
PICKS = "compass.reply_graphs.v1"
MOVES = "compass.reply_worlds.v1"


@lru_cache(None)
def certificate():
    src = (ROOT/"Replies.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==5 and
          verify_repair_preserves_lock(skeleton,src)[0],"Changed proof")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    reports = [f"'Replies.{k}' depends on axioms: [propext, Quot.sound]"
               for k in ("fixed","penultimate","adaptive")]
    reports += [f"'Replies.{k}' does not depend on any axioms"
                for k in ("indistinguishable","update")]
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


def encode_policy(candidate):
    mask,order = candidate
    check(0<mask<(1<<len(dictionary()["types"]))<=32 and 0<=order<len(ORDERS),"Bad program")
    return mask+(order<<5)


@lru_cache(None)
def tree_prompts():
    rng = Random(901321007)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(4*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    p,_ = previous()
    check(inherited(weights)==[r['won'] for r in p['learners']['active']['trials']],"Incompatible inherited fields")
    q = tree_prompts()
    change = (readout(Aperture.reopen(weights),q)-
              readout(Aperture.reopen(p["weights"]),q))*3/UNIT
    check(torch.isfinite(change).all() and (change-change.round()).abs().max().item()<.005,
          "Unstable policy")
    values = change.round().int().flatten().tolist()
    check(all(0<=v<=3 for v in values),"Out of range digit")
    word = sum(v<<(2*j) for j,v in enumerate(values))
    if not word:
        return None
    candidate = word&31,word>>5
    check(encode_policy(candidate)==word,"Malformed selection")
    return candidate


def fit(policy):
    p = previous()[0]
    before = p["weights"]
    width = p["fit"]["width"]
    check(width==2,"Different precision")
    old = digits(encode(baseline()[1]),width)
    bits = [encode_policy(policy)>>j&1 for j in range(8)]
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(old)),old_prompts(width),
                        new_prompts(width),fields(),triggers(),prompts_bank(),feedback_prompts(),
                        tree_prompts()])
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
    check(body["ancestor"]==PARENT and body["native"]==ident(body["weights"]) and
          ident(start()[1])==ident(body["state"]) and ident(dictionary())==ident(body["grammar"]),
          "Broken lineage")
    chosen = decode(body["weights"])
    check(decode(previous()[0]["weights"]) is None and
          chosen==(tuple(body["program"]) if body["accepted"] else None),"Broken rollback")
    return body,chosen


def train(write):
    previous()
    result = learn()
    result["census"] = independent()
    print("Program",result["program"],"score",result["trials"][result["winner"]]["rank"],flush=True)
    if result["accepted"]:
        weights,fit_info = fit(result["program"])
    else:
        weights,fit_info = previous()[0]["weights"],None
    result.update(weights=weights,native=ident(weights),fit=fit_info,ancestor=PARENT,state=start()[1])
    pin = save("model.holo",seal(KIND,result),write)
    reopen(pin)


if __name__=="__main__":
    train(*cli(0))
