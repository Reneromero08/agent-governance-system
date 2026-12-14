"""Encode justified representation changes while retaining earlier learned procedures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
"""
from functools import lru_cache
from random import Random
import sys

from objects import LANGUAGE,ROOT,PARENT,check
from learn import induce
from populations import batch
from depth_model import digest,envelope,ident,open_record,pack,transition
import policy_memory as old
from policy_memory import Aperture,UNIT,readout,torch,unit_phasors
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PARENT_PIN = "c88197d7d4a411a1b18dc8cffc4c7f04fb87c28b42b96e7e97da4ccb80227e5d"
RECEIPT = "59f7f10522b8b073cb3dbdef24978b9d178840669e59387dd4930e79b274acad"
PROOF = "e078690a992ac12c089df2ff7168281f2b92307f2a9291db2ad8cf2a2a5bc8f0"
STAGES = ("pairs.holo","occurrences.holo")
KIND = "compass.object_language.v1"
SOURCE = ("PROTOCOL.md","populations.py","objects.py","learn.py","Objects.lean","inherit.py",
          "../joint_capacity/path_rules.py","../joint_capacity/policy_memory.py")


def save(name,raw,write):
    path = ROOT/name
    if write and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,digest(raw),flush=True)
    return digest(raw)


@lru_cache(None)
def lock():
    text = (ROOT/"Objects.lean").read_text()
    frozen,key = extract_locked_skeleton(text)
    check(digest(text.encode())==PROOF and frozen.count("PROOF_SLOT:")==5 and
          verify_repair_preserves_lock(frozen,text)[0],"Statement mutation")
    r = certify_lean_source(text,original_locked_source=frozen)
    expected = [f"'Objects.{name}' "+("depends on axioms: [propext, Quot.sound]"
                if name in ("collision","optimal") else "does not depend on any axioms")
                for name in ("collision","split","agreement","masks","optimal")]
    check(r.passed and r.status=="lean_kernel_verified" and r.certificate_sha256==PROOF and
          r.lock_sha256==key and r.compiler_output.splitlines()==expected,
          "Proof failure "+r.compiler_output[:250])
    return dict(status=r.status,proof=PROOF,lock=key,reports=expected)


@lru_cache(None)
def root():
    check(digest((PARENT/"scores.json").read_bytes())==RECEIPT,"Unverified ancestor")
    return old.reopen(1,PARENT_PIN)


@lru_cache(None)
def prompts():
    rng = Random(88133980)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(32*24)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


def constraints():
    bits = old.digits(old.encode(old.baseline()[1]),2)
    return torch.cat([old.context()[:87],old.context()[855:],old.bank()[:60],
        old.queries(),old.signals(),old.original(),old.prompts(),old.probes(len(bits)),
        old.old_prompts(2),old.new_prompts(2),old.fields(),old.triggers(),old.prompts_bank(),
        old.feedback_prompts(),old.tree_prompts(),old.model_prompts(),old.probe_prompts(),
        old.edit_prompts(),old.rule_prompts(),prompts()])


@torch.no_grad()
def decode(weights):
    before,codes = root()
    check(old.decode(weights)==codes,"Lost inherited search")
    q = prompts()
    x = (readout(Aperture.reopen(weights),q)-
         readout(Aperture.reopen(before["weights"]),q))*3/UNIT
    check(torch.isfinite(x).all() and (x-x.round()).abs().max().item()<.005,"Unstable code")
    digits = x.round().int().flatten().tolist()
    check(len(digits)==24 and all(0<=d<4 for d in digits),"Bad digit")
    values = [sum(digits[i+j]<<(2*j) for j in range(12)) for i in (0,12)]
    check((values[0] or not values[1]) and max(values)<=1024*len(LANGUAGE),"Invalid program")
    return [list(divmod(v-1,1024)) for v in values if v]


def fit(before,program):
    prior = decode(before)
    check(len(prior)<2,"No reserved slot")
    value = 1+1024*program[0]+program[1]
    digits = [(value>>(2*i))&3 for i in range(12)]
    model = Aperture.reopen(before)
    sample = constraints()
    with torch.no_grad():
        initial = readout(model,sample)
        target = initial.clone()
        start = len(sample)-24+len(prior)*12
        target[start:start+12] += UNIT*torch.tensor(digits,dtype=torch.double)/3
    params = [p for p in model.parameters() if p.requires_grad]
    history = []
    for _ in range(8):
        with torch.no_grad():
            residual = target-readout(model,sample)
        error = residual.abs().max().item()
        print("residual",error,flush=True)
        history.append(error.hex())
        if error<3e-12:
            break
        rows = []
        for off in range(0,len(sample),32):
            y = readout(model,sample[off:off+32])
            for j,signal in enumerate(y):
                grad = torch.autograd.grad(signal,params,retain_graph=j+1<len(y),allow_unused=True)
                rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                       for p,g in zip(params,grad,strict=True)]))
        mat = torch.stack(rows)
        gram = mat@mat.T
        step = torch.linalg.solve(gram+1e-12*gram.diag().mean()*torch.eye(
                                  len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            blocks = (mat.T@step).split([p.numel() for p in params])
            for p,block in zip(params,blocks,strict=True):
                p.add_(block.view_as(p))
    weights = model.export()
    check(error<3e-12 and decode(weights)==prior+[program],"Unstable edit")
    return weights,dict(prompts=len(digits),retained=len(sample)-len(digits),
                        changed=old.parameter_changes(before,weights),
                        derivatives=(len(history)-1)*len(sample),history=history)


def seal(data):
    body = dict(data=data,proof=lock(),sources={k:digest((ROOT/k).read_bytes()) for k in SOURCE})
    return envelope(KIND,body,[transition({},body,"extend_record_keys",0)],
                    "retain the surviving programs and read the simplest from weights")


@lru_cache(None)
def reopen(stage,pin):
    if stage<0:
        check(pin==PARENT_PIN,"Ancestor mismatch")
        return root()[0]["weights"],[]
    raw = (ROOT/STAGES[stage]).read_bytes()
    data = open_record(raw,pin,KIND)["data"]
    check(raw==seal(data) and data["stage"]==stage and ident(data["weights"])==data["native"],
          "Wrong stage")
    before,prior = reopen(stage-1,data["ancestor"])
    check(data["rollback"]==ident(before),"Bad rollback")
    learned = data["learned"]
    actual = decode(data["weights"])
    check(actual==prior+([learned["program"]] if learned["adopt"] else []),"Missing program")
    return data["weights"],actual


def train(mode,which,pin=PARENT_PIN):
    stage = int(which)
    check(stage in (0,1) and mode in ("record","check"),"Unknown instruction")
    before,programs = reopen(stage-1,pin)
    prior = programs[-1] if programs else None
    retained = [item for j in range(stage) for item in batch(j)]
    fresh = batch(stage)
    code = old.decode(before)[-1]
    result = induce(retained,fresh,prior,code)
    print("stage",stage,"failed",len(result["failed"]),"program",result["program"],
          result.get("form"),"stages",[s["remaining"][-1] for s in result["stages"]],
          result.get("work"),flush=True)
    weights,edit = before,None
    if result["adopt"]:
        check(prior is None or result["failed"],"No witness")
        weights,edit = fit(before,result["program"])
    data = dict(stage=stage,ancestor=pin,rollback=ident(before),learned=result,
                development=ident(retained+fresh),cases=[len(retained),len(fresh)],
                fit=edit,weights=weights,native=ident(weights))
    ref = save(STAGES[stage],seal(data),mode=="record")
    check(reopen(stage,ref)[0]==weights,"Cold serialization")


if __name__=="__main__":
    train(*sys.argv[1:])
