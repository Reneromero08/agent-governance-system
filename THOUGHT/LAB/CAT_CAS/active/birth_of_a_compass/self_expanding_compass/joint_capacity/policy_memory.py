"""Only a witnessed failure licenses a new transition program in the inherited reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which lost distinctions to follow when individual omissions fail to diagnose a stalled schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with binary depth counters and independently checked observation budgets
"""
from functools import lru_cache
from random import Random
import sys

from depth_model import (EARLIER,PARENT,ROOT,bank as measurements,check,cli,digest,envelope,
                         ident,open_record,predict,reopen as parent,save,transition)
from path_rules import PROGRAMS,describe,synthesize
from queues import batches
from edit_memory import (Aperture,UNIT,bank,baseline,context,decode as previous_rules,digits,
                         edit_prompts,encode,fields,new_prompts,old_prompts,original,
                         parameter_changes,probes,prompts,prompts_bank,queries,readout,
                         signals,torch,triggers,unit_phasors,feedback_prompts,
                         tree_prompts,model_prompts,probe_prompts)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "5270186bf9389db995393184cb310b373135eed22a99e6e35dc8c3bbbd5f574d"
STAGES = ("initial.holo","recursive.holo")
FAMILY = "compass.search_reconstruction.v1"
SOURCE = ("PROTOCOL.md","queues.py","Capacity.lean","path_rules.py","depth_model.py",
          "policy_memory.py","../extending_the_probe/edit_memory.py",
          "../timed_receipts/choose_time.py","../timed_receipts/required_bits.py")


@lru_cache(None)
def lock():
    src = (ROOT/"Capacity.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(skeleton,src)[0],"Damaged statements")
    result = certify_lean_source(src,original_locked_source=skeleton)
    reports = [f"'Capacity.{name}' depends on axioms: [propext, Classical.choice, Quot.sound]"
               for name in ("combined","enough")]
    reports += ["'Capacity.extra' depends on axioms: [propext, Quot.sound]",
                "'Capacity.carry' does not depend on any axioms"]
    check(result.passed and result.status=="lean_kernel_verified" and
          result.certificate_sha256==PROOF and result.lock_sha256==key and
          result.compiler_output.splitlines()==reports,"Proof failure "+result.compiler_output[:240])
    return dict(proof=PROOF,lock=key,status=result.status,reports=reports)


def seal(data):
    body = dict(data=data,certificate=lock(),sources={k:digest((ROOT/k).read_bytes()) for k in SOURCE})
    return envelope(FAMILY,body,[transition({},body,"retain_repair_evidence",0)],
                    "act only under a matching schedule and capacity certificate")


@lru_cache(None)
def prior():
    check(digest((ROOT.parent/"timed_receipts"/"revised.holo").read_bytes())==EARLIER,
          "Lost the previous conditional schedules")
    return parent(PARENT)


@lru_cache(None)
def rule_prompts():
    rng = Random(953080101)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(32*8)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    body,old = prior()
    check(previous_rules(weights)==old,"Lost an earlier price rule")
    q = rule_prompts()
    delta = (readout(Aperture.reopen(weights),q)-
             readout(Aperture.reopen(body["weights"]),q))*3/UNIT
    check(torch.isfinite(delta).all() and (delta-delta.round()).abs().max().item()<.005,
          "Unstable instruction")
    digits = delta.round().int().flatten().tolist()
    check(len(digits)==8 and all(0<=x<4 for x in digits),"Corrupt instruction")
    codes = [sum(digits[i+k]<<(2*k) for k in range(4)) for i in (0,4)]
    check(not (codes[0]==0 and codes[1]) and max(codes)<=len(PROGRAMS),"Bad program")
    return [k-1 for k in codes if k]


def fit(before,policy):
    width = 2
    check(width==2,"Different precision")
    old = digits(encode(baseline()[1]),width)
    bits = [(1+policy)>>j&1 for j in range(8)]
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(old)),old_prompts(width),
                        new_prompts(width),fields(),triggers(),prompts_bank(),feedback_prompts(),
                        tree_prompts(),model_prompts(),probe_prompts(),edit_prompts(),rule_prompts()])
    with torch.no_grad():
        target = readout(model,sample)
        start = len(sample)-8+len(decode(before))*4
        target[start:start+len(payload)] += UNIT*torch.tensor(payload,dtype=torch.double)/3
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
    check(error<3e-12 and decode(weights)[-1]==policy,"Failed admission")
    return weights,dict(errors=errors,derivatives=count,width=width,
                        prompts=len(payload),constraints=len(sample),
                        changes=parameter_changes(before,weights))


def reopen(index,pin):
    if index<0:
        check(pin==PARENT,"Broken provenance")
        body = prior()[0]
        check(not decode(body["weights"]),"Unrequested edit")
        return body,[]
    raw = (ROOT/STAGES[index]).read_bytes()
    data = open_record(raw,pin,FAMILY)["data"]
    check(raw==seal(data) and data["stage"]==index and data["clocks"]==EARLIER and
          data["native"]==ident(data["weights"]),"Stale stage")
    _,old = reopen(index-1,data["ancestor"])
    rule = data["learning"]
    expected = old+([rule["chosen"]] if rule["accepted"] else [])
    actual = decode(data["weights"])
    check(actual==expected and rule["previous"]==(old[-1] if old else None),"Bad lineage")
    return data,actual


def inputs(records):
    return [(measurements(b),2*b["spec"][0]-1) for b in records]


def train(index,write,pin=PARENT):
    old,programs = reopen(index-1,pin)
    retained = old["cases"] if index else []
    fresh = [predict(x) for x in batches(index)]
    learning = synthesize(inputs(retained),inputs(fresh),programs[-1] if programs else None)
    weights = old["weights"]
    info = None
    if learning["accepted"]:
        check(learning["failed"] and all(z["valid"] for z in learning["results"]) and
              learning["chosen"] in learning["survivors"],"Missing justification")
        weights,info = fit(weights,learning["chosen"])
    row = dict(weights=weights,stage=index,ancestor=pin,native=ident(weights),fit=info,
               cases=retained+fresh,learning=learning,clocks=EARLIER)
    key = save(STAGES[index],seal(row),write)
    data,decoded = reopen(index,key)
    print("Learned",index,learning["failed"],learning["survivors"],
          [describe(x) for x in decoded],flush=True)


if __name__=="__main__":
    step = int(sys.argv.pop(1))
    check(step in (0,1),"Use 0 or 1")
    train(step,*cli(step))
