"""Extend the inherited observation language and recover both instructions from the native weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
from functools import lru_cache
from random import Random
import sys

from intervene import HERE,KIND,PARENT,HYPOTHESES,check,digest,ident,open_record,package,save,student
from inherit import (Aperture,UNIT,constraints,torch,unit_phasors,readout,old,
                     extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock)

PROOF = "365f8afd6dc9521ff425750faa36eade0a08efe4fafb59821efe3839a7fd6a2e"
STUDY = "1bc3d448f3bc9ce4a3d42bd45c380a1b52a235d4ba07f315fd1a21973373d46e"
READER = "compass.relation_memory.v1"
SOURCES = ("PROTOCOL.md","Quotient.lean","intervene.py","inputs.py","remember_relation.py",
           "../choosing_a_counterexample/student.py","../choosing_a_counterexample/committee.py")
access = student.access


@lru_cache(None)
def lock():
    text = (HERE/"Quotient.lean").read_text()
    frozen,key = extract_locked_skeleton(text)
    check(digest(text.encode())==PROOF and frozen.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(frozen,text)[0],"Changed statement")
    verdict = certify_lean_source(text,original_locked_source=frozen)
    lines = [f"'QuotientStudy.{t}' "+("depends on axioms: [propext, Quot.sound]" if t=="common"
             else "does not depend on any axioms") for t in ("replace","distinguish","common","hidden")]
    check(verdict.passed and verdict.certificate_sha256==PROOF and verdict.lock_sha256==key and
          verdict.status=="lean_kernel_verified" and verdict.compiler_output.splitlines()==lines,
          "Proof failure "+verdict.compiler_output[:200])
    return dict(status=verdict.status,proof=PROOF,lock=key,reports=lines)


@lru_cache(None)
def reference():
    weights,program = student.reopen(PARENT)
    return weights,program,student.prior()[2]


@lru_cache(None)
def basis():
    rng = Random(3146679)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(7*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    before,program,view = reference()
    check(student.decode(weights)==program,"Forgot the earlier correction")
    base = access.observe(Aperture.reopen(before),basis(),view)
    x = (access.observe(Aperture.reopen(weights),basis(),view)-base)*3/UNIT
    check(torch.isfinite(x).all() and (x-x.round()).abs().max().item()<.005,"No stable digits")
    digits = x.round().int().tolist()
    check(len(digits)==7 and all(0<=i<4 for i in digits),"Digit mismatch")
    a = sum(t<<(2*i) for i,t in enumerate(digits[:3]))
    b = sum(t<<(2*i) for i,t in enumerate(digits[3:]))
    check(a<=len(HYPOTHESES) and (a or b==0),"Invalid instruction")
    return [a-1 if a else None,b]


def fit(weights,stage,value):
    before,_,k = reference()
    initial = decode(weights)
    check(stage in (0,1) and ((initial==[None,0] and stage==0 and weights==before)
          or (initial[0] is not None and initial[1]==0 and stage==1)),"Unlicensed slot")
    code = value+int(stage==0)
    width = (3,4)[stage]
    check(0<code<4**width,"Insufficient width")
    model = Aperture.reopen(weights)
    params = [p for p in model.parameters() if p.requires_grad]
    fixed = constraints()[:-24]
    moved = torch.cat([access.prompts(),student.coordinates(),basis()])

    @torch.no_grad()
    def observe():
        return torch.cat([readout(model,fixed),access.observe(model,moved,k)])

    goal = observe()
    digits = [(code>>(2*i))&3 for i in range(width)]
    start = len(goal)-(7,4)[stage]
    goal[start:start+width] += UNIT*torch.tensor(digits,dtype=torch.double)/3
    history = []
    for i in range(8):
        residual = goal-observe()
        error = residual.abs().max().item()
        history.append(error.hex())
        if error<3e-12:
            break
        mat = torch.cat([access.gradient(model,fixed,params,0),access.gradient(model,moved,params,k)])
        if i==0:
            report = access.diagnose(mat,k)
            check(report["rank"]==len(mat),"Out of local directions")
        gram = mat@mat.T
        step = torch.linalg.solve(gram+1e-12*gram.diag().mean()*torch.eye(
                                  len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            blocks = (mat.T@step).split([p.numel() for p in params])
            for p,block in zip(params,blocks,strict=True):
                p.add_(block.view_as(p))
    after = model.export()
    initial[stage] = value
    check(error<3e-12 and decode(after)==initial,"Lost a capability")
    return after,dict(prompts=width,history=history,constraints=len(goal),rank=report,
                      gradients=(len(history)-1)*len(goal),changes=old.parameter_changes(weights,after))


def seal(data):
    body = dict(data=data,proof=lock(),sources={f:digest((HERE/f).read_bytes()) for f in SOURCES})
    return package(READER,body,"store_accepted_equivalence")


def study():
    body = open_record((HERE/"substitutions.holo").read_bytes(),STUDY,KIND)
    chosen, = body["study"]["live"]
    former = HYPOTHESES.index((tuple(body["original"]["selected"][0]),
                               *body["original"]["selected"][1:]))
    check(any(former in q["before"] and former not in q["after"]
              for q in body["study"]["history"]),"No justification")
    return chosen,former


@lru_cache(None)
def reopen(pin):
    raw = (HERE/"comparison.holo").read_bytes()
    data = open_record(raw,pin,READER)["data"]
    check(seal(data)==raw and data["parent"]==PARENT and data["study"]==STUDY and
          data["rollback"]==ident(reference()[0]) and data["native"]==ident(data["weights"]) and
          decode(data["weights"])==[study()[0],0],"Wrong first edit")
    return data["weights"]


def main(mode):
    check(mode in ("check","record"),"Bad command")
    before = reference()[0]
    chosen,former = study()
    weights,receipt = fit(before,0,chosen)
    data = dict(parent=PARENT,study=STUDY,rollback=ident(before),weights=weights,
                native=ident(weights),fit=receipt,former=former)
    ref = save("comparison.holo",seal(data),mode=="record")
    check(reopen(ref)==weights,"Changed on read")
    print("from",HYPOTHESES[former],"to",HYPOTHESES[chosen])


if __name__=="__main__":
    main(*sys.argv[1:])
