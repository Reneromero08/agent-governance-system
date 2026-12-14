"""Carry a newly identified cursor and its cost law in the native neural view.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from functools import lru_cache
from random import Random
import sys

from cursors import HERE,PREV,check,diagnose,learn,represent
import write_search as prior
from write_search import (Aperture,UNIT,access,constraints,digest,extract_locked_skeleton,
    ident,old,open_record,package,readout,sensor,student,torch,unit_phasors,
    verify_repair_preserves_lock)
from reuse import run
from CAT_CAS._lib import compass_verification

PARENT = "44994cb8e616b117cc1e3f45bde01b68e13d715ca72533f3a2009f53a994b5c2"
PROOF = "39b3e9c77c95211adf1624019ec6f682de076563aff3fb758eb665f1e5b56b78"
THEOREMS = ["Batches."+key for key in ("charge","cover","exclude","minimal")]
KIND = "compass.batch_program.v1"
FILES = ("PROTOCOL.md","Batches.lean","cursors.py","reuse.py","store_schedule.py")


def save(name,raw,mode):
    check(mode in ("record","check"),"Invalid mode")
    path = HERE/name
    if mode=="record" and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Changed "+name)
    print(name,digest(raw),flush=True)
    return digest(raw)


@lru_cache(None)
def proof():
    path = HERE/"Batches.lean"
    src = path.read_text()
    frozen,lock = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and frozen.count("PROOF_SLOT:")==4
          and verify_repair_preserves_lock(frozen,src)[0],"Unsealed statement")
    result = compass_verification.proof(path,THEOREMS)
    check(result["sha256"]==PROOF and result["status"]=="lean_kernel_verified","Wrong proof")
    return dict(verified=result,lock=lock)


@lru_cache(None)
def prompts():
    rng = Random(18930854)
    x = torch.tensor([rng.choice([1,-1,1j,-1j]) for _ in range(32*8)],dtype=torch.complex128)
    return unit_phasors(x.view(-1,2,16))


def pack(code):
    return code[:4]+[v for x in code[4:] for v in (x&3,x>>2)]


@torch.no_grad()
def decode(weights):
    before = prior.restore(PARENT)[0]
    check(prior.decode(before)==prior.decode(weights),"Lost join")
    k = sensor.previous.reference()[2]
    base = access.observe(Aperture.reopen(before),prompts(),k)
    values = (access.observe(Aperture.reopen(weights),prompts(),k)-base)*3/UNIT
    check(torch.isfinite(values).all() and (values-values.round()).abs().max().item()<.005,
          "Unstable write")
    digits = values.round().int().tolist()
    check(len(digits)==8 and all(0<=j<4 for j in digits),"Invalid digits")
    if not any(digits):
        return []
    return digits[:4]+[digits[j]+4*digits[j+1] for j in (4,6)]


def fit(before,code):
    check(not decode(before),"Occupied")
    net = Aperture.reopen(before)
    k = sensor.previous.reference()[2]
    params = [p for p in net.parameters() if p.requires_grad]
    fixed = constraints()[:-24]
    moved = torch.cat([access.prompts(),student.coordinates(),sensor.previous.basis(),
                       sensor.prompts(),prior.parent["prompts"](),prior.prompts(),prompts()])

    @torch.no_grad()
    def view():
        return torch.cat([readout(net,fixed),access.observe(net,moved,k)])

    digits = pack(code)
    target = view()
    target[-8:] += UNIT*torch.tensor(digits,dtype=torch.double)/3
    history = []
    for i in range(8):
        residual = target-view()
        error = residual.abs().max().item()
        history.append(error.hex())
        if error<3e-12:
            break
        mat = torch.cat([access.gradient(net,fixed,params,0),access.gradient(net,moved,params,k)])
        if not i:
            report = access.diagnose(mat,k)
            check(report["rank"]==len(mat),"View capacity")
        gram = mat@mat.T
        step = torch.linalg.solve(gram+1e-12*gram.diag().mean()*
                                  torch.eye(len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            for p,b in zip(params,(mat.T@step).split([p.numel() for p in params]),strict=True):
                p.add_(b.view_as(p))
    result = net.export()
    check(error<3e-12 and decode(result)==code,"Failed write")
    return result,dict(history=history,digits=digits,check=report,constraints=len(target),
             gradients=(len(history)-1)*len(target),changes=old.parameter_changes(before,result))


def instruction(weights):
    return (sensor.decode(weights)[-1],sensor.previous.decode(weights)[1],
            prior.parent["decode"](weights),prior.decode(weights))


def seal(body):
    return package(KIND,dict(data=body,proof=proof(),sources={
        f:digest((HERE/f).read_bytes()) for f in FILES}),"recover_the_memory_schedule")


@lru_cache(None)
def reopen(pin):
    raw = (HERE/"policy.holo").read_bytes()
    data = open_record(raw,pin,KIND)["data"]
    before = prior.restore(PARENT)[0]
    after = data["weights"]
    check(raw==seal(data) and data["parent"]==PARENT and data["native"]==ident(after)
          and data["rollback"]==ident(before) and not decode(before)
          and decode(after)==data["study"]["code"] and instruction(after)==instruction(before),
          "Damaged inheritance")
    return after


def main(mode):
    old_weights = prior.restore(PARENT)[0]
    expr,period,models,join = instruction(old_weights)
    problem,trace,records = diagnose(expr,period,models,join)
    study = learn(trace)
    r = represent(problem,expr,period)
    response = run(r,models,join,study["code"],full=True)
    check(response["arms"]["learned"]["mask"] and not response["arms"]["parent"]["mask"],
          "Not a repair")
    print("Found",trace,study["code"],response["arms"]["learned"],flush=True)
    proof()
    after,bill = fit(old_weights,study["code"])
    family = dict(reference=r.incumbent,moves=r.moves,responses=r.responses)
    body = dict(parent=PARENT,study=study,observed=records,problem=problem,repair=response,
                family=family,weights=after,fit=bill,rollback=ident(old_weights),native=ident(after))
    pin = save("policy.holo",seal(body),mode)
    check(reopen(pin)==after,"Replay failed")
    print("New constraints",bill["constraints"],bill["history"],flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
