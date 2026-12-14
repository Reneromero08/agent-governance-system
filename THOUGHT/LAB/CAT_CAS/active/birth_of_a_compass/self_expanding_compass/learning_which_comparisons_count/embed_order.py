"""Write the inferred coverage statistic and executable order into the inherited response surface.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from functools import lru_cache
from random import Random
import sys

from last_layer import explore
from rank_orders import ROOT,PREV,check
import store_schedule as parent
from store_schedule import (Aperture,UNIT,access,constraints,digest,extract_locked_skeleton,
    ident,old,open_record,package,prior,readout,sensor,student,torch,unit_phasors,
    verify_repair_preserves_lock,compass_verification)


PARENT = "2a41419b2b64d798f67702a34f070d65320de0776281b2df3dbcb0daaaa177ec"
PROOF = "5eb2aa5d5f8dfc963ec6af97510085e56b3acd3d82197471ab15270c5e3c04a8"
KIND = "compass.partial_order.v1"
THEOREMS = ["Progress."+k for k in ("cancel","full","lookup","image")]
FILES = ("PROTOCOL.md","Progress.lean","rank_orders.py","counting.py","last_layer.py","embed_order.py")


def save(name,mode,raw):
    check(mode in ("record","check"),"Unknown mode")
    path = ROOT/name
    if mode=="record" and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Reproduction failed for "+name)
    print(name,digest(raw),flush=True)
    return digest(raw)


@lru_cache(None)
def proof():
    source = ROOT/"Progress.lean"
    text = source.read_text()
    frozen,lock = extract_locked_skeleton(text)
    check(frozen.count("PROOF_SLOT:")==4 and digest(text.encode())==PROOF and
          verify_repair_preserves_lock(frozen,text)[0],"Unsealed proof")
    result = compass_verification.proof(source,THEOREMS)
    check(result["sha256"]==PROOF and result["status"]=="lean_kernel_verified","Kernel failure")
    return dict(proof=result,lock=lock)


@lru_cache(None)
def prompts():
    rng = Random(21798543)
    x = torch.tensor([rng.choice([1,-1,1j,-1j]) for _ in range(32*16)],dtype=torch.complex128)
    return unit_phasors(x.view(-1,2,16))


def code(learned):
    return [learned["model"],learned["code"],learned["constant"]]


def pack(program):
    law,rule,control = program
    return law+[v for x in rule+control[1:3] for v in (x&3,x>>2)]


@torch.no_grad()
def decode(weights):
    before = parent.reopen(PARENT)
    k = sensor.previous.reference()[2]
    base = access.observe(Aperture.reopen(before),prompts(),k)
    raw = (access.observe(Aperture.reopen(weights),prompts(),k)-base)*3/UNIT
    check(torch.isfinite(raw).all() and (raw-raw.round()).abs().max().item()<.005,
          "Unstable readout")
    digits = raw.round().int().tolist()
    if not any(digits):
        return []
    check(len(digits)==16 and all(0<=w<4 for w in digits),"Bad digits")
    rest = [digits[j]+4*digits[j+1] for j in range(2,16,2)]
    check(all(v<8 for v in rest),"Invalid opcode")
    return [digits[:2],rest[:5],[0,*rest[5:],0,0]]


def fit(before,program):
    check(not decode(before),"Already occupied")
    k = sensor.previous.reference()[2]
    net = Aperture.reopen(before)
    params = [p for p in net.parameters() if p.requires_grad]
    fixed = constraints()[:-24]
    moved = torch.cat([access.prompts(),student.coordinates(),sensor.previous.basis(),
                       sensor.prompts(),prior.parent["prompts"](),prior.prompts(),
                       parent.prompts(),prompts()])

    @torch.no_grad()
    def view():
        return torch.cat([readout(net,fixed),access.observe(net,moved,k)])

    digits = pack(program)
    target = view()
    target[-16:] += UNIT*torch.tensor(digits,dtype=torch.double)/3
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
            check(report["rank"]==len(mat),"Insufficient response rank")
        gram = mat@mat.T
        step = torch.linalg.solve(gram+1e-12*gram.diag().mean()*
                                  torch.eye(len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            for p,b in zip(params,(mat.T@step).split([p.numel() for p in params]),strict=True):
                p.add_(b.view_as(p))
    result = net.export()
    check(error<3e-12 and decode(result)==program,"Bad edit")
    return result,dict(history=history,digits=digits,check=report,constraints=len(target),
             gradients=(len(history)-1)*len(target),changes=old.parameter_changes(before,result))


def seal(body):
    return package(KIND,dict(data=body,proof=proof(),sources={
        f:digest((ROOT/f).read_bytes()) for f in FILES}),"preserve_redundant_representations")


def current(weights):
    return parent.instruction(weights),parent.decode(weights)


def reopen(pin):
    raw = (ROOT/"order.holo").read_bytes()
    data = open_record(raw,pin,KIND)["data"]
    before = parent.reopen(PARENT)
    after = data["weights"]
    check(raw==seal(data) and data["parent"]==PARENT and data["native"]==ident(after)
          and data["rollback"]==ident(before) and not decode(before)
          and decode(after)==code(data["study"]["learned"]) and current(after)==current(before),
          "Damaged ancestry")
    return after


def main(mode):
    proof()
    before = parent.reopen(PARENT)
    study = explore(*current(before))
    program = code(study["learned"])
    print("Development",study["contrast"],program,len(study["attempts"]),flush=True)
    after,bill = fit(before,program)
    body = dict(parent=PARENT,study=study,weights=after,fit=bill,
                rollback=ident(before),native=ident(after))
    pin = save("order.holo",mode,seal(body))
    check(reopen(pin)==after,"Reload mismatch")
    print(bill["constraints"],bill["history"])


if __name__=="__main__":
    main(*sys.argv[1:])
