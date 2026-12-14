"""Write learned arithmetic expressions into the inherited weights and verify the stored forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer
"""
from functools import lru_cache
from random import Random
import sys

from search import ROOT,check,forecast,grammar
from diagnose import diagnose,learn
import memory as sensor
from memory import (Aperture,UNIT,access,certify_lean_source,constraints,digest,
    extract_locked_skeleton,ident,old,open_record,package,readout,student,torch,unit_phasors,
    verify_repair_preserves_lock)

PARENT = "a348fdb837ef67e865cfd9089e0641ee6e9d6c76035c40980eec3490060115b0"
PROOF = "a3aca3747c9ca6bef238fb02828c1582e3f61c5096bae00fe2b8e8d9c3ff2a26"
SOURCES = ("PROTOCOL.md","native.py","search.py","diagnose.py","Prices.lean")
KIND = "compass.search_forecasts.v1"


def save(name,raw,mode):
    check(mode in ("record","check"),"Bad mode")
    path = ROOT/name
    if mode=="record" and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(raw==path.read_bytes(),"Replay mismatch "+name)
    print(name,digest(raw),flush=True)
    return digest(raw)


@lru_cache(None)
def proof():
    src = (ROOT/"Prices.lean").read_text()
    frozen,lock = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and frozen.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(frozen,src)[0],"Changed theorem")
    report = certify_lean_source(src,original_locked_source=frozen)
    labels = [f"'Prices.{t}' "+("does not depend on any axioms" if t in ("same","retain")
              else "depends on axioms: [propext, Quot.sound]")
              for t in ("same","retain","independent","dependent")]
    check(report.passed and report.status=="lean_kernel_verified" and
          report.certificate_sha256==PROOF and report.lock_sha256==lock and
          report.compiler_output.splitlines()==labels,"Proof mismatch "+report.compiler_output[:250])
    return dict(status=report.status,lock=lock,proof=PROOF,labels=labels)


@lru_cache(None)
def prompts():
    rng = Random(86510144)
    x = torch.tensor([rng.choice([1,-1,1j,-1j]) for _ in range(32*12)],dtype=torch.complex128)
    return unit_phasors(x.view(-1,2,16))


def encode(expr):
    p,f,c,b,k = expr
    code = p|(f<<2)|((c+1)<<4)|((b+2)<<6)|((k+2)<<9)
    return [(code>>(2*i))&3 for i in range(6)]


def parse(digits):
    z = sum(t<<(2*i) for i,t in enumerate(digits))
    return [z&3,(z>>2)&3,((z>>4)&3)-1,((z>>6)&7)-2,((z>>9)&7)-2]


@torch.no_grad()
def decode(weights):
    before = sensor.reopen(PARENT)
    check(sensor.decode(before)==sensor.decode(weights),"Forgot sensor programs")
    k = sensor.previous.reference()[2]
    v = (access.observe(Aperture.reopen(weights),prompts(),k)-
         access.observe(Aperture.reopen(before),prompts(),k))*3/UNIT
    check(torch.isfinite(v).all() and (v-v.round()).abs().max().item()<.005,"No stable instruction")
    digits = v.round().int().tolist()
    check(len(digits)==12 and all(0<=j<4 for j in digits),"Bad digits")
    if not any(digits):
        return []
    words = [parse(digits[:6]),parse(digits[6:])]
    check(all(x in grammar() for x in words),"Illegal forecast")
    return words


def write(weights,words):
    check(not decode(weights) and all(parse(encode(t))==t for t in grammar()),"Wrong initial state")
    net = Aperture.reopen(weights)
    params = [p for p in net.parameters() if p.requires_grad]
    fixed = constraints()[:-24]
    k = sensor.previous.reference()[2]
    moved = torch.cat([access.prompts(),student.coordinates(),sensor.previous.basis(),
                       sensor.prompts(),prompts()])

    @torch.no_grad()
    def observe():
        return torch.cat([readout(net,fixed),access.observe(net,moved,k)])

    digits = encode(words[0])+encode(words[1])
    target = observe()
    target[-12:] += UNIT*torch.tensor(digits,dtype=torch.double)/3
    history = []
    for i in range(8):
        residual = target-observe()
        error = residual.abs().max().item()
        history.append(error.hex())
        if error<3e-12:
            break
        mat = torch.cat([access.gradient(net,fixed,params,0),access.gradient(net,moved,params,k)])
        if not i:
            report = access.diagnose(mat,k)
            check(report["rank"]==len(mat),"No spare capacity")
        gram = mat@mat.T
        prop = torch.linalg.solve(gram+1e-12*gram.diag().mean()*
                                  torch.eye(len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            for p,b in zip(params,(mat.T@prop).split([p.numel() for p in params]),strict=True):
                p.add_(b.view_as(p))
    result = net.export()
    check(error<3e-12 and decode(result)==words,"Failed reconstruction")
    return result,dict(rank=report,history=history,digits=digits,constraints=len(target),
           gradients=(len(history)-1)*len(target),changes=old.parameter_changes(weights,result))


def seal(data):
    return package(KIND,dict(data=data,proof=proof(),sources={
        f:digest((ROOT/f).read_bytes()) for f in SOURCES}),"store_models_of_search_cost")


@lru_cache(None)
def reopen(pin):
    raw = (ROOT/"forecast.holo").read_bytes()
    data = open_record(raw,pin,KIND)["data"]
    before = sensor.reopen(PARENT)
    after = data["weights"]
    check(raw==seal(data) and data["parent"]==PARENT and data["rollback"]==ident(before)
          and data["native"]==ident(after) and not decode(before)
          and [[x] for x in decode(after)]==data["learning"]["models"],"Bad model")
    return after


def main(mode):
    before = sensor.reopen(PARENT)
    program = sensor.decode(before)[-1]
    _,period = sensor.previous.decode(before)
    study = diagnose(program,period)
    check(study["counts"]["overpaid"] and study["examples"],"No evidence of excess cost")
    work = learn(program,period)
    check(all(len(x)==1 for x in work["models"]),"Unresolved formula")
    print(study["counts"],work["models"],flush=True)
    words = [x[0] for x in work["models"]]
    check(all([forecast([w],row["shape"]) for w in words]==row["bills"] for row in work["log"]),
          "Failed calibration")
    after,fit = write(before,words)
    body = dict(parent=PARENT,rollback=ident(before),native=ident(after),weights=after,
                fit=fit,study=study,learning=work)
    pin = save("forecast.holo",seal(body),mode)
    check(reopen(pin)==after,"Corrupted transfer")


if __name__=="__main__":
    main(*sys.argv[1:])
