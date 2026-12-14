"""Write the learned operators into EIGEN_BUDDY while preserving the earlier price and sensor outputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
from functools import lru_cache
from random import Random
from runpy import run_path
import sys

from forge import ROOT,PRIOR,check,independent_law
from development import discover
from plan_search import choose,execute

parent = run_path(str(PRIOR/"native.py"),run_name="prior_search_cost")
sensor = parent["sensor"]
from memory import (Aperture,UNIT,access,certify_lean_source,constraints,digest,
    extract_locked_skeleton,ident,old,open_record,package,readout,student,torch,unit_phasors,
    verify_repair_preserves_lock)

PARENT = "3320896f454fc4c7ec7dcbe4fd6b4aa9839b7f08d2a99ddce105e3398b55101c"
PROOF = "c7eb5267b34482edae44e9d9ca5282f97bc2092369d8f1e7f7acb5da3038e49a"
FILES = ("PROTOCOL.md","forge.py","development.py","plan_search.py","Joining.lean","write_search.py")
KIND = "compass.derived_join.v1"


def save(name,raw,mode):
    check(mode in ("record","check"),"Bad mode")
    dest = ROOT/name
    if mode=="record" and not dest.exists():
        with dest.open("xb") as stream:
            stream.write(raw)
    check(dest.read_bytes()==raw,"Replay differs "+name)
    print(name,digest(raw),flush=True)
    return digest(raw)


@lru_cache(None)
def verify():
    src = (ROOT/"Joining.lean").read_text()
    frozen,lock = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and frozen.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(frozen,src)[0],"Changed theorem")
    vote = certify_lean_source(src,original_locked_source=frozen)
    labels = [f"'Joining.{name}' "+("depends on axioms: [propext, Quot.sound]" if name=="minimal"
              else "does not depend on any axioms") for name in ("lookup","cancel","replace","minimal")]
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.certificate_sha256==PROOF
          and vote.lock_sha256==lock and vote.compiler_output.splitlines()==labels,
          "Proof rejected "+vote.compiler_output[:250])
    return dict(status=vote.status,key=lock,source=PROOF,statements=labels)


@lru_cache(None)
def prompts():
    rng = Random(59719932)
    raw = torch.tensor([rng.choice([1,-1,1j,-1j]) for _ in range(32*8)],dtype=torch.complex128)
    return unit_phasors(raw.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    before = parent["reopen"](PARENT)
    check(parent["decode"](weights)==parent["decode"](before),"Lost the cost model")
    view = sensor.previous.reference()[2]
    base = access.observe(Aperture.reopen(before),prompts(),view)
    values = (access.observe(Aperture.reopen(weights),prompts(),view)-base)*3/UNIT
    check(torch.isfinite(values).all() and (values-values.round()).abs().max().item()<.005,
          "Unstable opcodes")
    digits = values.round().int().tolist()
    check(len(digits)==8 and all(0<=j<4 for j in digits),"Bad digits")
    if not any(digits):
        return []
    return [digits[j]+4*digits[j+1] for j in range(0,8,2)]


def fit(before,code):
    check(not decode(before) and independent_law(code[:2]),"Unlicensed change")
    k = sensor.previous.reference()[2]
    net = Aperture.reopen(before)
    params = [p for p in net.parameters() if p.requires_grad]
    fixed = constraints()[:-24]
    moved = torch.cat([access.prompts(),student.coordinates(),sensor.previous.basis(),
                       sensor.prompts(),parent["prompts"](),prompts()])

    @torch.no_grad()
    def project():
        return torch.cat([readout(net,fixed),access.observe(net,moved,k)])

    target = project()
    digits = [d for t in code for d in (t&3,t>>2)]
    target[-8:] += UNIT*torch.tensor(digits,dtype=torch.double)/3
    history = []
    for i in range(8):
        residual = target-project()
        error = residual.abs().max().item()
        history.append(error.hex())
        if error<3e-12:
            break
        mat = torch.cat([access.gradient(net,fixed,params,0),access.gradient(net,moved,params,k)])
        if not i:
            report = access.diagnose(mat,k)
            check(report["rank"]==len(mat),"View capacity exhausted")
        gram = mat@mat.T
        step = torch.linalg.solve(gram+1e-12*gram.diag().mean()*
                                  torch.eye(len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            for p,b in zip(params,(mat.T@step).split([p.numel() for p in params]),strict=True):
                p.add_(b.view_as(p))
    after = net.export()
    check(error<3e-12 and decode(after)==code,"Bad edit")
    return after,dict(rank=report,history=history,digits=digits,constraints=len(target),
                      gradients=(len(history)-1)*len(target),changes=old.parameter_changes(before,after))


def seal(body):
    return package(KIND,dict(data=body,proof=verify(),sources={f:digest((ROOT/f).read_bytes())
        for f in FILES}),"remember_the_fragment_equations")


@lru_cache(None)
def restore(pin):
    raw = (ROOT/"operators.holo").read_bytes()
    data = open_record(raw,pin,KIND)["data"]
    prior = parent["reopen"](PARENT)
    weights = data["weights"]
    check(raw==seal(data) and data["parent"]==PARENT and data["rollback"]==ident(prior)
          and data["native"]==ident(weights) and not decode(prior)
          and decode(weights)==data["discovery"]["code"],"Broken lineage")
    try:
        open_record(raw+b" ",pin,KIND)
    except ValueError:
        pass
    else:
        raise ValueError("Accepted tamper")
    return weights,data["discovery"]["calibration"]


def main(mode):
    initial = parent["reopen"](PARENT)
    sensor_expr = sensor.decode(initial)[-1]
    period = sensor.previous.decode(initial)[1]
    models = parent["decode"](initial)
    print("Prior",sensor_expr,period,models,flush=True)
    report = discover(sensor_expr,period,models)
    print("Mechanism",report["code"],report["plan"],report["repair"],flush=True)
    after,receipt = fit(initial,report["code"])
    info = dict(parent=PARENT,rollback=ident(initial),native=ident(after),discovery=report,
                fit=receipt,weights=after)
    pin = save("operators.holo",seal(info),mode)
    check(restore(pin)[0]==after,"Reload drift")
    print("Retention",receipt["history"],receipt["constraints"],sum(receipt["changes"].values()))


if __name__=="__main__":
    main(*sys.argv[1:])
