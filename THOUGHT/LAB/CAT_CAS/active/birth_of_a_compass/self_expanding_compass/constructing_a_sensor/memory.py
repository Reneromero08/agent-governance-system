"""Store executable expressions and recover them from inherited EIGEN_BUDDY weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
"""
from functools import lru_cache
from random import Random
import sys

from spaces import LANGUAGE,ROOT,check,read
from seek import train,challenge,environments
from learn_period import recover
import remember_relation as previous
from remember_relation import (Aperture,UNIT,access,certify_lean_source,constraints,digest,
    extract_locked_skeleton,ident,old,open_record,package,readout,student,torch,unit_phasors,
    verify_repair_preserves_lock)

SOURCE = ("PROTOCOL.md","spaces.py","seek.py","memory.py","Sensor.lean")
ANCESTOR = "c0c4c13938aeb0593efcf596cad3b41a5ab4664eb9bd97711929fbde71c16818"
PROOF = "c13da0ca80b5e661f22584458bbc9c88fb4bbee5d24689a9dfdded0b936457b6"
KIND = "compass.learned_measurement.v1"
ALPHABET = "ADN~+&"


def save(path,data,mode):
    check(mode in ("record","check"),"Bad mode")
    dest = ROOT/path
    if mode=="record" and not dest.exists():
        with dest.open("xb") as stream:
            stream.write(data)
    check(dest.read_bytes()==data,"Replay drift "+path)
    print(path,digest(data),flush=True)
    return digest(data)


@lru_cache(None)
def verify():
    src = (ROOT/"Sensor.lean").read_text()
    frozen,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and frozen.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(frozen,src)[0],"Wrong statement")
    report = certify_lean_source(src,original_locked_source=frozen)
    lines = [f"'Sensors.{name}' does not depend on any axioms"
             for name in ("repeatable","complete","equalClass","lost")]
    check(report.passed and report.status=="lean_kernel_verified" and report.lock_sha256==key
          and report.certificate_sha256==PROOF and report.compiler_output.splitlines()==lines,
          "Proof rejected "+report.compiler_output[:240])
    return dict(lock=key,proof=PROOF,status=report.status,claims=lines)


def encode(expr):
    check(expr in LANGUAGE,"Illegal program")
    return sum((ALPHABET.index(t)+1)*7**i for i,t in enumerate(expr))


def parse(code):
    expr = ""
    while code:
        code,k = divmod(code,7)
        check(k!=0,"Empty opcode")
        expr += ALPHABET[k-1]
    check(not expr or expr in LANGUAGE,"Damaged instruction")
    return expr


@lru_cache(None)
def prompts():
    rng = Random(13041577)
    x = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(32*16)],dtype=torch.complex128)
    return unit_phasors(x.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    initial = recover(ANCESTOR)
    check(previous.decode(initial)==previous.decode(weights),"Prior observation forgotten")
    view = previous.reference()[2]
    base = access.observe(Aperture.reopen(initial),prompts(),view)
    v = (access.observe(Aperture.reopen(weights),prompts(),view)-base)*3/UNIT
    check(torch.isfinite(v).all() and (v-v.round()).abs().max().item()<.005,"Bad instruction")
    ds = v.round().int().tolist()
    check(len(ds)==16 and all(0<=i<=3 for i in ds),"Bad digits")
    return [parse(sum(t<<(2*i) for i,t in enumerate(ds[j:j+8]))) for j in (0,8)]


def fit(weights,expr):
    start = decode(weights)
    slot = start.index("")
    value = encode(expr)
    check(0<value<4**8 and parse(value)==expr,"Lost instruction")
    k = previous.reference()[2]
    net = Aperture.reopen(weights)
    params = [p for p in net.parameters() if p.requires_grad]
    fixed = constraints()[:-24]
    moved = torch.cat([access.prompts(),student.coordinates(),previous.basis(),prompts()])

    @torch.no_grad()
    def observe():
        return torch.cat([readout(net,fixed),access.observe(net,moved,k)])

    target = observe()
    offset = len(target)-16+slot*8
    ds = [(value>>(2*i))&3 for i in range(8)]
    target[offset:offset+8] += UNIT*torch.tensor(ds,dtype=torch.double)/3
    history = []
    for i in range(8):
        delta = target-observe()
        error = delta.abs().max().item()
        history.append(error.hex())
        if error<3e-12:
            break
        mat = torch.cat([access.gradient(net,fixed,params,0),access.gradient(net,moved,params,k)])
        if not i:
            report = access.diagnose(mat,k)
            check(report["rank"]==len(mat),"Insufficient capacity")
        gram = mat@mat.T
        correction = torch.linalg.solve(gram+1e-12*gram.diag().mean()*
                                        torch.eye(len(gram),dtype=gram.dtype),delta)
        with torch.no_grad():
            for p,b in zip(params,(mat.T@correction).split([p.numel() for p in params]),strict=True):
                p.add_(b.view_as(p))
    after = net.export()
    start[slot] = expr
    check(error<3e-12 and decode(after)==start,"Invalid edit")
    return after,dict(slot=slot,digits=ds,history=history,constraints=len(target),rank=report,
                      gradients=(len(history)-1)*len(target),changes=old.parameter_changes(weights,after))


def seal(body):
    return package(KIND,dict(data=body,proof=verify(),sources={
        f:digest((ROOT/f).read_bytes()) for f in SOURCE}),"write_and_retain_sensor_programs")


@lru_cache(None)
def reopen(pin):
    raw = (ROOT/"programs.holo").read_bytes()
    body = open_record(raw,pin,KIND)["data"]
    check(raw==seal(body) and body["parent"]==ANCESTOR,"Changed calibration")
    old_weights = recover(ANCESTOR)
    programs = ["",""]
    for j,record in enumerate(body["edits"]):
        weights = record["weights"]
        programs[j] = record["search"]["chosen"]
        check(record["rollback"]==ident(old_weights) and record["after"]==ident(weights)
              and decode(weights)==programs,"Bad inheritance")
        old_weights = weights
    check(all(programs),"Incomplete program")
    return weights


def main(mode):
    before = recover(ANCESTOR)
    check(all(parse(encode(p))==p for p in LANGUAGE),"Non-injective")
    data = dict(parent=ANCESTOR,edits=[])
    for report in train():
        current = [e for e in decode(before) if e]
        check((current or ["D"])[-1]==report["incumbent"],"Mismatched incumbent")
        after,receipt = fit(before,report["chosen"])
        print(report["chosen"],receipt["history"],receipt["changes"],flush=True)
        data["edits"].append(dict(search=report,fit=receipt,weights=after,
                                  rollback=ident(before),after=ident(after)))
        before = after
    raw = seal(data)
    pin = save("programs.holo",raw,mode)
    check(reopen(pin)==before,"Restore failed")


if __name__=="__main__":
    main(*sys.argv[1:])
