"""Propose a pointer only after witnessing a failed incumbent and rechecking the previous tasks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use previous corrections to predict what disagreement will expose an inadequate reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite directed record families with a supplied physical veto in software
"""
from functools import lru_cache
from random import Random
import sys

from committee import (ROOT,PARENT,FAMILY,access,batch,check,digest,envelope,ident,
                       old,open_record,parent,rank_key,save,seal,transition)
from learn import mark
from inherit import (Aperture,UNIT,constraints,readout,torch,unit_phasors,certify_lean_source,
                     extract_locked_skeleton,verify_repair_preserves_lock)

PIN = "fc223e496fb167f9cbc7cc1225cd1e446069e28e64ef1bc5fb3b9c38f065fada"
PROOF = "3fb840050de1c894cef311090c8b2a9ba86724496ae37a5bb7ecf8da2de7080b"
KIND = "compass.counterexample_revision.v1"
FILES = ("PROTOCOL.md","worlds.py","committee.py","Evidence.lean","student.py")


@lru_cache(None)
def lock():
    src = (ROOT/"Evidence.lean").read_text()
    frozen,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and frozen.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(frozen,src)[0],"Statement altered")
    vote = certify_lean_source(src,original_locked_source=frozen)
    lines = [f"'Evidence.{k}' does not depend on any axioms" for k in ("separate","keep","reject")]
    lines += ["'Evidence.equality' depends on axioms: [propext]"]
    check(vote.passed and vote.certificate_sha256==PROOF and vote.status=="lean_kernel_verified" and
          vote.lock_sha256==key and vote.compiler_output.splitlines()==lines,
          "Wrong proof "+vote.compiler_output[:200])
    return dict(status=vote.status,proof=PROOF,lock=key,reports=lines)


@lru_cache(None)
def prior():
    w,programs,view,failed,table = parent()
    raw = (ROOT/"committee.holo").read_bytes()
    body = open_record(raw,PIN,FAMILY)
    check(seal(body)==raw and body["parent"]==PARENT and body["table"]==list(map(list,table))
          and body["previous"]==list(map(list,programs)),"Wrong old committee")
    return w,programs,view,table,body["arms"]["learned"]


@lru_cache(None)
def coordinates():
    size = (len(prior()[3]).bit_length()+1)//2
    rng = Random(888963)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(32*size)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    before,programs,view,table,_ = prior()
    check(access.recover(weights,view)==list(map(list,programs)),"Previous language changed")
    q = coordinates()
    digits = (access.observe(Aperture.reopen(weights),q,view)-
              access.observe(Aperture.reopen(before),q,view))*3/UNIT
    check(torch.isfinite(digits).all() and (digits-digits.round()).abs().max().item()<.005,
          "Invalid pointer")
    values = digits.round().int().tolist()
    check(all(0<=j<4 for j in values),"Bad digit")
    choice = sum(t<<(2*k) for k,t in enumerate(values))
    check(choice<=len(table),"Unknown choice")
    return table[choice-1] if choice else programs[-1]


def fit(selected):
    before,programs,k,table,_ = prior()
    check(decode(before)==programs[-1],"Wrong fallback")
    index = table.index(selected)+1
    model = Aperture.reopen(before)
    params = [p for p in model.parameters() if p.requires_grad]
    fixed,q = constraints()[:-24],coordinates()
    moved = torch.cat([access.prompts(),q])

    @torch.no_grad()
    def project():
        return torch.cat([readout(model,fixed),access.observe(model,moved,k)])

    goal = project()
    digits = [(index>>(2*i))&3 for i in range(len(q))]
    goal[-len(q):] += UNIT*torch.tensor(digits,dtype=torch.double)/3
    history = []
    for i in range(8):
        residual = goal-project()
        error = residual.abs().max().item()
        history.append(error.hex())
        if error<3e-12:
            break
        mat = torch.cat([access.gradient(model,fixed,params,0),access.gradient(model,moved,params,k)])
        if not i:
            report = access.diagnose(mat,k)
            check(report["rank"]==len(mat),"Inherited view insufficient")
        gram = mat@mat.T
        step = torch.linalg.solve(gram+1e-12*gram.diag().mean()*torch.eye(
                                  len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            blocks = (mat.T@step).split([p.numel() for p in params])
            for p,block in zip(params,blocks,strict=True):
                p.add_(block.view_as(p))
    weights = model.export()
    check(error<3e-12 and decode(weights)==selected,"Pointer edit failed")
    return weights,dict(prompts=len(q),constraints=len(goal),history=history,rank=report,
                        changes=old.parameter_changes(before,weights),
                        gradients=(len(history)-1)*len(goal))


def record(data):
    body = dict(data=data,proof=lock(),sources={f:digest((ROOT/f).read_bytes()) for f in FILES})
    return envelope(KIND,body,[transition({},body,"retire_failed_interpretation",0)],
                    "read a surviving table address from the inherited view")


def reopen(pin):
    raw = (ROOT/"student.holo").read_bytes()
    data = open_record(raw,pin,KIND)["data"]
    check(raw==record(data) and data["parent"]==PARENT and data["study"]==PIN and
          data["rollback"]==ident(prior()[0]) and data["native"]==ident(data["weights"]),
          "Wrong lineage")
    selected = decode(data["weights"])
    check(list(selected)==prior()[-1]["choice"],"Changed pointer")
    return data["weights"],selected


def main(mode):
    check(mode in ("record","check"),"Bad mode")
    before,programs,_,table,arm = prior()
    live = list(map(tuple,arm["live"]))
    check(live and programs[-1] not in live and set(live)<=set(table),"No change warranted")
    chosen = min(live,key=rank_key)
    code = old.decode(before)[-1]
    witnesses = []
    for trial in arm["requests"]:
        n,edges = trial["input"]
        g = n,tuple(map(tuple,edges))
        if mark(g,programs[-1],code)[1][0]!="closed":
            witnesses.append(trial["index"])
        check(mark(g,chosen,code)[1][0]=="closed","New evidence fails")
    check(witnesses and list(chosen)==arm["choice"],"No admission witness")
    preserved = [mark(g,chosen,code,True)[1][0] for g in batch(0)+batch(1)]
    check(all(x=="closed" for x in preserved),"Lost old answers")
    print("witnesses",witnesses,"selected",chosen,flush=True)
    weights,edit = fit(chosen)
    data = dict(parent=PARENT,study=PIN,rollback=ident(before),witnesses=witnesses,
                native=ident(weights),weights=weights,retained=len(preserved),edit=edit)
    ref = save("student.holo",record(data),mode=="record")
    check(reopen(ref)[1]==chosen,"Reopen failed")


if __name__=="__main__":
    main(*sys.argv[1:])
