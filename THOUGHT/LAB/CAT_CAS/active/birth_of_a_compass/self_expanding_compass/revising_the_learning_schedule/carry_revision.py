"""Store the selected durations, trust program and validation decision beside the previous native reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from functools import lru_cache
from random import Random
import sys

from records import (ROOT,PARENT,LEARN,WEIGHTS,ANCESTOR,check,save,sources,read,digest,
                     ident,open_record,parent_choice)
import remember as base
from remember import (Aperture,UNIT,access,constraints,readout,sensor,student,torch,unit_phasors,
                      extract_locked_skeleton,verify_repair_preserves_lock,compass_verification,old)
from reader_process import learn,validate,DURATIONS,GATES
from apply_order import replay

PROOF = "3838f4afcd8bbef694bd849b22049c64a6c3c8e7c3d0ee8ca889c63684667893"
NAMES = ["Revision."+s for s in ("account","past","forget","difference")]
FILES = ("Revision.lean","carry_revision.py")


@lru_cache(None)
def proof():
    src = ROOT/"Revision.lean"
    text = src.read_text()
    skeleton,seal = extract_locked_skeleton(text)
    check(skeleton.count("PROOF_SLOT:")==4 and verify_repair_preserves_lock(skeleton,text)[0]
          and digest(text.encode())==PROOF,"Unsealed statement")
    vote = compass_verification.proof(src,NAMES)
    check(vote["status"]=="lean_kernel_verified" and vote["sha256"]==PROOF,"Proof failure")
    return dict(kernel=vote,lock=seal)


@lru_cache(None)
def original():
    before,program = base.reopen(ANCESTOR)
    data = open_record((PARENT/"learner.holo").read_bytes(),ANCESTOR,base.KIND)["data"]
    return before,program,data["fit"]["layout"]


def recover(pin):
    result = read("experience.holo",pin,LEARN)
    check(result["ancestor"]==ANCESTOR and result["sources"]==sources(*result["sources"])
          and result["reader"]==[original()[1][0],parent_choice()],"Changed development")
    data = result["data"]
    selection = learn(data["initial"],data["more"])
    decision = validate(selection["proposal"],data["validation"])
    check(selection==data["selection"] and decision==data["decision"],"Unreproducible edit")
    return [*decision["proposal"],int(decision["accepted"])]


@lru_cache(None)
def prompts():
    rng = Random(81196129)
    z = [rng.choice([1,-1,1j,-1j]) for _ in range(32*5)]
    return unit_phasors(torch.tensor(z,dtype=torch.complex128).view(-1,2,16))


def encode(program):
    key,gate,adopt = program
    check(0<=key<len(DURATIONS) and 0<=gate<len(GATES) and adopt in (0,1),"Unknown program")
    addr = 1+(key*len(GATES)+gate)*2+adopt
    return [(addr>>(2*i))&3 for i in range(5)]


@torch.no_grad()
def decode(weights,view):
    before = original()[0]
    a,b = [access.observe(Aperture.reopen(w),prompts(),view) for w in (before,weights)]
    response = (b-a)*3/UNIT
    digits = response.round().int().tolist()
    check(len(digits)==5 and (response-response.round()).abs().max().item()<.005 and
          all(0<=x<4 for x in digits),"Unreadable edit")
    if not any(digits):
        return []
    n = sum(x<<(2*i) for i,x in enumerate(digits))-1
    program = [*divmod(n//2,len(GATES)),n%2]
    check(encode(program)==digits,"Bad readout")
    return program


def fit(code):
    before,previous,layout = original()
    network = Aperture.reopen(before)
    params = [v for v in network.parameters() if v.requires_grad]
    k = sensor.previous.reference()[2]
    fixed = constraints()[:-24]
    moved = torch.cat([access.prompts(),student.coordinates(),sensor.previous.basis(),
                       sensor.prompts(),old.prior.parent["prompts"](),old.prior.prompts(),
                       old.parent.prompts(),old.prompts()])

    def inherited():
        return base.directions(network,params,layout,torch.cat([
            access.gradient(network,fixed,params,0),access.gradient(network,moved,params,k)]))

    report = []
    protected = inherited()
    for view in [v for v in range(len(access.VIEWS)) if v not in [0,k,*layout]]+[0,k,*layout]:
        rows = torch.cat([protected,access.gradient(network,prompts(),params,view)])
        item = access.diagnose(rows,view)
        report.append(item)
        if item["rank"]==len(rows):
            break
    else:
        raise ValueError("No capacity for a schedule edit")

    @torch.no_grad()
    def responses():
        return torch.cat([readout(network,fixed),access.observe(network,moved,k),
                          base.response(network,layout),access.observe(network,prompts(),view)])

    target = responses()
    target[-5:] += torch.tensor(encode(code),dtype=torch.double)*UNIT/3
    errors = []
    for step in range(8):
        residual = target-responses()
        error = residual.abs().max().item()
        errors.append(error.hex())
        if error<3e-12:
            break
        if step:
            rows = torch.cat([inherited(),access.gradient(network,prompts(),params,view)])
        gram = rows@rows.T
        delta = rows.T@torch.linalg.solve(gram+torch.eye(len(rows),dtype=gram.dtype)*
                                         (gram.diag().mean()*1e-12),residual)
        with torch.no_grad():
            for p,d in zip(params,delta.split([v.numel() for v in params]),strict=True):
                p.add_(d.view_as(p))
    after = network.export()
    check(error<3e-12 and decode(after,view)==code and
          base.confirm(after,layout)==previous and not decode(before,view),"Failed retention")
    return after,dict(view=view,rank=report,errors=errors,constraints=len(target),
                      gradients=(len(errors)-1)*len(target),changes=old.old.parameter_changes(before,after))


def reopen(pin):
    result = read("revision.holo",pin,WEIGHTS)
    before,original_model,layout = original()
    weights = result["weights"]
    view = result["write"]["view"]
    learned = decode(weights,view)
    check(result["ancestor"]==ANCESTOR and result["rollback"]==ident(before)
          and result["native"]==ident(weights) and not decode(before,view)
          and result["proof"]==proof() and result["sources"]==sources(*FILES)
          and learned==recover(result["experience"]),"Changed revision")
    program = base.confirm(weights,layout)
    check(program==original_model and old.decode(weights)==old.decode(before)
          and old.current(weights)==old.current(before),"Lost inherited function")
    _,_,ordering,retained = replay(weights)
    legacy = 8*ordering[0][1]+ordering[0][2]
    check(legacy==parent_choice(),"Lost order")
    return dict(spec=[program[0],legacy],program=learned,retention=retained)


def main(mode,pin):
    live = proof()
    code = recover(pin)
    print("Edit",code,"rule",original()[1][0],flush=True)
    after,bill = fit(code)
    result = dict(ancestor=ANCESTOR,experience=pin,proof=live,write=bill,weights=after,
                  native=ident(after),rollback=ident(original()[0]),sources=sources(*FILES))
    model = save("revision.holo",mode,result,WEIGHTS)
    check(reopen(model)["program"]==code,"Lost program")
    print("Changes",sum(bill["changes"].values()),"Residuals",bill["errors"])


if __name__=="__main__":
    main(*sys.argv[1:])
