"""Carry the learned construction procedure and a working fitted response model through EIGEN_BUDDY.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from functools import lru_cache
from random import Random
import sys

from apparatus import HERE,ORDER,PARENT,check,digest,ident,open_record,parcel,save
from buy import KIND as STUDY
from induction import RULES,Filter,CALIBRATION,TRAIN,FUTURE,winner
import embed_order as old
from embed_order import (Aperture,UNIT,access,constraints,readout,sensor,student,torch,unit_phasors,
                         extract_locked_skeleton,verify_repair_preserves_lock,compass_verification)

LEARNING = "31813f57f4ecd1354e9b333d7fb88f45cfa9128bf8a95b57b77ad72473036298"
PROOF = "897b6c75b49cd3bb88842977f265c5a509ab7f951a76227370a4972112cd15e9"
KIND = "compass.predictive_construction.v1"
NAMES = ["Inference."+k for k in ("unique","conserved","policy","redraw")]
FILES = ("Inference.lean","remember.py")
# Each integer occupies four base-four response digits. Six addresses
# and a complete 4 by 6 response matrix plus a 4 by 4 transition matrix.
NUM = 4*(3+2+6+4*6+4*4)


@lru_cache(None)
def recovery():
    data = open_record((HERE/"learning.holo").read_bytes(),LEARNING,STUDY)
    for name,pin in data["source"].items():
        check(digest((HERE/name).read_bytes())==pin,"Disposable development code")
    return data["study"]


@lru_cache(None)
def proof():
    path = HERE/"Inference.lean"
    source = path.read_text()
    frozen,lock = extract_locked_skeleton(source)
    check(frozen.count("PROOF_SLOT:")==4 and verify_repair_preserves_lock(frozen,source)[0]
          and digest(source.encode())==PROOF,"Changed statement")
    vote = compass_verification.proof(path,NAMES)
    check(vote["status"]=="lean_kernel_verified" and vote["sha256"]==PROOF,"Wrong proof")
    return dict(kernel=vote,lock=lock)


@lru_cache(None)
def prompts():
    rng = Random(9108405)
    raw = [rng.choice([1,-1,1j,-1j]) for _ in range(32*NUM)]
    return unit_phasors(torch.tensor(raw,dtype=torch.complex128).view(-1,2,16))


def encode(program):
    rule,orders,m = program
    values = rule+[len(m["e"]),m["w"]]+orders+sum(m["e"],[])+sum(m["q"],[])
    check(len(values)*4<=NUM and all(0<=i<256 for i in values),"Model too large")
    return [x>>j&3 for x in values for j in (0,2,4,6)]+[0]*(NUM-4*len(values))


@lru_cache(None)
def ancestor():
    return old.reopen(PARENT)


def segments(layout):
    check(1<=len(layout)<=len(access.VIEWS) and len(set(layout))==len(layout)
          and all(0<=v<len(access.VIEWS) for v in layout),"Invalid readout schedule")
    return zip(layout,prompts().tensor_split(len(layout)),strict=True)


def response(model,layout):
    return torch.cat([access.observe(model,x,v) for v,x in segments(layout)])


def directions(model,params,layout,old_rows):
    return torch.cat([old_rows]+[access.gradient(model,x,params,v) for v,x in segments(layout)])


def find_space(model,params,k,old_rows):
    # Extend the old single-view search to balanced allocations of
    # the same prompt sequence. No case or answer enters this test.
    candidates = [k]+[j for j in range(len(access.VIEWS)) if j!=k]
    report,capacity = [],[]
    for v in candidates:
        layout = [v]
        jac = directions(model,params,layout,old_rows)
        test = access.diagnose(jac,layout)
        report.append(test)
        if test["rank"]==len(jac):
            return layout,report,jac
        capacity.append((test["rank"]-len(old_rows),v))
        ordered = sorted(capacity,reverse=True)
        for n in range(2,len(ordered)+1):
            if ordered[n-1][0]*n<NUM:
                continue
            layout = sorted(j for _,j in ordered[:n])
            if any(t["view"]==layout for t in report):
                continue
            jac = directions(model,params,layout,old_rows)
            test = access.diagnose(jac,layout)
            report.append(test)
            if test["rank"]==len(jac):
                return layout,report,jac
    raise ValueError("No independent allocation")


@torch.no_grad()
def decode(weights,layout):
    base = response(Aperture.reopen(ancestor()),layout)
    raw = (response(Aperture.reopen(weights),layout)-base)*3/UNIT
    check(torch.isfinite(raw).all() and (raw-raw.round()).abs().max().item()<.005,
          "Ambiguous model digits")
    d = raw.round().int().tolist()
    check(len(d)==NUM and all(0<=j<4 for j in d),"Malformed digits")
    if not any(d):
        return []
    data = [sum(d[i+j]<<(2*j) for j in range(4)) for i in range(0,NUM,4)]
    rule,k,w,arms = data[:3],data[3],data[4],data[5:11]
    check(tuple(rule) in RULES and 1<=k<=4 and w in (1,2,4,8) and
          len(set(arms))==6 and max(arms)<65,"Broken program")
    offset = 11+6*k
    E = [data[11+6*j:17+6*j] for j in range(k)]
    Q = [data[offset+k*j:offset+k*(j+1)] for j in range(k)]
    program = [rule,arms,dict(w=w,e=E,q=Q)]
    check(d==encode(program) and all(0<z<63 for z in sum(E,[])) and
          all(0<z<128 for z in sum(Q,[])),"Invalid response distribution")
    return program


def fit(before,program):
    k = sensor.previous.reference()[2]
    model = Aperture.reopen(before)
    fixed = constraints()[:-24]
    moved = torch.cat([access.prompts(),student.coordinates(),sensor.previous.basis(),
                       sensor.prompts(),old.prior.parent["prompts"](),old.prior.prompts(),
                       old.parent.prompts(),old.prompts()])
    parameters = [p for p in model.parameters() if p.requires_grad]

    def previous_rows():
        return torch.cat([access.gradient(model,fixed,parameters,0),
                          access.gradient(model,moved,parameters,k)])

    layout,diagnosis,jac = find_space(model,parameters,k,previous_rows())
    check(not decode(before,layout),"Existing channel occupied")

    @torch.no_grad()
    def view():
        return torch.cat([readout(model,fixed),access.observe(model,moved,k),response(model,layout)])

    target = view()
    target[-NUM:] += torch.tensor(encode(program),dtype=torch.double)*UNIT/3
    errors = []
    for step in range(8):
        residual = target-view()
        worst = residual.abs().max().item()
        errors.append(worst.hex())
        if worst<3e-12:
            break
        if step:
            jac = directions(model,parameters,layout,previous_rows())
        gram = jac@jac.T
        update = torch.linalg.solve(gram+torch.eye(len(jac),dtype=gram.dtype)*
                                    (gram.diag().mean()*1e-12),residual)
        parts = (jac.T@update).split([v.numel() for v in parameters])
        with torch.no_grad():
            for v,delta in zip(parameters,parts,strict=True):
                v.add_(delta.view_as(v))
    state = model.export()
    check(worst<3e-12 and decode(state,layout)==program,"Program write failed")
    return state,dict(errors=errors,rank=diagnosis,layout=layout,constraints=len(target),
                gradients=(len(errors)-1)*len(target),changes=old.old.parameter_changes(before,state))


def first(study):
    i = study["first"]
    record = study["examples"][i]
    j = winner(record["models"],study["rule"])
    check(j==study["chosen"][i] and j and study["loss"]<study["baseline"] and
          record["later"][j]<record["later"][0],"No time-dependent gain")
    return [study["rule"],record["orders"],record["models"][j]["model"]]


def confirm(weights,layout):
    study = recovery()
    program = decode(weights,layout)
    check(program==first(study),"Lost construction or model")
    i = study["first"]
    r = study["examples"][i]
    controller = Filter(program[-1])
    v = controller.predict(CALIBRATION[TRAIN:],bytes.fromhex(r["cal"])[TRAIN:])
    score = controller.predict(FUTURE,bytes.fromhex(r["more"]))
    j = study["chosen"][i]
    check(v==r["models"][j]["cost"] and score==r["later"][j],"Incorrect predictions")
    return program


def seal(data):
    return parcel(KIND,dict(data=data,proof=proof(),sources={
        f:digest((HERE/f).read_bytes()) for f in FILES}),"carry_the_forecaster_and_its_construction")


def reopen(pin):
    raw = (HERE/"learner.holo").read_bytes()
    body = open_record(raw,pin,KIND)["data"]
    before = ancestor()
    after = body["weights"]
    layout = body["fit"]["layout"]
    check(raw==seal(body) and body["parent"]==PARENT and body["training"]==LEARNING and
          body["rollback"]==ident(before) and not decode(before,layout) and body["native"]==ident(after)
          and old.decode(after)==old.decode(before) and old.current(after)==old.current(before),
          "Damaged inheritance")
    return after,confirm(after,layout)


def main(mode):
    proof()
    study = recovery()
    before = ancestor()
    print("Program",first(study)[:2],flush=True)
    after,bill = fit(before,first(study))
    body = dict(parent=PARENT,training=LEARNING,native=ident(after),weights=after,fit=bill,
                rollback=ident(before))
    pin = save("learner.holo",mode,seal(body))
    check(reopen(pin)[0]==after,"Lost weights")
    print("Complete",bill["errors"],sum(bill["changes"].values()),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
