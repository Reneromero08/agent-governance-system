"""Bind the reader to a new native field, earlier decision prompts and checked claims.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
"""
from functools import lru_cache
from random import Random

from evidence_value import (ANCHOR,BASE,PREV,archive,check,digest,ident,lineage,programs)
from challenge import cli,pack,open_record,wrap
from routing import recover
from growth import (Aperture,UNIT,bank,context,parameter_changes,queries,readout,
                    signals,torch,unit_phasors)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "3ef2774f0e62b2b4d9c3d0211b954f1dd41ff05ef9a0d074fdc501f685196735"
SOURCES = ("PROTOCOL.md","Value.lean","trial_worlds.py","evidence_value.py",
           "policy_value.py","measure_value.py","study_value.py","test_value.py")
KIND = "compass.value.v1"
PLAN = "compass.value_choices.v1"
NBITS = 13


@lru_cache(None)
def certificate():
    src = (BASE/"Value.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(skeleton,src)[0],"Changed proof")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    reports = ["'Value."+name+"' "+("depends on axioms: [propext]" if name=="cache"
               else "does not depend on any axioms") for name in ("repeatFilter","exhausted","cache","use")]
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.lock_sha256==key and
          vote.certificate_sha256==PROOF and vote.compiler_output.splitlines()==reports,
          "Kernel verification failed "+vote.compiler_output[:300])
    return dict(proof=PROOF,lock=key,status=vote.status,claims=reports)


def seal(kind,data):
    return wrap(kind,dict(data=data,proof=certificate(),inputs={
                k:digest((BASE/k).read_bytes()) for k in SOURCES}))


def save(name,data,write):
    raw = data if isinstance(data,bytes) else pack(data)+b"\n"
    p = BASE/name
    if write and not p.exists():
        with p.open("xb") as out:
            out.write(raw)
    check(p.read_bytes()==raw,"Replay mismatch "+name)
    print(name,len(raw),digest(raw),flush=True)
    return digest(raw)


def load(name,kind,sha):
    raw = (BASE/name).read_bytes()
    data = open_record(raw,sha,kind)["data"]
    check(raw==seal(kind,data),"Changed interpreter")
    return data


def encode(index):
    check(0<=index<len(programs())<1<<NBITS,"Unknown program")
    return [((index+1)>>i)&1 for i in range(NBITS)]


@lru_cache(None)
def probes():
    rng = Random(817739022)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(NBITS*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode_policy(weights):
    parent,guard,_,_ = lineage()
    check(recover(weights,parent["field"])==guard,"Previous readout lost")
    q = probes()
    z = (readout(Aperture.reopen(weights),q)-
         readout(Aperture.reopen(parent["weights"]),q))/UNIT
    check(torch.isfinite(z).all() and (z-z.round()).abs().max().item()<.005,"Unstable program")
    values = z.round().int().flatten().tolist()
    chosen = sum(bit<<j for j,bit in enumerate(values))-1
    check(encode(chosen)==values,"Invalid new field")
    return chosen


def fit(index):
    # Extend the inherited constrained readout without reusing a guard bit.
    before = lineage()[0]["weights"]
    model = Aperture.reopen(before)
    q = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),probes()])
    with torch.no_grad():
        target = readout(model,q)
        target[-NBITS:] += UNIT*torch.tensor(encode(index),dtype=torch.double)
    parameters = [p for p in model.parameters() if p.requires_grad]
    residuals,count = [],0
    for _ in range(7):
        with torch.no_grad():
            residual = target-readout(model,q)
            error = residual.abs().max().item()
            residuals.append(error.hex())
            if error<3e-12:
                break
        rows = []
        for off in range(0,len(q),32):
            y = readout(model,q[off:off+32])
            for j,signal in enumerate(y):
                grad = torch.autograd.grad(signal,parameters,retain_graph=j+1<len(y),allow_unused=True)
                rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                       for p,g in zip(parameters,grad,strict=True)]))
        count += len(rows)
        mat = torch.stack(rows)
        gram = mat@mat.T
        step = torch.linalg.solve(gram+1e-12*gram.diag().mean()*torch.eye(
                                  len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            blocks = (mat.T@step).split([p.numel() for p in parameters])
            for p,block in zip(parameters,blocks,strict=True):
                p.add_(block.view_as(p))
    weights = model.export()
    check(error<3e-12 and decode_policy(weights)==index,"Admission failed")
    return weights,dict(errors=residuals,derivatives=count,changes=parameter_changes(before,weights))


def restart(sha):
    body = load("learning.holo",KIND,sha)
    parent,guard,_,_ = lineage()
    check(digest(body["parent"].encode())==ANCHOR and ident(archive())==ident(body["archive"]),
          "Missing parent or archive")
    check(recover(parent["weights"],parent["field"])==guard,"Rollback failed")
    if body["kept"]:
        index = decode_policy(body["weights"])
        check(ident(body["weights"])==body["native"],"Wrong native state")
    else:
        check(body["weights"] is None,"Unapproved update")
        index = body["winner"]
    check(index==body["winner"] and ident(programs()[index])==body["instruction"],
          "Lost policy")
    return body,programs()[index]
