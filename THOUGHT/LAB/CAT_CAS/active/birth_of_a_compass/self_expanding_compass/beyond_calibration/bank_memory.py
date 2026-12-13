"""Preserve the selected composition program and its alternative continuations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from random import Random
import sys

from reader_bank import PARENT,ROOT,Search,check,digest,ident,previous,programs,start
from new_panels import panel,tests
from bank_development import learn
from memory_menu import (Aperture,UNIT,bank,baseline,cli,context,decode as inherited,digits,
                         encode,fields,new_prompts,old_prompts,open_record,original,pack,
                         parameter_changes,probes,prompts,queries,readout,signals,torch,
                         triggers,unit_phasors,wrap)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "50268fec18d0f56170a9d3b2522f8bbf9fb374695d641ad5b73a3868448cce3b"
SOURCE = ("PROTOCOL.md","Continuations.lean","reader_bank.py","new_panels.py","bank_development.py",
          "bank_memory.py","test_bank.py","../changing_the_menu/simple_pair.py")
KIND = "compass.continuations.v1"
PICKS = "compass.continuation_circuits.v1"
MOVES = "compass.continuation_transfers.v1"


@lru_cache(None)
def certificate():
    src = (ROOT/"Continuations.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==3 and
          verify_repair_preserves_lock(skeleton,src)[0],"Changed proof")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    reports = ["'Continuations.competing' depends on axioms: [propext, Classical.choice, Quot.sound]",
               "'Continuations.parity' does not depend on any axioms",
               "'Continuations.family' does not depend on any axioms"]
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.lock_sha256==key and
          vote.certificate_sha256==PROOF and vote.compiler_output.splitlines()==reports,
          "Kernel verification "+vote.compiler_output[:250])
    return dict(proof=PROOF,lock=key,status=vote.status,reports=reports)


def seal(kind,data):
    return wrap(kind,dict(data=data,proof=certificate(),sources={
                k:digest((ROOT/k).read_bytes()) for k in SOURCE}))


def load(name,kind,pin):
    raw = (ROOT/name).read_bytes()
    data = open_record(raw,pin,kind)["data"]
    check(raw==seal(kind,data),"Changed continuation reader")
    return data


def save(name,data,write):
    path = ROOT/name
    raw = data if isinstance(data,bytes) else pack(data)+b"\n"
    if write and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,len(raw),digest(raw),flush=True)
    return digest(raw)


@lru_cache(None)
def prompts_bank():
    rng = Random(881221617)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(4*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    p,earlier = previous()
    check(inherited(weights)==earlier,"Incompatible inherited fields")
    q = prompts_bank()
    change = (readout(Aperture.reopen(weights),q)-
              readout(Aperture.reopen(p["weights"]),q))*3/UNIT
    check(torch.isfinite(change).all() and (change-change.round()).abs().max().item()<.005,
          "Unstable policy")
    values = change.round().int().flatten().tolist()
    check(all(0<=v<=3 for v in values),"Out of range digit")
    word = sum(v<<(2*j) for j,v in enumerate(values))
    if not word:
        return None
    check(1<=word<=len(programs()),"Bad code")
    return word-1


def fit(index):
    p = previous()[0]
    before = p["weights"]
    width = p["fit"]["width"]
    check(width==2,"Different precision")
    old = digits(encode(baseline()[1]),width)
    bits = [(index+1)>>j&1 for j in range(8)]
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(old)),old_prompts(width),
                        new_prompts(width),fields(),triggers(),prompts_bank()])
    with torch.no_grad():
        target = readout(model,sample)
        target[-len(payload):] += UNIT*torch.tensor(payload,dtype=torch.double)/3
    params = [p for p in model.parameters() if p.requires_grad]
    errors,count = [],0
    for _ in range(7):
        with torch.no_grad():
            residual = target-readout(model,sample)
            error = residual.abs().max().item()
            print("Fit",width,len(bits),len(sample),error,flush=True)
            errors.append(error.hex())
            if error<3e-12:
                break
        rows = []
        for off in range(0,len(sample),32):
            y = readout(model,sample[off:off+32])
            for j,signal in enumerate(y):
                grad = torch.autograd.grad(signal,params,retain_graph=j+1<len(y),allow_unused=True)
                rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                       for p,g in zip(params,grad,strict=True)]))
        count += len(rows)
        mat = torch.stack(rows)
        gram = mat@mat.T
        step = torch.linalg.solve(gram+1e-12*gram.diag().mean()*torch.eye(
                                  len(gram),dtype=gram.dtype),residual)
        with torch.no_grad():
            blocks = (mat.T@step).split([p.numel() for p in params])
            for p,block in zip(params,blocks,strict=True):
                p.add_(block.view_as(p))
    weights = model.export()
    check(error<3e-12 and decode(weights)==index,"Failed admission")
    return weights,dict(errors=errors,derivatives=count,width=width,
                        prompts=len(payload),constraints=len(sample),
                        changes=parameter_changes(before,weights))


def reopen(pin):
    data = load("model.holo",KIND,pin)
    check(data["ancestor"]==PARENT and data["native"]==ident(data["weights"]) and
          ident(start()[1])==ident(data["state"]) and ident(programs())==ident(data["programs"]),
          "Broken lineage")
    policy = decode(data["weights"])
    check(decode(previous()[0]["weights"]) is None and
          policy==(data["winner"] if data["accepted"] else None),"Policy or rollback drift")
    return data,policy


def train(write):
    record = learn()
    idx = record["winner"]
    print("Parent",record["totals"][0],"winner",idx,programs()[idx],record["totals"][idx+1],
          "accepted",record["accepted"],flush=True)
    if record["accepted"]:
        weights,log = fit(idx)
    else:
        weights,log = previous()[0]["weights"],None
    record.update(weights=weights,native=ident(weights),ancestor=PARENT,state=start()[1],fit=log)
    pin = save("model.holo",seal(KIND,record),write)
    reopen(pin)


def bind(write,pin):
    _,policy = reopen(pin)
    check(policy is not None,"Policy rejected")
    rows = []
    for seed,kind,n in tests():
        w = panel(seed,kind,n,0)
        selector = Search(w)
        picks = selector.arms(policy)
        rows.append(dict(seed=seed,source=ident(vars(w)),picks=picks,products=selector.table))
        if len(rows)%32==0:
            print("Bound",len(rows),flush=True)
    check(len(rows)==len({r["source"] for r in rows})==128,"Duplicate source")
    save("questions.holo",seal(PICKS,dict(parent=pin,rows=rows)),write)


if __name__=="__main__":
    mode = sys.argv.pop(1)
    if mode=="train":
        train(*cli(0))
    elif mode=="bind":
        bind(*cli(1))
    else:
        raise ValueError("Use train or bind")
