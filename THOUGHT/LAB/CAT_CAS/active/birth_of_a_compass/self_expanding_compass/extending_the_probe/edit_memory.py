"""Edit one slot per justified revision and reconstruct both choices from inherited weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
"""
from functools import lru_cache
from random import Random

from probe_revision import (PARENT,POLICIES,ROOT,check,choose,decode_parent,eligible,ident,
                      incumbent,prior,repeat)
from probe_memory import (Aperture,UNIT,bank,baseline,cli,context,digits,
                          encode,fields,new_prompts,old_prompts,open_record,original,pack,
                          parameter_changes,probes,prompts,prompts_bank,queries,readout,
                          signals,torch,triggers,unit_phasors,wrap,feedback_prompts,
                          digest,tree_prompts,model_prompts,probe_prompts)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "eb4f9a35c0c9ea246b77f81c385709f904f08989e7a1afe4a3820545c4feb4fd"
FIRST = "compass.extension_one.v1"
NEXT = "compass.extension_two.v1"
MEASURE = "compass.conditional_extensions.v1"
DECISIONS = "compass.after_extensions.v1"
SOURCE = ("PROTOCOL.md","repair_question.py","probe_revision.py","edit_memory.py",
          "Revision.lean","../discovering_a_cost_probe/build_questions.py")


@lru_cache(None)
def certificate():
    src = (ROOT/"Revision.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4
          and verify_repair_preserves_lock(skeleton,src)[0],"Statement drift")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    reports = [f"'Revision.{k}' does not depend on any axioms" for k in
               ("ambiguity","carry","veto")]
    reports += ["'Revision.oneImpossible' depends on axioms: [propext, Quot.sound]"]
    check(vote.passed and vote.status=="lean_kernel_verified" and
          vote.certificate_sha256==PROOF and vote.lock_sha256==key and
          vote.compiler_output.splitlines()==reports,"Proof check "+vote.compiler_output[:240])
    return dict(proof=PROOF,lock=key,status=vote.status,reports=reports)


def seal(kind,data):
    return wrap(kind,dict(data=data,proof=certificate(),sources={
                k:digest((ROOT/k).read_bytes()) for k in SOURCE}))


def load(name,kind,pin):
    raw = (ROOT/name).read_bytes()
    data = open_record(raw,pin,kind)["data"]
    check(raw==seal(kind,data),"Changed probe program")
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
def edit_prompts():
    rng = Random(937000002)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(32*6)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    body,old = prior()
    check(decode_parent(weights)==old,"Lost price program")
    q = edit_prompts()
    delta = (readout(Aperture.reopen(weights),q)-
             readout(Aperture.reopen(body["weights"]),q))*3/UNIT
    check(torch.isfinite(delta).all() and (delta-delta.round()).abs().max().item()<.005,
          "Unstable instruction")
    digits = delta.round().int().flatten().tolist()
    check(len(digits)==6 and all(0<=x<4 for x in digits),"Damaged code")
    values = [sum(digits[base+j]<<(2*j) for j in range(3)) for base in (0,3)]
    check(not (values[0]==0 and values[1]) and max(values)<=len(POLICIES),"Invalid edit")
    return [x-1 for x in values if x]


def fit(before,policy):
    width = 2
    check(width==2,"Different precision")
    old = digits(encode(baseline()[1]),width)
    bits = [(1+policy)>>j&1 for j in range(6)]
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(old)),old_prompts(width),
                        new_prompts(width),fields(),triggers(),prompts_bank(),feedback_prompts(),
                        tree_prompts(),model_prompts(),probe_prompts(),edit_prompts()])
    with torch.no_grad():
        target = readout(model,sample)
        start = len(sample)-6+len(decode(before))*3
        target[start:start+len(payload)] += UNIT*torch.tensor(payload,dtype=torch.double)/3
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
    check(error<3e-12 and decode(weights)[-1]==policy,"Failed admission")
    return weights,dict(errors=errors,derivatives=count,width=width,
                        prompts=len(payload),constraints=len(sample),
                        changes=parameter_changes(before,weights))


def first(pin):
    row = load("first.holo",FIRST,pin)
    decoded = decode(row["weights"])
    check(row["ancestor"]==PARENT and row["native"]==ident(row["weights"])
          and not decode(prior()[0]["weights"]) and
          decoded==([row["chosen"]] if row["accepted"] else []),"Invalid first edit")
    return row,decoded


def reopen(pin):
    row = load("next.holo",NEXT,pin)
    before,old = first(row["ancestor"])
    decoded = decode(row["weights"])
    check(row["native"]==ident(row["weights"]) and decoded==old+(
          [row["chosen"]] if row["accepted"] else []),"Invalid second edit")
    check(row["previous"]==(old[-1] if old else incumbent()),"Broken history")
    return row,decoded


def train(write,pin=None):
    if pin is None:
        before = prior()[0]
        row = choose(3,incumbent(),eligible())
        name,kind = "first.holo",FIRST
    else:
        before,old = first(pin)
        row = choose(4,old[-1] if old else incumbent(),before["surviving"])
        if row["accepted"]:
            row["retained"] = repeat(3,row["chosen"])
            valid = next(a for a in before["trials"] if a["id"]==row["chosen"])
            check(valid["fingerprint"]==row["retained"],"Different survivor")
        name,kind = "next.holo",NEXT
    weights = before["weights"]
    info = None
    if row["accepted"]:
        check(row["witness"] and row["evidence"]["rank"][0]==0,"Unwarranted edit")
        weights,info = fit(weights,row["chosen"])
    print("Revision",row["rank"],row["baseline"],row["policy"],row["evidence"]["rank"],
          row["accepted"],row["surviving"],flush=True)
    row.update(ancestor=pin or PARENT,weights=weights,fit=info,native=ident(weights))
    key = save(name,seal(kind,row),write)
    (first if pin is None else reopen)(key)


if __name__=="__main__":
    import sys
    step = sys.argv.pop(1)
    check(step in ("first","next"),"Use first or next")
    train(*cli(int(step=="next")))
