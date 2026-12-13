"""Store the synthesized arithmetic and probe search in the inherited native reader with rollback.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
from functools import lru_cache
from random import Random

from learn_probes import (PARENT,ROOT,STRATEGIES,BINARY,NAMES,UNARY,check,discover,reopen as parent)
from decision_memory import decode as inherited,model_prompts
from tree_memory import (Aperture,UNIT,bank,baseline,cli,context,digits,
                         encode,fields,new_prompts,old_prompts,open_record,original,pack,
                         parameter_changes,probes,prompts,prompts_bank,queries,readout,
                         signals,torch,triggers,unit_phasors,wrap,feedback_prompts,
                         digest,ident,tree_prompts,)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "a60071d0c04e637db02ea3c7853611626966d84225b639fa963745574685b4f4"
KIND = "compass.price_observation.v1"
TREES = "compass.price_calibration.v1"
MOVES = "compass.price_adjustments.v1"
SOURCE = ("PROTOCOL.md","Probe.lean","learn_probes.py","build_questions.py",
          "probe_memory.py","bind_probes.py","../interacting_requests/pilot_effects.py",
          "../interacting_requests/infer_rule.py","../learning_when_to_stop/decision_tasks.py")
ALPHABET = NAMES+UNARY+BINARY
BITS = 44


@lru_cache(None)
def previous():
    return parent(PARENT)


@lru_cache(None)
def certificate():
    src = (ROOT/"Probe.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4
          and verify_repair_preserves_lock(skeleton,src)[0],"Statement drift")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    reports = ["'Probe.sameStop' depends on axioms: [propext]",
               "'Probe.identicalHistory' depends on axioms: [Quot.sound]",
               "'Probe.preserved' does not depend on any axioms",
               "'Probe.transport' does not depend on any axioms"]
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


def tokens(expr):
    if isinstance(expr,str):
        check(expr in NAMES,"Bad leaf")
        return [expr]
    op = expr[0]
    check((op in UNARY and len(expr)==2) or (op in BINARY and len(expr)==3),"Bad tree")
    return [op]+[t for sub in expr[1:] for t in tokens(sub)]


def encode_policy(policy):
    i,weight,expr = policy
    symbols = tokens(expr)
    check(0<=i<len(STRATEGIES)<256 and 0<weight<256 and len(symbols)<=7,"Program overflow")
    return 1+i+(weight<<8)+sum((1+ALPHABET.index(t))<<(16+4*j) for j,t in enumerate(symbols))


def parse(code):
    remaining = code>>16
    def read():
        nonlocal remaining
        token = remaining&15
        remaining >>= 4
        check(1<=token<=len(ALPHABET),"Invalid token")
        t = ALPHABET[token-1]
        if t in NAMES:
            return t
        if t in UNARY:
            return [t,read()]
        return [t,read(),read()]
    out = [(code&255)-1,(code>>8)&255,read()]
    check(encode_policy(out)==code,"Noncanonical program")
    return out


@lru_cache(None)
def probe_prompts():
    rng = Random(925001015)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(32*(BITS//2))],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@torch.no_grad()
def decode(weights):
    p,old = previous()
    check(inherited(weights)==old,"Lost earlier stopping rule")
    q = probe_prompts()
    out = (readout(Aperture.reopen(weights),q)-
           readout(Aperture.reopen(p["weights"]),q))*3/UNIT
    check(torch.isfinite(out).all() and (out-out.round()).abs().max().item()<.005,"Unstable code")
    symbols = out.round().int().flatten().tolist()
    check(len(symbols)==BITS//2 and all(0<=v<4 for v in symbols),"Corrupt symbols")
    value = sum(v<<(2*j) for j,v in enumerate(symbols))
    return parse(value) if value else None


def fit(policy):
    p = previous()[0]
    before = p["weights"]
    width = p["fit"]["width"]
    check(width==2,"Different precision")
    old = digits(encode(baseline()[1]),width)
    bits = [encode_policy(policy)>>j&1 for j in range(BITS)]
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(old)),old_prompts(width),
                        new_prompts(width),fields(),triggers(),prompts_bank(),feedback_prompts(),
                        tree_prompts(),model_prompts(),probe_prompts()])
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
    check(error<3e-12 and decode(weights)==policy,"Failed admission")
    return weights,dict(errors=errors,derivatives=count,width=width,
                        prompts=len(payload),constraints=len(sample),
                        changes=parameter_changes(before,weights))


def reopen(pin):
    body = load("model.holo",KIND,pin)
    check(body["ancestor"]==PARENT and body["native"]==ident(body["weights"]),"Broken lineage")
    policy = decode(body["weights"])
    check(policy==(body["chosen"] if body["accepted"] else None) and
          decode(previous()[0]["weights"]) is None,"Wrong policy or rollback")
    return body,policy


def train(write):
    observation = discover()
    if observation["accepted"]:
        print("Synthesis",observation["chosen"],"ties",len(observation["ties"]),flush=True)
        weights,fit_info = fit(observation["chosen"])
    else:
        weights,fit_info = previous()[0]["weights"],None
    observation.update(ancestor=PARENT,native=ident(weights),weights=weights,fit=fit_info)
    pin = save("model.holo",seal(KIND,observation),write)
    reopen(pin)


if __name__=="__main__":
    train(*cli(0))
