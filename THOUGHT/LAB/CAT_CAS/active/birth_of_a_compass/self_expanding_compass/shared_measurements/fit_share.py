"""Learn a communication-aware stopping policy from finite coloring failures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks
"""
from functools import lru_cache
from itertools import product
from random import Random

from share_base import (KIND,PIN,PLACE,READER,check,cli,ident,load,recall,reopen,save,seal,unpack)
from encode_sender import paint
from plan_inquiry import Menu, Planner
from inquiry_core import (Aperture, bank, context, parameter_changes, readout,
                          torch, unit_phasors)
from fibers import draw, edge, parity, values

CLAUSES = tuple(product((-1,0,1), repeat=3))
SUPPORTS = tuple(product((0,1,2), repeat=3))
UNIT = 2**-17


def types(observations):
    return tuple(2 if len(s)>1 else next(iter(s)) for s in observations)


def branches(signature):
    return [(0,1) if s==2 else (s,) for s in signature]


def baseline(size, policy):
    # Enter with an already known local answer. Execute the inherited
    # stopping rule on the remaining contexts for each answer.
    leaves = []
    for y in range(3):
        roles = tuple((g,y) for g in range(size) if y in edge(g))
        plan = Planner(Menu(roles, (), 1)).build(policy, ())
        check(plan["tree"][0]=="output", "Local state still ambiguous")
        leaves.append(dict(plan["tree"][1]))
    return paint(leaves,2)


@lru_cache(None)
def transmit(signature):
    # This function supplies pass/fail feedback without naming a
    # successful support. Receiver sees the same parity through its word.
    groups = {}
    for g, answers in enumerate(branches(signature)):
        for u in answers:
            for y in edge(g):
                groups.setdefault((u,y),{})[g,u] = y
    colors, count, _ = paint(list(groups.values()),2)
    if colors is None:
        return None,count
    table = [[0]*3 for _ in range(2)]
    for (u,y), color in zip(groups,colors,strict=True):
        table[u][y] = color
    return table,count


def match(term, signature):
    return all(t < 0 or t == s for t,s in zip(term,signature,strict=True))


def predict(program,signature):
    return any(match(CLAUSES[k],signature) for k in program)


def exhaustive(signature):
    # An independent six-bit truth table for all binary encoders.
    for code in range(64):
        if all(((code >> (3*u+a)) ^ (code >> (3*u+b))) & 1
               for i,U in enumerate(branches(signature)) for u in U for a,b in [edge(i)]):
            return True
    return False


def samples(start,n):
    all_rows = []
    for i in range(n):
        w = draw(8,start+i)
        words = [values(f) for f in w["fibers"]]
        for m in range(1,256):
            response = types([{parity(m,x) for x in vs} for vs in words])
            all_rows.append((response,transmit(response)[0] is not None))
    return all_rows


def induce(examples):
    rejected = set()
    positives = set()
    for x,y in examples:
        (positives if y else rejected).add(x)
    keep = {i for i,p in enumerate(CLAUSES) if not any(match(p,x) for x in rejected)}
    selected = []
    while positives:
        options = [(sum(match(CLAUSES[k],x) for x in positives), CLAUSES[k].count(-1), -k)
                   for k in keep]
        if not options or max(options)[0]==0:
            break
        ix = -max(options)[2]
        selected.append(ix)
        positives = {x for x in positives if not match(CLAUSES[ix],x)}
    return sorted(selected)


@lru_cache(None)
def queries():
    r = Random(273987)
    z = torch.tensor([r.choice((1,-1,1j,-1j)) for _ in range(27*32)],dtype=torch.complex128)
    return unit_phasors(z.view(27,2,16))


@torch.no_grad()
def extract(prior, altered):
    fixed = readout(Aperture.reopen(prior),queries())
    output = readout(Aperture.reopen(altered),queries())
    offsets = (output-fixed)/UNIT
    check(torch.isfinite(offsets).all() and (offsets-offsets.round()).abs().max().item()<.005 and
          set(offsets.round().int().tolist()) <= {0,1},"Unstable policy")
    return [i for i,x in enumerate(offsets.round().tolist()) if x]


def install(weights, program):
    net = Aperture.reopen(weights)
    prompts = torch.cat([context()[:87],context()[855:],bank()[:60],queries()])
    with torch.no_grad():
        target = readout(net,prompts)
        target[-27:] += UNIT*torch.tensor([int(j in program) for j in range(27)],dtype=torch.double)
    params = [v for v in net.parameters() if v.requires_grad]
    errors = []
    gradients = 0
    for _ in range(7):
        with torch.no_grad():
            residual = target-readout(net,prompts)
            errors.append(residual.abs().max().item().hex())
            if residual.abs().max().item() < 3e-12:
                break
        rows = []
        for start in range(0,len(prompts),32):
            out = readout(net,prompts[start:start+32])
            for i in range(len(out)):
                dx = torch.autograd.grad(out[i],params,retain_graph=i+1<len(out),allow_unused=True)
                rows.append(torch.cat([(torch.zeros_like(p) if v is None else v).flatten()
                                       for v,p in zip(dx,params,strict=True)]))
        gradients += len(rows)
        J = torch.stack(rows)
        G = J @ J.T
        beta = torch.linalg.solve(G+1e-12*G.diag().mean()*torch.eye(len(G),dtype=G.dtype),residual)
        with torch.no_grad():
            for p,dx in zip(params,(J.T@beta).split([p.numel() for p in params]),strict=True):
                p.add_(dx.view_as(p))
    updated = net.export()
    return updated,dict(derivatives=gradients,errors=errors,changes=parameter_changes(weights,updated))


def recover(pin):
    obj = load("shared.holo",KIND,pin)
    parent, codes = reopen(obj["parent"].encode(),PIN)
    new = obj["weights"]
    check(recall(parent["source"].encode(),new,parent["events"])==codes, "Lost inherited policy")
    program = extract(parent["weights"],new)
    check(ident(program)==obj["emission"] and ident(new)==obj["native"], "Changed policy")
    return obj,program,unpack(codes[-1])[0]


def run(write):
    raw = (PLACE/READER).read_bytes()
    parent,codes = reopen(raw,PIN)
    active = unpack(codes[-1])[0]
    old = parent["weights"]
    failure = baseline(3,active)
    check(failure[0] is None and baseline(2,active)[0] is not None, "Different obstruction")
    train = samples(278900000,24)
    chosen = induce(train)
    prediction = "At least one new valid code with zero wrong feasibility decisions"
    valid = samples(278910000,16)
    exact = all(predict(chosen,x)==exhaustive(x) for x in SUPPORTS)
    added = sum(y for _,y in valid)
    correct = sum(predict(chosen,x)==y for x,y in valid)
    kept = exact and added>0 and correct==len(valid)
    if kept:
        new, history = install(old,chosen)
        check(extract(old,new)==chosen and recall(parent["source"].encode(),new,parent["events"])==codes,
              "Admission veto")
    else:
        new,history,chosen = old,{},[]
    data = dict(parent=raw.decode(),failure=failure,retained=kept,
                training=dict(samples=len(train),covered=len(set(x for x,y in train)),
                              examples=ident(train),positive=sum(y for x,y in train)),
                prediction=prediction, validation=dict(samples=len(valid),examples=ident(valid),
                correct=correct,positive=added,all_signatures=exact),emission=ident(chosen),
                weights=new,native=ident(new),fit=history)
    pin = save("shared.holo",seal(KIND,data),write)
    obj,program,_ = recover(pin)
    print("Promoted",kept,"native clauses",program,"validation",obj["validation"],flush=True)


if __name__=="__main__":
    run(*cli(0))
