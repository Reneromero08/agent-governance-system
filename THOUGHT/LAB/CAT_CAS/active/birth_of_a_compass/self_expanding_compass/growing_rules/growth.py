"""Bind the original reader, extend its phase memory, and verify retention.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
"""
from functools import lru_cache
from random import Random
import sys

from new_worlds import ROOT
sys.path.insert(0,str(ROOT.parent/"shared_measurements"))
from share_base import (PIN,PLACE,certificate,check,cli,decode,digest,ident,
                        open_record,pack,recall,reopen,wrap)
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock
from fit_share import (Aperture, bank, context, extract, parameter_changes, queries, readout,
                       recover, torch, unit_phasors)
from inquiry_core import priority,unpack,WORDS

SOURCE = "34cb91b9f1479bdf33974612cd9830b73b5a11e0ae2c0ff16c964a1f2e9b2422"
KIND = "compass.growing_rules.v1"
FOUND = "compass.growing_trees.v1"
PROOF = "7c198e898c668927b580c72cb55233c679a27a6b24a4adad4deef98958a33727"
FILES = ("PROTOCOL.md","Grow.lean","new_worlds.py","grow_planner.py","growth.py","expand_rules.py",
         "tree_study.py","verify_growth.py","../replacement/worlds.py",
         "../shared_measurements/check_share.py","../learning_to_inquire/audit_inquiry.py")
BITS = 15
UNIT = 2**-17


@lru_cache(None)
def formal():
    source = (ROOT/"Grow.lean").read_text()
    skeleton,key = extract_locked_skeleton(source)
    check(digest(source.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(skeleton,source)[0],"Altered statement")
    vote = certify_lean_source(source,original_locked_source=skeleton)
    report = []
    for name in ("aliasing","refinement","mixed","restore"):
        text = ("depends on axioms: [propext]" if name in ("refinement","mixed")
                else "does not depend on any axioms")
        report.append(f"'Grow.{name}' "+text)
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.lock_sha256==key and
          vote.certificate_sha256==PROOF and vote.compiler_output.splitlines()==report,
          "Kernel rejected "+vote.compiler_output[:400])
    return dict(lock=key,source=PROOF,status=vote.status,axioms=report)


def files():
    return {name:digest((ROOT/name).read_bytes()) for name in FILES}


def save(name,data,write):
    raw = data if isinstance(data,bytes) else pack(data)+b"\n"
    p = ROOT/name
    if write and not p.exists():
        with p.open("xb") as handle:
            handle.write(raw)
    check(p.read_bytes()==raw,"Changed "+name)
    h = digest(raw)
    print(name,len(raw),h,flush=True)
    return h


def packet(kind,body):
    return wrap(kind,dict(body=body,code=files(),proof=formal()))


def open_packet(name,pin,kind):
    raw = (ROOT/name).read_bytes()
    data = open_record(raw,pin,kind)["body"]
    check(raw==packet(kind,data),"Changed interpreter")
    return data


def encode(program):
    span,order = program
    check(span in (1,2) and 1<=len(order)<=2 and all(0<=i<len(WORDS) for i in order),
          "Invalid expression")
    n = ((span-1)<<14) | (order[0]<<7) | (order[1] if len(order)>1 else 127)
    return [(n>>i)&1 for i in range(BITS)]


def expression(bits):
    check(len(bits)==BITS and set(bits)<={0,1},"Bad bits")
    n = sum(v<<i for i,v in enumerate(bits))
    a,b = (n>>7)&127,n&127
    candidate = (1+(n>>14),(a,) if b==127 else (a,b))
    check(encode(candidate)==bits,"Incorrect readout")
    return candidate


@lru_cache(None)
def signals():
    rng = Random(4320190)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(2*BITS*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


@lru_cache(None)
def ancestor():
    observed,terms,active = recover(SOURCE)
    root,policies = reopen(observed["parent"].encode(),PIN)
    return observed,terms,root,policies,(1,(WORDS.index(active),))


@torch.no_grad()
def restore(weights,events):
    source,terms,root,policies,initial = ancestor()
    check(recall(root["source"].encode(),weights,root["events"])==policies and
          extract(root["weights"],weights)==terms,"Lost prior readouts")
    result = [initial]
    if events:
        q = signals()[:len(events)*BITS]
        delta = (readout(Aperture.reopen(weights),q)-
                 readout(Aperture.reopen(source["weights"]),q))/UNIT
        check(torch.isfinite(delta).all() and (delta-delta.round()).abs().max().item()<.005,
              "Drifting program")
        for e,bits in zip(events,delta.round().int().reshape(-1,BITS).tolist(),strict=True):
            result.append(expression(bits))
            check(ident(result[-1])==e["output"],"Changed expression")
    return result


def resume(pin,index):
    source,_,_,codes,initial = ancestor()
    if not index:
        check(pin==SOURCE,"Wrong seed")
        body = dict(source=(PLACE/"shared.holo").read_text(),weights=source["weights"],events=[])
    else:
        body = open_packet(f"growth{index}.holo",pin,KIND)
        check(digest(body["source"].encode())==SOURCE and len(body["events"])==index and
              ident(body["weights"])==body["events"][-1]["native"],"Disconnected reader")
    return body,restore(body["weights"],body["events"]),unpack(codes[-1])[1]


def fit(before,programs):
    # Preserve the full earlier prompt bank. Reopen all older discrete
    # decisions separately, including the signed measurement masks.
    net = Aperture.reopen(before)
    count = len(programs)*BITS
    x = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals()[:count]])
    with torch.no_grad():
        goal = readout(net,x)
        goal[-count:] = readout(Aperture.reopen(ancestor()[0]["weights"]),x[-count:]) + UNIT*(
            torch.tensor([encode(p) for p in programs],dtype=torch.double).flatten())
    params = [p for p in net.parameters() if p.requires_grad]
    errors,gradients = [],0
    for _ in range(7):
        with torch.no_grad():
            residual = goal-readout(net,x)
            errors.append(residual.abs().max().item().hex())
            if residual.abs().max().item()<3e-12:
                break
        rows = []
        for j in range(0,len(x),32):
            scores = readout(net,x[j:j+32])
            for k,v in enumerate(scores):
                dv = torch.autograd.grad(v,params,retain_graph=k+1<len(scores),allow_unused=True)
                rows.append(torch.cat([(torch.zeros_like(p) if a is None else a).flatten()
                                       for a,p in zip(dv,params,strict=True)]))
        gradients += len(rows)
        J = torch.stack(rows)
        G = J@J.T
        beta = torch.linalg.solve(G+1e-12*G.diag().mean()*torch.eye(len(G),dtype=G.dtype),residual)
        with torch.no_grad():
            for param,step in zip(params,(J.T@beta).split([p.numel() for p in params]),strict=True):
                param.add_(step.view_as(param))
    weights = net.export()
    return weights,dict(derivatives=gradients,errors=errors,changes=parameter_changes(before,weights))
