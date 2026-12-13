"""Encode a set of search rules reversibly in an inherited phase reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a lost distinction in earlier trials and learn how to expose it on new menus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from functools import lru_cache
from math import comb
from random import Random
import sys

from learn_order import HERE,OLDER,PARENT,TOTAL,check,digest,fit_programs,ident,parent,start
from challenge import cli,open_record,pack,wrap
from remember_policy import (Aperture,UNIT,bank,context,decode_policy,original,parameter_changes,
                             prompts,queries,readout,signals,torch,unit_phasors)
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "308e10239834f9a3daf84ec1f1171d82ab58f023b530ef80225370d84c2390b4"
SOURCE = ("PROTOCOL.md","Order.lean","learn_order.py","order_weights.py",
          "offer_order.py","audit_order.py","test_order.py",
          "../remembering_evidence/prior_menus.py","../remembering_evidence/remember_policy.py",
          "../self_challenge/ceiling.py")
KIND = "compass.search_order.v1"
PICKS = "compass.order_trials.v1"
PLANS = "compass.order_transfers.v1"
HEADER = TOTAL.bit_length()


@lru_cache(None)
def certificate():
    src = (HERE/"Order.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(skeleton,src)[0],"Proof changed")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    reports = ["'OrderProbe."+name+"' "+("depends on axioms: [propext]" if name=="lost"
               else "does not depend on any axioms") for name in ("blind","deficit","lost","shared")]
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.lock_sha256==key and
          vote.certificate_sha256==PROOF and vote.compiler_output.splitlines()==reports,
          "Proof kernel "+vote.compiler_output[:240])
    return dict(proof=PROOF,lock=key,status=vote.status,reports=reports)


def seal(kind,data):
    return wrap(kind,dict(data=data,proof=certificate(),sources={
                k:digest((HERE/k).read_bytes()) for k in SOURCE}))


def load(name,kind,pin):
    raw = (HERE/name).read_bytes()
    data = open_record(raw,pin,kind)["data"]
    check(raw==seal(kind,data),"Changed order reader")
    return data


def save(name,data,write):
    path = HERE/name
    raw = data if isinstance(data,bytes) else pack(data)+b"\n"
    if write and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,len(raw),digest(raw),flush=True)
    return digest(raw)


def length(k):
    check(0<=k<=TOTAL,"Invalid cardinality")
    return HEADER+(comb(TOTAL,k)-1).bit_length()


def encode(group):
    check(group==sorted(set(group)) and all(0<=i<TOTAL for i in group),"Invalid family")
    k = len(group)
    rank = sum(comb(a,j+1) for j,a in enumerate(group))
    value = k+(rank<<HEADER)
    return [(value>>i)&1 for i in range(length(k))]


def unpack(bits):
    check(set(bits)<={0,1},"Bad bit")
    value = sum(v<<i for i,v in enumerate(bits))
    k,rank = value%2**HEADER,value>>HEADER
    check(len(bits)==length(k) and rank<comb(TOTAL,k),"Invalid code")
    group = []
    i = TOTAL-1
    for j in range(k,0,-1):
        while comb(i,j)>rank:
            i -= 1
        group.append(i)
        rank -= comb(i,j)
        i -= 1
    group.reverse()
    check(encode(group)==bits,"Failed round trip")
    return group


@lru_cache(None)
def probes(n):
    rng = Random(840771271)
    z = torch.tensor([rng.choice((1,-1,1j,-1j)) for _ in range(n*32)],dtype=torch.complex128)
    return unit_phasors(z.view(-1,2,16))


def digits(bits,width):
    return [sum(v<<j for j,v in enumerate(bits[i:i+width])) for i in range(0,len(bits),width)]


@torch.no_grad()
def recover(weights,width):
    check(width in range(1,9),"Bad radix")
    before = parent()
    check(decode_policy(weights)==before["winner"],"Inherited ranking changed")
    base = Aperture.reopen(before["weights"])
    model = Aperture.reopen(weights)
    def read(n):
        q = probes((n+width-1)//width)
        z = (readout(model,q)-readout(base,q))*(2**width-1)/UNIT
        check(torch.isfinite(z).all() and (z-z.round()).abs().max().item()<.005,"Unstable field")
        values = z.round().int().flatten().tolist()
        check(all(0<=v<2**width for v in values),"Out of range digit")
        return [v>>j&1 for v in values for j in range(width)][:n]
    header = read(HEADER)
    check(set(header)<={0,1},"Corrupt cardinality")
    k = sum(b<<i for i,b in enumerate(header))
    return unpack(read(length(k)))


def attempt(group,width):
    before = parent()["weights"]
    bits = encode(group)
    payload = digits(bits,width)
    model = Aperture.reopen(before)
    sample = torch.cat([context()[:87],context()[855:],bank()[:60],queries(),signals(),
                        original(),prompts(),probes(len(payload))])
    with torch.no_grad():
        target = readout(model,sample)
        target[-len(payload):] += UNIT*torch.tensor(payload,dtype=torch.double)/(2**width-1)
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
    log = dict(errors=errors,derivatives=count,bits=len(bits),width=width,
               prompts=len(payload),constraints=len(sample),accepted=False)
    if error>=3e-12:
        return None,log
    weights = model.export()
    check(recover(weights,width)==group,"Failed neural admission")
    log.update(changes=parameter_changes(before,weights),accepted=True)
    return weights,log


def fit(group):
    attempts = []
    for width in range(1,9):
        weights,log = attempt(group,width)
        attempts.append(log)
        if weights is not None:
            return weights,dict(width=width,attempts=attempts)
    raise ValueError("No verified encoding")


def reopen(pin):
    body = load("reader.holo",KIND,pin)
    check(digest(body["parent"].encode())==PARENT and ident(body["weights"])==body["native"]
          and ident(start()[1])==ident(body["state"]),"Lineage mismatch")
    width = body["fit"]["width"]
    group = recover(body["weights"],width)
    check(group==body["training"]["active"] and not recover(parent()["weights"],width),
          "Rollback or native set mismatch")
    return body,group


def learn(write):
    data = fit_programs()
    print("Programs",len(data["active"]),data.get("mistakes"),data.get("witness"),flush=True)
    weights,log = fit(data["active"])
    body = dict(parent=(OLDER/"learning.holo").read_text(),state=start()[1],
                weights=weights,native=ident(weights),training=data,fit=log)
    pin = save("reader.holo",seal(KIND,body),write)
    reopen(pin)


if __name__=="__main__":
    learn(*cli(0))
