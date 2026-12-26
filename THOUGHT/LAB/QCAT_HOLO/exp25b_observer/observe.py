"""Same-path intervention on published EigenBuddy observers. No fitting or selection."""
import time
BOOT = time.perf_counter()
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from models import HOME, OLD, PLAN, Q, TAGS, check, get_data, load, pack, peak, put, raw, sha, t

N = 4096
B = 256


def data_for(name, original):
    task,form,length,key = name.split("-")
    seed = int(key)
    data = get_data(task,seed)
    old = {raw(v) for k in ("train","test","ood") for v in original["x_"+k]}
    split = "test" if length=="id" else "ood"
    keep = [i for i,v in enumerate(data["x_"+split]) if raw(v) not in old][:N]
    x,y = (data[p+"_"+split][keep] for p in ("x","y"))
    check(len(keep)==N and len({raw(v) for v in x})==N,"held-out size")
    loans = []
    for i in range(1,9):
        gen = t.Generator().manual_seed(1000*seed+i)
        # Integer conversion gives zero its canonical positive sign.
        loans.append(t.round(t.randn(N,24,generator=gen)*1.5*Q).to(t.int32).float()/Q)
    return x,y,loans


def task_answer(x,kv):
    if kv:
        return (x[:,1:-2:2]-16).gather(1,(x[:,:-2:2]==x[:,-1:]).long().argmax(1,keepdim=True)).flatten()
    # Product of rotations, with a sign for the parity of later reflections.
    flip = (x==2).long()
    later = flip.sum(1,keepdim=True)-flip.cumsum(1)
    k = (((x==0).long()-(x==1).long())*(1-2*(later%2))).sum(1)%8
    return 2*k + flip.sum(1)%2


class Abort(Exception):
    pass


def same(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and raw(a)==raw(b)


def run_loan(model,x,loan,abort=False):
    # Reference bytes are evaluator space. Do not pass them into the observer.
    expected = raw(loan)
    parent_ok = True
    if model.use_weyl:
        result = model.forward_state(x,w0=loan,run_uncompute=True)
        states = [result["w_rec1"],result["w_rec2"]]
    else:
        core = model.core
        left,right = x.chunk(2,dim=1)
        with core.borrow_tape(loan,verify_sha=True,restore_on_exit=True) as tape:
            with tape.branch(left):
                parent = (raw(tape.w_live),raw(tape._w_shadow))
                try:
                    with tape.branch(right) as answer:
                        if abort:
                            raise Abort()
                        result = answer
                except Abort:
                    check(abort,"unexpected interruption")
                parent_ok = (raw(tape.w_live),raw(tape._w_shadow))==parent and tape.depth==1
            states = [tape.w_live,tape._w_shadow]
            check(tape.depth==0,"unclosed call")
    check(raw(loan)==expected,"caller tape mutated")
    exact = parent_ok and all(raw(v)==expected for v in states)
    quant = all(t.equal(t.round(v*Q),t.round(loan*Q)) for v in states)
    if abort:
        return (exact,quant)
    return result["delta"],result["logits"],exact,quant


def one_pass(model,x):
    r = model.forward_state_fast_w0_zero(x)
    return r["delta"],r["logits"],True,True


def encode(answers):
    return bytes(answers.to(t.uint8).tolist()).hex()


def diff(left,right):
    return (left-right).abs().amax(dim=1)


def repeat_errors(a,b):
    return int(((diff(a[0],b[0])>0)|(diff(a[1],b[1])>0)).sum())


def exact_argmax(logits):
    check(t.isfinite(logits).all().item(),"nonfinite logits")
    return logits.argmax(1)


def witness(model,x,y,zero,first,changed,i,loan,arm,start):
    # Keep the original batch and its shape. Only one row differs.
    isolated = zero.clone()
    isolated[i] = loan[i]
    ref = run_loan(model,x,zero)
    hit = run_loan(model,x,isolated)
    others = t.arange(len(x))!=i
    ok = all(ref[2:]+hit[2:]+first[2:]+changed[2:])
    for j in (0,1):
        ok &= same(ref[j],first[j]) and same(ref[j][others],hit[j][others])
        ok &= same(hit[j][i],changed[j][i])
    ok &= bool(ref[1][i].argmax()!=hit[1][i].argmax())
    def record(r):
        return dict(delta_q16=t.round(r[0][i]*Q).long().tolist(),
                    logits=r[1][i].tolist(),answer=int(r[1][i].argmax()),
                    raw_return=r[2],q16_return=r[3])
    return dict(row=start+i,loan_number=arm,tokens=x[i].tolist(),target=int(y[i]),
                loan_q16=t.round(loan[i]*Q).long().tolist(),zero=record(ref),
                isolated=record(hit),matched=bool(ok))


def block(model,x,y,loans,start,times,need_witness):
    def timed(key,fn,*args):
        before = time.perf_counter_ns()
        out = fn(*args)
        times[key] += time.perf_counter_ns()-before
        return out
    zero = t.zeros_like(loans[0])
    direct = timed("direct",one_pass,model,x)
    again = timed("direct_repeat",one_pass,model,x)
    first = timed("zero",run_loan,model,x,zero)
    repeated = timed("zero_repeat",run_loan,model,x,zero)
    d0 = exact_argmax(direct[1])
    a0 = exact_argmax(first[1])
    sham = int((d0!=exact_argmax(again[1])).sum())
    control = repeat_errors(first,repeated)+repeat_errors(direct,again)
    exact = [all(first[2:]),all(repeated[2:])]
    draws = []
    example = None
    for arm,loan in enumerate(loans,1):
        other = timed("nonzero",run_loan,model,x,loan)
        if arm==1:
            repeat = timed("nonzero_repeat",run_loan,model,x,loan)
            control += repeat_errors(other,repeat)
            exact.append(all(repeat[2:]))
        exact.append(all(other[2:]))
        a = exact_argmax(other[1])
        delta = diff(first[0],other[0])
        gap = diff(first[1],other[1])
        check(t.isfinite(delta).all() and t.isfinite(gap).all(),"nonfinite response")
        changed = (a!=a0).nonzero().flatten()
        if need_witness and example is None and len(changed) and all(exact):
            example = timed("isolated",witness,model,x,y,zero,first,other,int(changed[0]),loan,arm,start)
        def bits(tensor):
            return np.packbits((tensor>0).numpy()).tobytes().hex()
        draws.append(dict(answers=encode(a),delta=bits(delta),logits=bits(gap),
                          max_delta=float(delta.max()),max_logit=float(gap.max()),
                          raw=other[2],q16=other[3],output_sha256=sha(raw(other[0])+raw(other[1]))))
    return dict(start=start,target=encode(y),direct=encode(d0),zero=encode(a0),
                direct_output_sha256=sha(raw(direct[0])+raw(direct[1])),
                zero_output_sha256=sha(raw(first[0])+raw(first[1])),
                direct_repeat_errors=sham,control_errors=control,
                exact=exact,draws=draws,witness=example)


@t.no_grad()
def panel(name,model,original):
    start = time.perf_counter()
    x,y,loans = data_for(name,original)
    hashes = [sha(raw(v)) for v in loans]
    nbytes = lambda v:v.numel()*v.element_size()
    meta = dict(x_sha=sha(raw(x)),y_sha=sha(raw(y)),loan_sha=hashes,
                x_bytes=nbytes(x),y_bytes=nbytes(y),fixture_loan_bytes=sum(map(nbytes,loans)),
                batch=B,loan_batch_bytes=B*24*4,length=x.shape[1],rows=len(y))
    prep = time.perf_counter()-start
    tick = time.perf_counter_ns()
    predicted = task_answer(x,name.startswith("kv"))
    times = Counter(teacher=time.perf_counter_ns()-tick)
    check(t.equal(predicted,y),"independent task answers")
    blocks = []
    seen = False
    for i in range(0,N,B):
        sl = slice(i,i+B)
        entry = block(model,x[sl],y[sl],[v[sl] for v in loans],i,times,not seen)
        blocks.append(entry)
        seen |= bool(entry["witness"])
    abort = None
    if not model.use_weyl:
        tick = time.perf_counter_ns()
        abort = list(run_loan(model,x[:B],loans[0][:B],abort=True))
        times["abort"] = time.perf_counter_ns()-tick
    check([sha(raw(v)) for v in loans]==hashes,"input loan mutation")
    return dict(name=name,meta=meta,blocks=blocks,abort=abort),dict(
        preparation_s=prep,wall_s=time.perf_counter()-start,ns=dict(times),peak_MiB=peak())


def run(tag,replay):
    before = time.perf_counter()
    source = sha(Path(__file__).read_bytes())
    settings = json.loads(PLAN.read_bytes())
    original = get_data(tag)
    model,saved = load(tag,original)
    check(saved["match"] and saved["loss"]==saved["reference_loss"],"Wave 8 training controls")
    setup = time.perf_counter()-before
    for name in settings["holdouts"]:
        if not name.startswith(tag+"-"):
            continue
        path = HOME/("observations-"+name+".json")
        check(replay or not path.exists(),"already recorded")
        data,cost = panel(name,model,original)
        check(pack(model)==saved["weights"],"model changed")
        data.update(source_sha=source,weights_sha=sha((HOME/(tag+".json")).read_bytes()))
        cost.update(boot_s=before-BOOT,load_s=setup,cpu_cumulative_s=time.process_time())
        if replay:
            old = json.loads(path.read_bytes())
            check(old["data"]==data,"replay drift "+name)
        else:
            put(path,dict(data=data,cost=cost))
        print(name,"identical replay" if replay else "recorded",round(cost["wall_s"],2),
              "s",cost["peak_MiB"],"MiB",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=TAGS)
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    run(a.tag,a.replay)
