"""Replay failed return controls and all switching rows. Never rescore failed batches."""
from time import perf_counter
START = perf_counter()
import json
import sys
from pathlib import Path
from models import HOME, PLAN, Q, check, load, get_data, raw, sha, peak, put, t
from observe import B, data_for, same


def direct_branches(core,x,w):
    # Expand the pair of nested context managers. No observation harness,
    # automatic rollback, or session state. Check each inverse explicitly.
    e = core.block._quant(core.e_init).to(dtype=w.dtype)
    y,z = w+e,w.clone()
    stack = []
    for tokens in x.chunk(2,dim=1):
        u,_ = core.build_conditioning_seq(tokens)
        stack.append((u,raw(y),raw(z)))
        y = core.rollout_forward(y,u,apply_translation=True)
        z = core.rollout_forward(z,u,apply_translation=False)
    delta = y-z
    scores = core.head(delta)
    for u,l,r in reversed(stack):
        y = core.rollout_inverse(y,u,apply_translation=True)
        z = core.rollout_inverse(z,u,apply_translation=False)
        check(raw(y)==l and raw(z)==r,"inverse failed at parent")
    return delta,scores,y-e,z


def probe(model,x,w):
    if not model.use_weyl:
        return direct_branches(model.core,x,w)
    res = model.forward_state(x,w0=w,run_uncompute=True)
    return tuple(res[k] for k in ("delta","logits","w_rec1","w_rec2"))


def classify(values,expected):
    result = []
    for v in values:
        flips = v.view(t.int32)!=expected.view(t.int32)
        result.append(dict(different_bytes_rows=int(flips.any(1).sum()),
                           changed_values=int(flips.sum()),
                           nonzero_difference=int((v!=expected).sum()),
                           negative_zeros=int(((v==0)&t.signbit(v)).sum()),
                           grid_difference=int((t.round(v*Q)!=t.round(expected*Q)).sum())))
    return result


@t.no_grad()
def audit():
    results = {}
    for name in json.loads(PLAN.read_bytes())["holdouts"]:
        tag="-".join(name.split("-")[:2])
        orig=get_data(tag)
        model,_ = load(tag,orig)
        x,y,loans=data_for(name,orig)
        source=json.loads((HOME/("observations-"+name+".json")).read_bytes())["data"]
        check(sha(raw(x))==source["meta"]["x_sha"],name)
        fails=[]
        switches=[]
        for b in source["blocks"]:
            z=bytes.fromhex(b["zero"])
            predictions=[bytes.fromhex(d["answers"]) for d in b["draws"]]
            rows=[i for i in range(B) if any(v[i]!=z[i] for v in predictions)]
            if not rows and all(b["exact"]):
                continue
            start=b["start"]
            tokens=x[start:start+B]
            zero=t.zeros(B,24)
            ref=probe(model,tokens,zero)
            check(sha(raw(ref[0])+raw(ref[1]))==b["zero_output_sha256"],"unrolled zero mismatch")
            flags=classify(ref[2:],zero)
            if not b["exact"][0]:
                fails.append(dict(first_row=start,paths=flags))
            for i in rows:
                cases=[]
                for n,loan in enumerate(loans):
                    changed=zero.clone()
                    changed[i]=loan[start+i]
                    hit=probe(model,tokens,changed)
                    mask=t.arange(B)!=i
                    check(same(hit[0][mask],ref[0][mask]) and same(hit[1][mask],ref[1][mask]),
                          "other rows changed")
                    scores=hit[1][i]
                    check(int(scores.argmax())==predictions[n][i],"isolated decision")
                    ok=all(same(v[i],changed[i]) for v in hit[2:])
                    cases.append(dict(number=n+1,answer=int(scores.argmax()),raw=ok,
                                      q16=all(t.equal(t.round(v[i]*Q),t.round(changed[i]*Q))
                                              for v in hit[2:]),scores=scores.tolist()))
                base=all(same(v[i],zero[i]) for v in ref[2:])
                switches.append(dict(row=start+i,target=int(y[start+i]),zero_raw=base,
                                     zero=z[i],cases=cases))
        results[name]=dict(failed_batches=fails,switches=switches)
    return results


if __name__=="__main__":
    path=HOME/"diagnostic.json"
    data=audit()
    if sys.argv[1:]==["--record"]:
        put(path,dict(source=sha(Path(__file__).read_bytes()),results=data,
                      seconds=perf_counter()-START,peak_MiB=peak()))
    saved=json.loads(path.read_bytes())
    check(saved["source"]==sha(Path(__file__).read_bytes()) and saved["results"]==data,"diagnostic drift")
    for name,r in data.items():
        bad=r["failed_batches"]
        print(name,len(bad),bad[0] if bad else "",[(c["row"],c["zero"],c["target"],
                    [s["answer"] for s in c["cases"]]) for c in r["switches"]])
    print("seconds",perf_counter()-START)
