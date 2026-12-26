"""Independent scoring of the 25b saved panel. Requires only the standard library."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

import friend
HOME = Path(__file__).resolve().parent
LAB = HOME.parents[1]
sys.path.insert(0,str(LAB))
from _lib.experiments import paired

PLAN = LAB/"_research/gates/qch-observer/001.plan.json"
PIN = "0dd51b41dab57c419a647413b993c3e09b8292105164dbc57173a61a89ca59ab"
RESULT = PLAN.with_name("001.result.json")
PAIRS = HOME/"pairs.json"
SUMMARY = HOME/"summary.json"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def emit(path,data,record):
    if record:
        with path.open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
    check(json.loads(path.read_bytes())==data,"receipt drift "+path.name)


def argmax(scores):
    check(all(math.isfinite(a) for a in scores),"nonfinite")
    return max(range(len(scores)), key=scores.__getitem__)


def teacher(x,kv):
    if kv:
        return dict(zip(x[0:-2:2],x[1:-2:2]))[x[-1]]-16
    # Apply the four permutations to a directed edge of the octagon.
    a,b = 0,1
    for token in x:
        a,b = ((a+1,b+1),(a-1,b-1),(-a,-b),(a,b))[token]
    return 2*(a%8)+int((b-a)%8==7)


def bitset(h):
    bits = bytes.fromhex(h)
    check(len(bits)==32,"row flag coverage")
    return {i for i in range(256) if bits[i//8] & (128>>(i%8))}


def score(data):
    cap = 8 if data["name"].startswith("kv") else 16
    info = data["meta"]
    check((info["rows"],info["batch"],info["loan_batch_bytes"])==(4096,256,24576),"shape")
    check(len(set(info["loan_sha"]))==8 and len(data["blocks"])==16,"panel size")
    count = Counter()
    dmax = lmax = 0
    witnesses = []
    for j,b in enumerate(data["blocks"]):
        check(b["start"]==256*j and len(b["draws"])==8,"draws")
        check(len(b["exact"])==11 and all(type(v) is bool for v in b["exact"]),"returns")
        count["bad_return_batches"] += b["exact"].count(False)
        count["repeat_errors"] += b["control_errors"]
        count["direct_repeat_errors"] += b["direct_repeat_errors"]
        y,d,z = [bytes.fromhex(b[k]) for k in ("target","direct","zero")]
        check(len(y)==len(d)==len(z)==256 and max(y+d+z)<cap,"classes")
        count["direct_correct"] += sum(i==k for i,k in zip(y,d))
        count["zero_correct"] += sum(i==k for i,k in zip(y,z))
        count["direct_vs_zero"] += sum(i!=k for i,k in zip(d,z))
        affected,delta,logits,excluded = set(),set(),set(),set()
        for n,r in enumerate(b["draws"]):
            a = bytes.fromhex(r["answers"])
            check(len(a)==256 and max(a)<cap,"prediction vector")
            dc,lc = bitset(r["delta"]),bitset(r["logits"])
            changed = {i for i in range(256) if a[i]!=z[i]}
            check(changed<=lc and lc<=dc,"unchanged state cannot change output")
            check(bool(dc)==(r["max_delta"]>0) and bool(lc)==(r["max_logit"]>0),"max error")
            check(b["exact"][n+3]==(r["q16"] and r["raw"]),"return flags")
            dmax = max(dmax,r["max_delta"])
            lmax = max(lmax,r["max_logit"])
            delta |= dc
            logits |= lc
            count["delta_pairs"] += len(dc)
            count["logit_pairs"] += len(lc)
            count["dirty_correct"] += sum(i==k for i,k in zip(y,a))
            valid=all(b["exact"])
            if valid:
                affected |= changed
                count["strict_pairs"] += len(a)
            else:
                excluded |= changed
            for i in changed:
                category = "lost" if y[i]==z[i] else "gained" if y[i]==a[i] else "different_wrong"
                count[category if valid else "excluded_"+category] += 1
        count["switched"] += len(affected)
        count["excluded_switched"] += len(excluded)
        count["state_changed"] += len(delta)
        count["logits_changed"] += len(logits)
        w = b["witness"]
        if w:
            i = w["row"]-j*256
            check(i in affected and w["matched"] and y[i]==w["target"]==teacher(w["tokens"],cap==8),
                  "isolated intervention")
            check(len(w["loan_q16"])==24 and any(w["loan_q16"]),"nonzero loan")
            alt = bytes.fromhex(b["draws"][w["loan_number"]-1]["answers"])
            for k,ans in (("zero",z[i]),("isolated",alt[i])):
                v=w[k]
                check(v["answer"]==ans==argmax(v["logits"]) and v["raw_return"] and
                      v["q16_return"] and len(v["delta_q16"])==24,"witness output")
            check(alt[i]!=z[i],"missing flip")
            witnesses.append(w)
    check(len(witnesses)==int(count["switched"]>0),"witness coverage")
    check(data["abort"]==(None if "-weyl-" in data["name"] else [True,True]),"interrupted return")
    check(count["zero_correct"]*8-count["lost"]+count["gained"]
          -count["excluded_lost"]+count["excluded_gained"]==count["dirty_correct"],
          "accuracy ledger")
    keys=("lost","gained","different_wrong","switched","state_changed","logits_changed",
          "bad_return_batches","repeat_errors","direct_repeat_errors","strict_pairs",
          "excluded_switched","excluded_gained","excluded_lost","excluded_different_wrong")
    counts={k:count[k] for k in sorted(set(count)|set(keys))}
    return dict(counts=counts,flips=count["lost"]+count["gained"]+count["different_wrong"],
                max_q16=dmax*65536,max_logit=lmax,witness=witnesses[0] if witnesses else None)


def followup(hashes):
    # Never substitute the post-panel diagnostics for the preregistered
    # zero-versus-dirty comparison. Link every follow-up to a saved row.
    side = {}
    for filename,program in (("nonzero.json","pairs_check.py"),("diagnostic.json","diagnose.py")):
        report=json.loads((HOME/filename).read_bytes())
        check(report["source"]==digest(HOME/program),"follow-up source")
        for f in (filename,program):
            hashes[f]=digest(HOME/f)
        side[filename]=report
    paired_rows={(r["panel"],r["row"]):r for r in side["nonzero.json"]["rows"]}
    seen=set()
    signs=0
    for name in json.loads(PLAN.read_bytes())["holdouts"]:
        blocks=json.loads((HOME/("observations-"+name+".json")).read_bytes())["data"]["blocks"]
        diag=side["diagnostic.json"]["results"][name]
        failed={b["start"] for b in blocks if not b["exact"][0]}
        check(failed=={r["first_row"] for r in diag["failed_batches"]},"return coverage")
        for issue in diag["failed_batches"]:
            for r in issue["paths"]:
                check(r["nonzero_difference"]==r["grid_difference"]==0 and
                      r["changed_values"]==r["negative_zeros"],"return mismatch beyond sign")
                signs+=r["negative_zeros"]
        by_row={s["row"]:s for s in diag["switches"]}
        changed=set()
        for block in blocks:
            votes=[bytes.fromhex(r["answers"]) for r in block["draws"]]
            for i,choices in enumerate(zip(*votes)):
                j=i+block["start"]
                z=bytes.fromhex(block["zero"])[i]
                if any(a!=z for a in choices):
                    changed.add(j)
                    entry=by_row[j]
                    check(entry["zero"]==z and len(entry["cases"])==8
                          and all(r["answer"]==choices[k] and argmax(r["scores"])==r["answer"]
                                  for k,r in enumerate(entry["cases"])),"isolated rerun")
                if len(set(choices))==1:
                    continue
                seen.add((name,j))
                row=paired_rows[name,j]
                check(teacher(row["tokens"],name.startswith("kv"))==row["label"]==
                      bytes.fromhex(block["target"])[i],"teacher label")
                check(len(row["trials"])==8,"probe coverage")
                for k,r in enumerate(row["trials"]):
                    check(r["draw"]==k+1 and any(r["loan_q16"]),"nonzero loan")
                    for mode in ("batch","alone"):
                        cell=r[mode]
                        check(cell["choice"]==choices[k]==argmax(cell["logits"])
                              and cell["raw"] and cell["q16"],"nonzero return or decision")
        check(changed==set(by_row),"uncovered difference")
    check(seen==set(paired_rows),"switch set")
    return dict(negative_zeros=signs,nonzero_switches=len(seen),
                isolated_calls=16*len(seen),diagnostic_s=side["diagnostic.json"]["seconds"],
                nonzero_s=side["nonzero.json"]["wall_s"],
                peak_MiB=max(r["peak_MiB"] for r in side.values()))


def collate():
    check(digest(PLAN)==PIN,"registered plan")
    plan=json.loads(PLAN.read_bytes())
    checks,rows,train,hashes={},{},{},{}
    for name in plan["holdouts"]:
        tag="-".join(name.split("-")[:2])
        model=HOME/(tag+".json")
        path=HOME/("observations-"+name+".json")
        m=json.loads(model.read_bytes())
        obs=json.loads(path.read_bytes())
        data,cost=obs["data"],obs["cost"]
        check(data["name"]==name and data["weights_sha"]==digest(model)
              and data["source_sha"]==digest(HOME/"observe.py"),"observer lineage")
        check(m["match"] and m["loss"]==m["reference_loss"] and m["seed"]==201,"training control")
        for f,h in m["pins"].items():
            check(digest(LAB/f)==h,"input drift "+f)
        for file in (path,model,HOME/"verify.py",HOME/"friend.py",HOME/"observe.py"):
            hashes[file.name]=digest(file)
        train[tag]={k:v for k,v in m.items() if k not in ("weights","pins")}
        check(sum(len(bytes.fromhex(v["hex"])) for v in m["weights"].values())==m["tensor_bytes"],
              "model size")
        s=score(data)
        checks[name]=dict(**s,cost=cost,inputs=data["meta"])
        c=s["counts"]
        valid=c["bad_return_batches"]==0 and not c["repeat_errors"] and not c["direct_repeat_errors"]
        def costs(candidate):
            # A deliberately conservative shared upper bound including both arms,
            # evaluator, framework startup, controls and the full training job.
            return dict(loan_bytes_per_row=96 if candidate else 0,
                        peak_process_MiB=max(m["cost"]["peak_MiB"],cost["peak_MiB"]),
                        train_and_panel_seconds=m["cost"]["wall_s"]+cost["boot_s"]+
                                                cost["load_s"]+cost["wall_s"])
        rows[name]=dict(candidate=dict(value=c["switched"],costs=costs(True)),
                        baseline=dict(value=c["direct_repeat_errors"],costs=costs(False)),
                        signal=c["state_changed"],noise=c["repeat_errors"]+c["direct_repeat_errors"],
                        valid=valid,uncertainty=0)
    pairs,stops=paired.build(PLAN.read_bytes(),plan_sha256=PIN,
                             trials=["one preregistered Wave 8 loan panel"],observations=list(rows.items()))
    totals=Counter()
    ns=Counter()
    for name,r in checks.items():
        totals.update(r["counts"])
        ns.update(r["cost"]["ns"])
    check(len({item["inputs"]["x_sha"] for item in checks.values()})==8,"stratum collision")
    ledger=dict(train_process_s=sum(v["cost"]["wall_s"] for v in train.values()),
                train_optimizer_s=sum(v["cost"]["training_s"] for v in train.values()),
                learned_tensor_bytes=sum(v["tensor_bytes"] for v in train.values()),
                probe_process_s=sum(v["cost"]["wall_s"] for v in checks.values())+
                    sum(v["cost"]["boot_s"]+v["cost"]["load_s"] for k,v in checks.items() if "-id-" in k),
                probe_ns=dict(ns),maximum_MiB=max(r["candidate"]["costs"]["peak_process_MiB"]
                                                 for r in rows.values()))
    diagnostic=followup(hashes)
    return pairs,dict(precommit="7d2a22feb9e20684d1457d913546ce4df82d7129",hashes=hashes,
                      training=train,panels=checks,totals=dict(totals),costs=ledger,
                      controls=friend.exact(),followup=diagnostic,stops=stops)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    start=time.perf_counter()
    evidence,summary=collate()
    emit(PAIRS,evidence,args.record)
    emit(SUMMARY,summary,args.record)
    emit(RESULT,dict(evidence=PAIRS.relative_to(LAB).as_posix(),sha256=digest(PAIRS),
                     replay="python3 -B QCAT_HOLO/exp25b_observer/verify.py",
                     limits="Finite diagnostic of answer dependence, no performance claim. Summary SHA256 "+
                     digest(SUMMARY)),args.record)
    for key,v in summary["panels"].items():
        c=v["counts"]
        print(key,c["switched"],v["flips"],c["lost"],c["gained"],v["max_q16"])
    print(summary["totals"],summary["stops"],"audit_seconds",time.perf_counter()-start)
