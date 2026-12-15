"""Replay the scale claim, capacity bounds, retained proofs and native controls.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure active variables, proof cost and policy choice for S641
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/wide_frontier.py --full
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
"""

import argparse
import itertools
import json
from pathlib import Path

import check_live_wide as live
import check_wide as tests
from check_wide import study,w,proof,require,digest,HERE,read
import run_wide as runner
import span_frontier as previous
import wide_oracle as oracle


def bounds():
    name="holo_qemu_unified_4pillar_vm_v10.c"
    reference=w.b.pin(HERE.parent/name,live.CONTROL["full_source_sha256"][name])
    require("#define K2_MAX_N   520U" in reference and "#define K2_MAX_M   3200U" in reference,"V15.1")
    require(w.N==w.M==2**19-1 and w.D==9437184 and w.U==7864317,"Bounded domain")
    dimension=w.N*(w.N-1)//2
    deg=16
    row=6*deg*(deg-1)
    # A pivot contributes at most (d-1) times its integer weight.
    weight=6*deg*max((d-1)*(512//(d+4)) for d in range(2,deg+1))
    root=2805
    require(w.U<root**2 and w.U<2**23 and dimension<2**37 and row<=4000,"Widths")
    limit=133877
    require(limit>=2*65536+root and
            (limit-root)*32768>=65536*(32768+1+root),"Normalization")
    # Both weighted row and column sums obey the same bound by symmetry.
    raw=(weight*max(1024*root,limit)+31)//32+row*root
    per_entry=(weight*131072+31)//32+row
    require(raw<2**32 and per_entry<2**31,"Norm accumulation")
    escapes=limit**2//2560**2
    storage=w.U+limit**2//120**2+3*(limit**2//1920**2)
    require(escapes<=3072 and 5119+3072<=8192 and storage<=10*1024**2,"Codec storage")
    return dict(n=w.N,m=w.M,variables_vs_r2=w.N/520,clauses_vs_r2=w.M/3200,
                pair_dimension=dimension,prior_dimension=520*519//2,degree=deg,row=row,weight=weight,
                max_terms=w.D,max_active=w.U,norm_lt=limit,raw_norm_lt=raw,max_abs_raw=per_entry,
                escapes=escapes,normalized_bytes=storage,stream_bytes=10*1024**2)


def stable(obj):
    if isinstance(obj,(list,tuple)):
        return [stable(x) for x in obj]
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items() if not k.endswith("_ns") and k not in
                ("max_rss_kib","ns","summary","selection")}
    return obj


def trials(training,confirmed):
    method,image=runner.pins()
    require(confirmed["images"]["recompute"]==training["images"][0] and method==2 and
            image==training["images"][method],"Selected build")
    orders=training["orders"]
    require(orders==list(map(list,study.study.ORDERS)) and len(orders)==6 and
            {tuple(o) for o in orders}==set(itertools.permutations(range(3))),"Balanced training")
    for pkt,r in zip(study.study.jobs(),training["rows"],strict=True):
        require(digest(pkt)==r["packet"],"Training packet")
        previous.earlier.timings(r["ns"],range(3),6)
    study.replay(confirmed)
    seen={r["packet"] for r in training["rows"]}
    cases=[]
    for i,r in enumerate(confirmed["rows"]):
        msg=r["receipt"]
        n,m=r["n"],r["result"]["m"]
        graph=r["graph"]
        require(r["packet"] not in seen and n==graph["active"]==r["result"]["n"] and
                graph["histogram"][:2]==[0,0] and graph["components"]==(2 if i==3 else 1),"Actual coverage")
        seen.add(r["packet"])
        previous.earlier.timings(r["ns"],study.ORDERS[0],2)
        base=r["plans"]["recompute"]
        actual=r["plans"]["selected"]
        require(len(actual)==len(base)==12 and all(t[0]==0 for t in base) and
                [t[0] for t in actual]==[int(i==3)]+[1]*11 and
                all(0<=t[1]<=10*1024**2 and 0<=t[2]<=3072 for t in base+actual),"Dispatch")
        require(r["result"]["status"]==("UNSAT" if i==3 else "SAT"),"Proof category")
        if i==2:
            require(n==m==w.N and msg["shape"][2]==w.D and graph["largest"]==n and
                    graph["histogram"]==[0,0,3,524281,3],"Exact limit")
        cases.append(dict(name=r["label"],components=graph["components"],dimension=r["result"]["dimension"],
            n=n,m=m,shape=msg["shape"],status=r["result"]["status"],before=msg["values"][12],
            after=msg["values"][13],flips=msg["values"][15],passes=24-sum(t[0] for t in actual),
            stream=max(t[1] for t in actual),escapes=max(t[2] for t in actual),ns=r["ns"]["selected"]))
    return cases


def controls(record,plan,trace,study_rows):
    tests_done=record["shared"]
    refusal=record["refusals"]
    layout=record["layout"]
    require(tests_done["image"]==runner.pins()[1] and layout["combined"]==53689346 and
            layout["legacy"]["symbols"]["shared"]==52548796 and layout["pointer"]==4 and
            tests_done["image"]["sizes"][0]==52548800,"Static reservation")
    require(len(tests_done["interleaved"])==39 and tests_done["legacy_invalid"]==94 and
            len(refusal["invalid"])==17 and len(refusal["altered"])==18 and refusal["framing"]==4
            and refusal["route"] and refusal["preimage"] and set(record["errors"])==set(tests.FAULTS)
            and len(record["errors"])==16,"Refusals")
    require(plan["registry"]==layout["registry"]["source"]==digest(w.core(plan["mode"]).encode())
            and plan["legacy"]==layout["legacy"]["source"]==digest(w.legacy().encode()) and
            plan["answers"]==[[digest(pkt),frame] for pkt,frame,_ in live.extras()] and
            len(plan["answers"])==23 and plan["replay"]==237 and len(plan["invalid"])==19 and
            plan["legacy_pairs"]==21 and plan["legacy_invalid"]==94 and plan["nested"]==2,"Guest coverage")
    archive=read("scale_archive")
    require(plan["archive"]==live.archive_plan(archive["rows"],archive["streams"]),"Expected guest replies")
    same=[x for x in tests_done["answers"] if "prior" in x]
    require(len(same)==len(tests.SAME)==12 and len(tests_done["answers"])==16,"Common jobs")
    a,b=(sum(r[k] for r in same) for k in ("prior_ns","callback_ns"))
    ranks=[]
    for row,case in zip(trace["rows"],study_rows[2:],strict=True):
        values=case["receipt"]["values"]
        power=row["power"]
        require(row["seed"]==case["seed"] and row["n"]==case["n"] and row["m"]==case["result"]["m"]
                and len(power["rounds"])==12 and power["high"]>0 and power["last"]>2**36 and
                row["vectors"]["trace_bytes"]==48*4*row["n"] and row["vectors"]["scores"]==values[:2] and
                row["ending"]["scores"]==values[3:6] and row["ending"]["changed"]==values[15],"Oracle coverage")
        ranks.append(dict(high=power["high"],last=power["last"],kept=row["vectors"]["kept"]))
    return dict(jobs=12,span_ns=a,wide_ns=b,span_over_wide=a/b,legacy_calls=39,legacy_invalid=94,
                faults=16,mutated=22,invalid=17,host_bank=52548800,i386_bank=52548796,
                combined_static=layout["combined"],pointer=layout["pointer"],ranks=ranks,
                guest_answers=23,guest_controls=237,expected_registry=12)


def report(full=False,retime=False):
    require(__debug__ and previous.report()==read("span_frontier"),"Previous frontier")
    names=("wide_search","wide_confirm","wide_oracle","check_wide","wide_guest_plan")
    docs=[read(k) for k in names]
    for entry in docs:
        for name,sha in entry["sources"].items():
            w.b.pin(HERE/name,sha)
    training,confirmed,trace,record,plan=docs
    limits=bounds()
    cases=trials(training,confirmed)
    checks=controls(record,plan,trace,confirmed["rows"])
    if full or retime:
        require(stable(tests.run())==stable(record),"Regressions")
        require(stable(oracle.run())==stable(trace),"Arithmetic")
        require(live.preflight()==plan,"Guest preflight")
        pkt=w.packet(*study.formula(2))
        answer=runner.solve(pkt)
        require(runner.check(pkt,answer)==confirmed["rows"][2]["result"] and
                json.loads(answer)["receipt"]==confirmed["rows"][2]["receipt"],"Public CLI")
    if retime:
        fresh=study.study.run()
        require(stable(fresh)==stable(training),"Training answers")
        new=json.loads(json.dumps(study.run()))
        study.replay(new)
        require(stable(new)==stable(confirmed),"Changed paired answers")
        print("New training decision",fresh["selection"],"Fixed policy replay",new["summary"])
    sources=(Path(__file__),HERE/"run_wide.py",*(HERE/(k+".json") for k in names))
    return dict(scope="Native S641 only. No linked image or guest measurement.",bounds=limits,
                selected=training["selection"],timing=confirmed["summary"],cases=cases,checks=checks,
                sources={path.name:digest(path.read_bytes()) for path in sources})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    for name in ("full","retime","derive"):
        mode.add_argument("--"+name,action="store_true")
    opt=parser.parse_args()
    result=report(opt.full,opt.retime)
    if opt.derive:
        print(json.dumps(result,sort_keys=True,indent=2))
    else:
        require(result==read("wide_frontier"),"Scale ledger")
        print("PASS S641. Four independent proof checks, 524287 active variables, 16 injected faults, 23 planned answers.")
