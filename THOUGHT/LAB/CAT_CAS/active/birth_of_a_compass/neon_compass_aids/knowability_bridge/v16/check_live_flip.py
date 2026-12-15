"""Pin the W561 winner and compare it against the exact original and guarded guests.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: charge all parsing, both search arms, restoration, transport and proof checking
BRANCH_STATUS: OPEN
OFF_MOONSHOT: OP56 CNF readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word arrays and a maximum footprint of 1980 parity words
TAPE-NATIVE LOOP: preserve all 222 controls and 15 guarded runs and refuse three readback defects
REPRO: repository Python -B -W error v16/check_live_flip.py --preflight
HARDWARE DEPENDENCY: QEMU/KVM for --live only
"""

import argparse
import json
import os
from pathlib import Path
import re
import time
from statistics import median

import flip_search as search
from check_flip import CHOICE,SEARCH
from flip_build import HERE,build,digest
from flip_cases import manifest,fixture,verify,packet
import frontier
from reversible import require

plugin=search.build.plugin
replace=build.replace
FAULTS=("inject","read","inverse")


def validate():
    checks=json.loads((HERE/"check_flip.json").read_bytes())
    for item in (SEARCH,checks):
        for name,sha in item["sources"].items():
            frontier.pin(name,sha)
    prior=manifest()
    require(all(prior["boots/"+tag][1]==sha for tag,sha in SEARCH["published"].items())
            and len(SEARCH["published"])==8,"Published bytes")
    train,rows,stress=(SEARCH[k] for k in ("tuning","matched","stress"))
    require([x["profile"] for x in rows]==list(search.MAIN) and len(rows)==12 and
            [x["profile"] for x in stress]==list(search.OTHER) and len(stress)==12,"Coverage")
    require(len({r["packet"] for r in train+rows+stress})==32,"Overlapping panels")
    for r in train+rows+stress:
        k,seed=r["profile"],r["seed"]
        pkt=packet(56,fixture(seed,k),seed^0x7a5619,k+str(seed))
        require(digest(pkt)==r["packet"],"Job changed")
        for key,cost in r["cost"].items():
            require(all(key in order for order in r["order"]) and
                    all(len(v)==len(r["order"]) for v in cost.values()),"Missing timing")
            for i,t in enumerate(cost["total"]):
                require(t>=sum(cost[x][i] for x in ("kernel","verify","prepare")),"Cost arithmetic")
    scores=search.score(train,search.build.METHODS)
    require(scores==SEARCH["scores"] and search.select(scores,SEARCH["layouts"])==CHOICE,"Selection drift")
    require(search.summarize(rows,CHOICE)==SEARCH["summary"] and search.summarize(stress,CHOICE)==SEARCH["extra"],
            "Ratios changed")
    require([r["answer"]["status"] for r in rows]==["UNSAT","SAT"]*6,"Undecided primary cases")
    require(set(checks["faults"])==set(FAULTS) and checks["positive"]==397 and checks["malformed"]==18 and
            len(checks["tampered"])==16 and checks["controls"]["index_overflow"]["index"]==2 and
            checks["controls"]["exact4096"]["steps"]==4098,"Adversarial coverage")
    return SEARCH["summary"]


def meter(method):
    body=plugin(method)
    marker='#include "holo_v11_abi.h"'
    body=replace(body,marker,marker+'\n#include "meter.h"')
    for marker,label in (("    /* Strict V15.1 ZERO-HINT","begin"),("    P56Res pure =","pure"),
                         ("    P56Res hyb  =","hyb"),("    if (n_vars & 31U)","post")):
        body=replace(body,marker,"    uint64_t ticks_"+label+"=v16_tick();\n"+marker)
    # The computation interval ends after the guest's restoration and
    # diagnostic hashes. All instrumentation output comes afterwards.
    marker="    int restored = v11_sha_eq(sha_before, sha_after);"
    return replace(body,marker,marker+r"""
    __asm__ volatile ("" : : "r"(restored), "r"(nk_det) : "memory");
    uint64_t ticks_end=v16_tick();
    (void)v16_meter;
    v11_serial_puts("F56_TSC");
    v16_print_ticks(ticks_hyb-ticks_pure);
    v16_print_ticks(ticks_post-ticks_hyb);
    v16_print_ticks(ticks_end-ticks_begin);
    v11_serial_putc('\n');""")


def preflight():
    validate()
    sources={}
    for method in ("r2",CHOICE):
        require(search.build.preflight(method)==SEARCH["layouts"][method],"Compiler drift "+method)
        sources["timed_"+method]=meter(method)
    for defect in FAULTS:
        sources[defect]=plugin(CHOICE,defect)
    for body in sources.values():
        build.compile_unit(body)
    return dict(scope="32-bit assembly and syntax only",selected=CHOICE,
                inputs={k:digest(body.encode()) for k,body in sources.items()},
                sources={p.name:digest(p.read_bytes()) for p in
                         (Path(__file__),HERE/"meter.h",HERE/"check_flip.json",HERE/"compare_revision.py",
                          HERE/"check_stage.py",HERE/"stage_search.py")})


def extract(raw):
    line,body=raw.split(b"\n",1)
    require(re.fullmatch(rb"F56_TSC(?: [0-9]+){6}",line),"Timing frame")
    parts=list(map(int,line.split()[1:]))
    require(all(0<=v<2**32 for v in parts),"TSC words")
    pure,hyb,total=[(a<<32)+b for a,b in zip(parts[::2],parts[1::2],strict=True)]
    require(0<pure and 0<hyb and total>=pure+hyb,"TSC intervals")
    return body,dict(pure=pure,hybrid=hyb,computation=total)


def live(ref):
    import check_stage as gate
    import compare_revision
    from stage_search import bs,h,link
    r=bs.gf.r
    if ref:
        ref=ref.resolve(strict=True)
        require(ref.parent==Path(os.environ["TMPDIR"]).resolve(strict=True),"Wrong allocation")
        gate.manifest(ref)
        run=h.prepare_run()
        base=h.compile_vm_v151(run)
        r.neo.build(h,base)
        for mode in ("contract","inverse","suppress"):
            r.control_image(run,base,mode)
    else:
        run,base,_=r.run_suite()
        ref=run
    print("OP56 verification workspace",run,flush=True)
    for name,pin in build.CONTROL["images"].items():
        require(digest((run/name).read_bytes())==pin,"Reference changed at "+name)
    _,old=compare_revision.ancestor(run,base)
    core=run/"v11_core_registry.o"
    folder=run/"flip"
    folder.mkdir()

    def make(name,text,historical=False,mixed=False):
        dest=folder/name
        dest.mkdir()
        if historical:
            obj=Path(build.PLUGIN).with_suffix(".o")
            os.link(old.parent/obj,dest/obj)
        build.compile_unit(text,dest/Path(search.build.NAME).with_suffix(".o"))
        return link(run,base["source_sha256"],core,dest/"guest.elf",overrides=dest,mixed=mixed)

    images={"native":make("selected",plugin(CHOICE)),"ne15":make("mixed",plugin(CHOICE),mixed=True),
            "compat":run/"v11_4tu_backcompat.elf"}
    # Previously registered omission and suppression tests deliberately
    # target the original source. Retain those exact negative binaries.
    for variant in ("inverse","suppress","contract"):
        images[variant]=run/variant/"control.elf"
    replay=gate.replay(ref,folder/"replay",images)
    h.SCRATCH=folder/"guard"
    results=bs.gf.exercise(images["native"])
    focused=json.loads((build.HERE.parent/"audit_v15_1/guarded_feedback_receipt.json").read_bytes())
    require(all(focused[k]==v for k,v in results.items()),"OP57 answers")
    for name,expected in focused["packet_serial"].items():
        require([digest((h.SCRATCH/"boots"/(name+ext)).read_bytes()) for ext in
                 (".holo.bin",".serial.txt")]==expected,"OP57 bytes")
    print("PASS",replay["matched"],"+",len(focused["packet_serial"]),flush=True)
    h.SCRATCH=folder/"proofs"
    faults={}
    payload=fixture(0x56faca,"parity")
    for name in FAULTS:
        elf=make(name,plugin(CHOICE,name))
        pkt,_,_=h.pack_holo_pkt(56,payload,151,name)
        ans=h.run_kvm_raw_pkt(elf,pkt,name)
        msg=ans["data"]
        require(ans["rc"]==1 and msg.get("rejected") is True and msg["reject_reason"]=="transition_check_failed"
                and msg["sha_tape_before"]==msg["sha_tape_after"]==h.expected_tape_sha(151),"Recovery")
        for code,encode in ((18,r.pipeline),(44,r.route)):
            result,leaves=r.refused(elf,code,encode([(56,payload),(42,b"")]),f"{name}_{code}")
            require(result["failed_opcode"]==56 and result["leaf_refused"] and not result["completed"] and
                    len(leaves)==1 and leaves[0]["reject_reason"]=="transition_check_failed","Commit after fault")
        faults[name]=digest(elf.read_bytes())
    builds={"r2":old,"candidate":images["native"],
            "timed_r2":make("timer_old",meter("r2"),True),
            "timed_candidate":make("timer_new",meter(CHOICE))}
    paired=[]
    for i,kind in enumerate(search.MAIN):
        seed=0x56b06200+i
        payload=fixture(seed,kind)
        order=list(builds)
        if (i//4)%2:
            order=order[2:]+order[:2]
        if (i//2)%2:
            order.reverse()
        cases={}
        expected=None
        for name in order:
            start=time.perf_counter_ns()
            pkt,pin,tag=h.pack_holo_pkt(56,payload,seed,f"matched_{i}")
            label=f"trial{i}_{name}"
            res=h.run_kvm_raw_pkt(builds[name],pkt,label)
            raw=(h.SCRATCH/"boots"/(label+".serial.txt")).read_bytes()
            returned=time.perf_counter_ns()
            ticks=None
            if name.startswith("timed_"):
                raw,ticks=extract(raw)
            h.verify_receipt(res,pkt,56,seed,tag)
            answer=verify(pkt,raw)
            done=time.perf_counter_ns()
            if expected is None:
                expected=raw
            require(raw==expected and answer["status"]==("UNSAT" if kind=="parity" else "SAT"),"Mismatch")
            cases[name]=dict(ticks=ticks,external_ns=returned-start,verify_ns=done-returned,total_ns=done-start)
        paired.append(dict(seed=seed,profile=kind,order=order,packet=pin,reply=digest(expected),cases=cases))
    ratios=dict(complete=[r["cases"]["r2"]["total_ns"]/r["cases"]["candidate"]["total_ns"] for r in paired])
    for key in ("pure","hybrid","computation"):
        ratios[key]=[r["cases"]["timed_r2"]["ticks"][key]/r["cases"]["timed_candidate"]["ticks"][key]
                     for r in paired]
    record=dict(regressions=replay,guarded=len(focused["packet_serial"]),faults=faults,
                images={k:digest(path.read_bytes()) for k,path in {**images,**builds}.items()},
                pairs=paired,ratios=ratios,medians={k:median(v) for k,v in ratios.items()})
    with (folder/"results.json").open("x") as dest:
        json.dump(record,dest,sort_keys=True,indent=2)
    print(json.dumps(record["medians"],sort_keys=True))


if __name__=="__main__":
    args=argparse.ArgumentParser()
    group=args.add_mutually_exclusive_group(required=True)
    for option in ("verify","live","preflight"):
        group.add_argument("--"+option,action="store_true")
    args.add_argument("--reference",type=Path)
    opt=args.parse_args()
    if opt.preflight:
        print(json.dumps(preflight(),sort_keys=True,indent=2))
    else:
        recorded=json.loads((HERE/"flip_preflight.json").read_bytes())
        for name,sha in recorded["sources"].items():
            frontier.pin(name,sha)
        if opt.verify:
            print("PASS matched ratios, controls and source hashes",validate()["kernel"])
        else:
            require(preflight()==recorded,"Preflight moved")
            live(opt.reference)
