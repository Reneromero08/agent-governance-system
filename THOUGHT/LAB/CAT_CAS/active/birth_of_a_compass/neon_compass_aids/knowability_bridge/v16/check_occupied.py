"""Recheck physical and numeric traces and bind the optional direct and routed guest.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: demand the actual borrow sequence as well as the application and restoration digests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed finite domain with two input availability masks
CARRIER: catalytic_tape
GEOMETRY: 4000 work words on a 4096-word tape, two live at a time
TAPE-NATIVE LOOP: route, verify both permissions, borrow, restore and check both full transcripts
REPRO: repository Python -B -W error v16/check_occupied.py --verify
HARDWARE DEPENDENCY: QEMU/KVM only for --live
"""

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time

import adaptive_routes as adaptive
from adaptive_routes import search,base
import frontier
import native_frontier
from native_math import HERE,digest,MathUnit
import native_op57 as op
from reversible import require
import seal_build as build
import verify_chain as vc


read=native_frontier.read
FIXED=read("occupied_search")
ADAPT=read("adaptive_routes")


def verify():
    require(native_frontier.report()==read("native_frontier"),"Previous ledger")
    samples=[]
    for rec in (FIXED,ADAPT):
        for name,pin in rec["sources"].items():
            frontier.pin(name,pin)
        for row in rec["held"]+rec["tuning"]+[rec["continuous"]]:
            pkt=search.make(row["seed"],row["length"],row["steps"],row["shape"])
            require(digest(pkt)==row["packet"] and digest(base.chain.arbitrary(row["packet"]))==row["tape"],
                    "Input drift")
            require(set(row["order"])==set(row["times_ns"]) and min(row["times_ns"].values())>0,"Clock")
            samples.append(row["packet"])
        long=rec["continuous"]
        _,summary=search.reference(pkt)
        require(all(long[k]==v for k,v in summary.items()) and long["steps"]==1_000_000
                and summary["touched"]==summary["allowed"],"Route replay")
    require(len(samples)==len(set(samples))==62,"Expected 62 distinct inputs")
    for method,info in FIXED["checks"].items():
        require(info==dict(maps=267,unique_maps=265,addresses=400657),"Rank sweep")
        for trials,results in (("tuning","scores"),("held","summary")):
            require(search.metrics(FIXED[trials],method)==FIXED[results][method],"Selector times")
    repeat=FIXED["continuous"]
    two=search.make(repeat["seed"],repeat["length"],repeat["steps"],"two")
    _,control=search.reference(two)
    require(digest(two)==FIXED["alternate"]["packet"] and control==FIXED["alternate"]["route"]
            and control["numerical"]==repeat["numerical"] and control["physical"]!=repeat["physical"],
            "Changed-availability control")
    gains=adaptive.scores(ADAPT["tuning"],ADAPT["images"])
    winner=adaptive.select(gains,ADAPT["sizes"])
    require(winner==ADAPT["selection"]=="rank250" and gains==ADAPT["gains"],"Adaptive selection")
    for control,stats in ADAPT["summary"].items():
        require(adaptive.comparison(ADAPT["held"],winner,control)==stats,"Adaptive held trials")
    require(ADAPT["invalid"]==FIXED["failures"]["invalid_per_build"]==20 and
            set(ADAPT["faults"])==set(FIXED["failures"]["mutations"])=={"alias","forbidden","outside","swap"},
            "Adversarial cases")
    return winner


def want(pkt,blob,accepted,routed=False):
    magic,version,code,flags,nbytes,holo,seed,z=struct.unpack_from("<8sIIII32sII",pkt)
    require(magic==b"HOLO140\0" and version==flags==1 and z==0 and nbytes==len(pkt)-64 and
            (code in (18,44) if routed else code==62) and (blob in pkt[64:] if routed else blob==pkt[64:]),
            "R621 packet")
    n=4000 if routed else 4096
    before=digest(op.tapes(seed)[0][:4*n])
    ref=dict(opcode=62,op_name="R621",mb_magic_ok=True,sha_abc=digest(b"abc"),initrd_bytes=len(pkt),
             initrd_sha256=digest(pkt),holo_json_sha256=holo.hex(),tape_bytes=4*n,sha_tape_before=before,
             sha_tape_after=before,tape_restored_exact=True,accepted=accepted)
    if accepted:
        output,report=search.reference(blob)
        state,steps,x,y=struct.unpack_from("<4I",output)
        ref.update(steps=steps,state=state,x=x,y=y,trace_sha256=report["numerical"],route_sha256=report["physical"])
    else:
        ref.update(error="r621_refused")
    return ref


def inputs():
    for i,tag in enumerate(adaptive.SHAPES):
        yield tag,search.make(0x621ff0+i,i*9+1,1003,tag),True
    ok=search.make(0xb5,44,849,"disjoint")
    yield "truncated",ok[:-1],False
    yield "overlong",ok+b"\0",False
    yield "empty",ok[:4]+bytes(500)+ok[504:],False
    yield "single",ok[:504]+search.bitset([3999])+ok[1004:],False


def transport(source):
    # Exercise the same guest leaf and serializer with a private bounded byte sink.
    body=source.split("void v11_register_external_modules",1)[0]
    body=build.replace(body,'#include "serial_guest.c"',op.math_services())
    body+=r"""
int host_op57(volatile uint32_t *t, volatile uint32_t *d, const uint8_t *p, uint32_t n,
              const uint8_t *bind, uint8_t *out, uint32_t limit, uint32_t *commits) {
    if (n<64) return -1;
    primary=t; diagnostic=d; sink=out; cap=limit;
    pos=completed=overrun=routed=0;
    r60_leaf(t,d,p+64,n-64,bind,bind+32,p+24,n,bind+64);
    *commits=completed;
    return overrun ? -1:(int)pos;
}
"""
    frames={}
    changes=0
    with MathUnit(body) as unit:
        fn=op.function(unit)
        for name,blob,valid in inputs():
            pkt=op.packet(62,blob,847,name)
            expected=want(pkt,blob,valid)
            raw,_=op.Call(pkt).invoke(fn,valid)
            require(raw==frame(expected),"Callback byte mismatch "+name)
            changes+=vc.mutations(expected)
            frames[name]=digest(raw)
    return dict(frames=frames,mutations=changes)


def frame(d):
    return b"QEMU_JSON_BEGIN\n"+json.dumps(d,separators=(",",":")).encode("ascii")+b"\n\nQEMU_JSON_END\n"


def prepare():
    selection=verify()
    build.units()
    guest=adaptive.guest(int(selection[4:]))
    callback=transport(guest)
    build.compile_unit(guest)
    options=[x for x in build.flags() if x!="-Werror"]
    p=subprocess.run(["gcc","-pipe",*options,"-Wstack-usage=1","-S","-o","-","-x","c","-"],
                     text=True,input=guest,cwd=HERE,env={**os.environ,"LC_ALL":"C"},capture_output=True,check=True)
    require("r60_leaf:" in p.stdout and not re.search(r"\b(?:call|jmp)\s+__\w+",p.stdout),"Guest build")
    estimates={}
    for row in p.stderr.split("In function ")[1:]:
        label=re.search(r"(r6[02]_\w+)",row.splitlines()[0])
        size=re.search(r"stack usage (?:is|might be) (\d+) bytes",row)
        if label and size:
            estimates[label[1]]=int(size[1])
    require("r60_leaf" in estimates,"Missing stack estimates")
    result=dict(scope="Native callback, offline transcript checks and 32-bit compilation. No QEMU.",
                source=digest(guest.encode()),assembly=digest(p.stdout.encode()),selection=selection,
                frames=estimates,transport=callback,controls=[base.preflight(k) for k in base.METHODS],
                sources={s.name:digest(s.read_bytes()) for s in
                         (Path(__file__),HERE/"adaptive_routes.json",HERE/"native_frontier.py")})
    return result


def live(receipt):
    from stage_search import bs,h,link
    import serial_search as uart
    run=h.prepare_run()
    print("R621 workspace",run,flush=True)
    image=h.compile_vm_v151(run)
    parent=uart.build(run,image,build.SERIAL["burst"])
    require(image["elf_sha256"]==build.CONTROL["build"] and
            digest(parent.read_bytes())==build.SERIAL["images"]["native"],"Wrong parent")
    obj=run/("stage_"+build.SERIAL["stage"])/"v11_core_registry.o"
    dest=run/"occupied"
    dest.mkdir()
    source=adaptive.guest(int(receipt["selection"][4:]))
    require(digest(source.encode())==receipt["source"],"Guest input drift")
    build.compile_unit(source,dest/"v11_legacy_ops.o")
    elf=link(run,image["source_sha256"],obj,dest/"guest.elf",overrides=dest)
    cases=list(inputs())
    for job in (FIXED["continuous"],ADAPT["continuous"]):
        blob=search.make(job["seed"],job["length"],job["steps"],job["shape"])
        cases.append(("million_"+job["shape"],blob,True))
    records={}
    for name,blob,ok in cases:
        start=time.perf_counter_ns()
        pkt,pin,tag=h.pack_holo_pkt(62,blob,847,name)
        result=h.run_kvm_raw_pkt(elf,pkt,name)
        middle=time.perf_counter_ns()
        reply=want(pkt,blob,ok)
        vc.check(result["data"],reply)
        raw=(run/"boots"/(name+".serial.txt")).read_bytes()
        require(result["rc"]==1 and not result["stages"] and raw==frame(reply),"Standalone reply")
        if ok:
            h.verify_receipt(result,pkt,62,847,tag)
        if name in receipt["transport"]["frames"]:
            require(digest(raw)==receipt["transport"]["frames"][name],"Different guest bytes")
        records[name]=dict(input=pin,output=digest(raw),launch_ns=middle-start,verify_ns=time.perf_counter_ns()-middle)
    for code,encode in ((18,bs.pipeline),(44,bs.gf.r.route)):
        for ok in (True,False):
            name=f"route_{code}_{int(ok)}"
            blob=search.make(333,64,2047,"two")
            if not ok:
                blob=blob[:504]+bytes(500)+blob[1004:]
            body=encode([(55,h.build_op55_blind_mode0_payload()[0]),(62,blob),(42,b"")])
            pkt,pin,tag=h.pack_holo_pkt(code,body,728,name)
            r=h.run_kvm_raw_pkt(elf,pkt,name)
            d=r["data"]
            vc.check(r["stages"][1],want(pkt,blob,ok,True))
            require(r["rc"]==1 and d["initrd_sha256"]==pin and d["holo_json_sha256"]==tag and d["preflight_ok"]
                    and d["tape_restored_exact"] and d["sha_tape_before"]==d["sha_tape_after"]==h.expected_tape_sha(728),
                    "Router envelope")
            if ok:
                h.verify_receipt(r,pkt,code,728,tag)
                trace=d["stage_bus_snapshots" if code==18 else "step_bus_snapshots"]
                require(len(trace)==3 and trace[0]==trace[1] and trace[0][6]==0xF11C0001,"Live bus changed")
            else:
                require(not d["completed"] and d["leaf_refused"] and d["failed_opcode"]==62
                        and [msg["opcode"] for msg in r["stages"]]==[55,62],"Skipped refusal")
            records[name]=dict(input=pin,output=digest((run/"boots"/(name+".serial.txt")).read_bytes()))
    require(len(records)==19,"Guest case count")
    print(json.dumps(dict(elf=digest(elf.read_bytes()),records=records),sort_keys=True,indent=2))


if __name__=="__main__":
    args=argparse.ArgumentParser()
    mode=args.add_mutually_exclusive_group(required=True)
    for name in ("preflight","live","verify"):
        mode.add_argument("--"+name,action="store_true")
    options=args.parse_args()
    if options.preflight:
        print(json.dumps(prepare(),sort_keys=True,indent=2))
    elif options.verify:
        winner=verify()
        receipt=read("occupied_preflight")
        for key,sha in receipt["sources"].items():
            frontier.pin(key,sha)
        require(receipt["selection"]==winner and receipt["source"]==digest(adaptive.guest(int(winner[4:])).encode())
                and len(receipt["transport"]["frames"])==13,"Wrong preflight")
        print("PASS prior evidence, route replays, 62 distinct inputs and 13 callback frames")
    else:
        data=prepare()
        require(data==read("occupied_preflight"),"Guest preflight differs")
        live(data)
