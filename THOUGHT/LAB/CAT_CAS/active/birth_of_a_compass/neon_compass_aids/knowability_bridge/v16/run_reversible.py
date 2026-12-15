"""Gated replay of an experimental R601 extension, isolated from the stock registry.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: observe one trace-bound million-transition chain inside one guest boot
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4000 work words and 96 protected words
TAPE-NATIVE LOOP: translate, unmix, compare, restore, hash and independently replay the trace
REPRO: python -B -W error v16/run_reversible.py --preflight
HARDWARE DEPENDENCY: QEMU/KVM only for --live
"""

import argparse
import json
from pathlib import Path
import time

import chain_search as search
import seal_build as build
import serial_search as uart
import stage_search as stage
import verify_chain as vc
from reversible import HERE, payload, require
from stage_search import bs, h

POLICY = json.loads((HERE/"chain_search.json").read_bytes())["length_steps_cut"]
CALLBACK = json.loads((HERE/"chain_callbacks.json").read_bytes())
MODEL = json.loads((HERE/"reversible_receipt.json").read_bytes())["result"]


def pins():
    for file in ("chain_callbacks.json","chain_search.json","reversible_compiler.json"):
        for name,digest in json.loads((HERE/file).read_bytes())["sources"].items():
            build.pin(HERE/name,digest)
    build.units()
    for fault in vc.VARIANTS:
        expected = CALLBACK["variants"][fault or "normal"]["source_sha256"]
        require(vc.sha(vc.source(fault).encode())==expected, "Changed R601 variant")
    require(POLICY==[1,64],"Review the new host policy")


def images(run):
    base = h.compile_vm_v151(run)
    parent = uart.build(run,base,build.SERIAL["burst"])
    require(vc.sha(parent.read_bytes())==build.SERIAL["images"]["native"] and
            base["elf_sha256"]==build.CONTROL["build"],"Wrong R601 ancestors")
    core = run/("stage_"+build.SERIAL["stage"])/"v11_core_registry.o"
    out = {}
    for fault in vc.VARIANTS:
        dest = run/("chain_"+(fault or "normal"))
        dest.mkdir()
        build.compile_unit(vc.source(fault),dest/"v11_legacy_ops.o")
        out[fault] = stage.link(run,base["source_sha256"],core,dest/"r601.elf",overrides=dest)
    return out


def want(packet, blob, accepted, routed=False):
    if accepted:
        direct = vc.reference(blob)
        quick = search.adaptive(blob,POLICY)
        vc.check(quick,direct)
    else:
        direct = None
    return vc.expected(packet,direct,routed=routed)


def single(elf,name,blob,accepted,seed):
    before = time.perf_counter_ns()
    pkt,pin,header = h.pack_holo_pkt(60,blob,seed,name)
    res = h.run_kvm_raw_pkt(elf,pkt,name)
    after = time.perf_counter_ns()
    expected = want(pkt,blob,accepted)
    vc.check(res["data"],expected)
    require(res["rc"]==1 and not res["stages"],"Unexpected standalone shape")
    raw = (h.SCRATCH/"boots"/(name+".serial.txt")).read_bytes()
    text = json.dumps(expected,separators=(",",":")).encode("ascii")
    require(raw==b"QEMU_JSON_BEGIN\n"+text+b"\n\nQEMU_JSON_END\n","Unexpected serial bytes")
    if accepted:
        h.verify_receipt(res,pkt,60,seed,header)
    else:
        try:
            h.verify_receipt(res,pkt,60,seed,header)
        except ValueError:
            pass
        else:
            raise AssertionError("Generic verifier accepted a refusal")
    done = time.perf_counter_ns()
    return dict(packet=pin,serial=vc.sha(raw),guest_wall_ns=after-before,
                verify_ns=done-after,total_ns=done-before,reply=res["data"])


def router(elf,fault,outer,encode):
    name = f"chain_{outer}_{fault or 'normal'}"
    seed = 0xacced
    blob = payload(0x6baa31,33,2051)
    control = h.build_op55_blind_mode0_payload()[0]
    body = encode([(55,control),(60,blob),(42,b"")])
    pkt,pin,header = h.pack_holo_pkt(outer,body,seed,name)
    res = h.run_kvm_raw_pkt(elf,pkt,name)
    d,leaves = res["data"],res["stages"]
    require(res["rc"]==1 and d["preflight_ok"] and d["initrd_sha256"]==pin
            and d["holo_json_sha256"]==header and d["tape_restored_exact"] and
            d["sha_tape_before"]==d["sha_tape_after"]==h.expected_tape_sha(seed),
            "Router envelope")
    vc.check(leaves[1],want(pkt,blob,not fault,True))
    if not fault:
        h.verify_receipt(res,pkt,outer,seed,header)
        trace = d["stage_bus_snapshots" if outer==18 else "step_bus_snapshots"]
        require(len(trace)==3 and trace[0]==trace[1] and trace[0][6]==0xF11C0001,
                "R601 altered the populated bus")
    else:
        count = d["stages_ok" if outer==18 else "nodes_executed"]
        require(d["completed"] is False and d["leaf_refused"] is True and count==1 and
                d["failed_opcode"]==60 and [msg["opcode"] for msg in leaves]==[55,60],
                "Refusal did not stop the next operation")
    return dict(packet=pin,serial=vc.sha((h.SCRATCH/"boots"/(name+".serial.txt")).read_bytes()))


def preflight():
    count = 0
    for name,blob,ok in vc.cases():
        pkt,_,_ = h.pack_holo_pkt(60,blob,17,name)
        reply = want(pkt,blob,ok)
        count+=vc.mutations(reply)
        if ok:
            h.verify_receipt(dict(tag=name,data=reply,stages=[],rc=1),pkt,60,17,pkt[24:56].hex())
    for outer,encode in ((18,bs.pipeline),(44,bs.gf.r.route)):
        blob = payload(0x6baa31,33,2051)
        body = encode([(55,h.build_op55_blind_mode0_payload()[0]),(60,blob),(42,b"")])
        pkt,_,_ = h.pack_holo_pkt(outer,body,0xacced,"preflight")
        for good in (True,False):
            count+=vc.mutations(want(pkt,blob,good,True))
    print("PASS offline packet construction and",count,"mutation checks. No boots.")


def live():
    run = h.prepare_run()
    print("R601 workspace",run,flush=True)
    builds = images(run)
    records = {}
    for name,blob,ok in vc.cases():
        records[name] = single(builds[None],name,blob,ok,0x601)
    for fault,elf in builds.items():
        if fault:
            records[fault] = single(elf,fault,payload(9,32,17),False,0x1111160)
        for outer,encode in ((18,bs.pipeline),(44,bs.gf.r.route)):
            records[f"{outer}_{fault or 'normal'}"] = router(elf,fault,outer,encode)
    # One continuous million-stage run plus an independent long workload.
    for tag,seed,length in (("million",MODEL["seed"],MODEL["length"]),("fresh",0xb6d7290d,127)):
        blob = payload(seed,length,1_000_000)
        record = single(builds[None],tag,blob,True,seed)
        if tag=="million":
            require(vc.sha(blob)==MODEL["workload_sha256"] and
                    record["reply"]["trace_sha256"]==MODEL["stage_trace_sha256"],"Model drift")
        records[tag] = record
    require(len(records)==31,"Incomplete boot set")
    result = dict(scope="Optional native R601 image. Timings include both host oracles.",
                  variants={f or "normal":vc.sha(p.read_bytes()) for f,p in builds.items()},
                  inputs={p:vc.sha((HERE/p).read_bytes()) for p in
                          ("chain_callbacks.json","chain_search.json","run_reversible.py")},
                  boots=len(records),cases=records)
    with (run/"r601.json").open("x") as fp:
        json.dump(result,fp,indent=2,sort_keys=True)
        fp.write("\n")
    print("PASS",len(records),"boots",run/"r601.json")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    mode = args.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--live",action="store_true")
    opts = args.parse_args()
    pins()
    if opts.live:
        live()
    else:
        preflight()
