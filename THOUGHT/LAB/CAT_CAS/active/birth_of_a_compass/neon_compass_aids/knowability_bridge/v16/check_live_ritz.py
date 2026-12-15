"""Match the five basis consumers on inputs that require real restarts.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: demand guest witness parity, verified residuals and exact shared-array reuse
BRANCH_STATUS: OPEN
OFF_MOONSHOT: specific finite Lanczos workspace optimization
CARRIER: catalytic_tape
GEOMETRY: eight retained vectors in the 36-row basis and the original 4096-word tape
TAPE-NATIVE LOOP: evaluate, verify restoration and recount all violated clauses from the witness
REPRO: repository Python -B -W error v16/check_live_ritz.py --preflight
HARDWARE DEPENDENCY: QEMU/KVM only for --live
"""

import argparse
import itertools
import json
import os
from pathlib import Path
import random
import struct
import subprocess

import check_stage as gate
import ritz_build as build
from reversible import require
from stage_search import bs, h, link, HERE, CONTROL, sha

OPS = (14,22,24,29,40)


def problem(op,seed,hard):
    rng = random.Random(seed)
    n = 11+seed%9
    # Each truth assignment violates exactly one of these eight clauses.
    clauses = [tuple((i+1)*s for i,s in enumerate(sign)) for sign in
               itertools.product((-1,1),repeat=3)] if hard else []
    for _ in range(3*n):
        row = [v*rng.choice((-1,1)) for v in rng.sample(range(1,n+1),3)]
        if not hard:
            row[0]=abs(row[0])
        clauses.append(tuple(row))
    options = {14:(16,8),22:(2,seed),24:(2,0),29:(2,0),40:(2,145)}
    header = struct.pack("<6I",n,len(clauses),16,16,*options[op])
    cap = b"HOLOCP10"+bytes(216) if op==40 else b""
    return header+cap+b"".join(struct.pack("<3h",*row) for row in clauses)


def violations(op,data,witness):
    n,m = struct.unpack_from("<II",data)
    require(len(witness)==n and set(witness)<={"0","1"},"Witness domain")
    entries = list(struct.iter_unpack("<3h",data[248 if op==40 else 24:]))
    require(len(entries)==m and all(1<=abs(k)<=n for r in entries for k in r),"Invalid problem")
    return sum(not any((witness[abs(k)-1]=="1")== (k>0) for k in row) for row in entries)


def verify(op,blob,msg,hard):
    w = msg["witness"]
    u = violations(op,blob,w)
    require(type(msg["final_unsat"]) is int and msg["final_unsat"]==u,"Bad residual count")
    if hard:
        require(u>=1,"Inconsistent truth table accepted")
        if op in (22,24,29):
            require(msg["cycles_used"]==2,"Expected a full restart")
        if op==14:
            require(msg["vecs_tried"]==8,"Expected full deflation")
    if op==40:
        cap = bytes.fromhex(msg["minted_capsule_hex"])
        require(len(cap)==224 and cap[:8]==b"HOLOCP10" and
                sha(cap[:192])==cap[192:].hex()==msg["out_seal_sha256"] and
                sha(w.encode())==cap[160:192].hex()==msg["wall4_witness_sha256"]
                and cap[48:80].hex()==msg["sha_tape_before"] and
                int.from_bytes(cap[156:160],"little")==u and msg["solved"] is (u==0),
                "Cross-wall capsule is inconsistent")


def preflight():
    receipt = json.loads((HERE/"ritz_receipt.json").read_bytes())
    for name,pin in receipt["sources"].items():
        require(sha((HERE/name).read_bytes())==pin,"Changed input "+name)
    source = build.source(True)
    require(sha(source.encode())==receipt["candidate"]["source_sha256"],"Compiler input drift")
    build.compile_unit(source)
    for op in OPS:
        for hard in (False,True):
            data = problem(op,0x2a02+op,hard)
            n, = struct.unpack_from("<I",data)
            require(violations(op,data,"1"*n)>=1 if hard else violations(op,data,"1"*n)==0,
                    "Invalid preflight fixture")
    print("PASS offline Ritz build and fixture checks",flush=True)


def build_all(run,base):
    folder = run/"ritz"
    folder.mkdir()
    obj = folder/"v11_legacy_ops.o"
    build.compile_unit(build.source(True),obj)
    result = {}
    for name in ("native","ne15","compat","inverse","suppress","contract"):
        overrides = folder
        if name in ("inverse","suppress","contract"):
            overrides = folder/name
            overrides.mkdir()
            for p in (run/name).glob("*.o"):
                os.link(p,overrides/p.name)
            os.link(obj,overrides/obj.name)
        result[name]=link(run,base["source_sha256"],run/"v11_core_registry.o",folder/(name+".elf"),
                          overrides=overrides,mixed=name=="ne15",compat=name=="compat")
    return result


def pair(original,variant,op,body,seed,name,checks):
    packet,pin,header = h.pack_holo_pkt(op,body,seed,name)
    hashes = set()
    for i,elf in enumerate((original,variant)):
        tag = name+"_"+str(i)
        response = h.run_kvm_raw_pkt(elf,packet,tag)
        h.verify_receipt(response,packet,op,seed,header)
        records = response["stages"] if op in (18,44) else [response["data"]]
        for (code,data,hard),msg in zip(checks,records,strict=True):
            verify(code,data,msg,hard)
        hashes.add(sha((h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()))
    require(len(hashes)==1,"Ritz image changed "+name)
    return [pin,hashes.pop()]


def live():
    run,base,_ = gate.r.run_suite()
    print("Ritz replay workspace",run,flush=True)
    for name,digest in CONTROL["images"].items():
        require(sha((run/name).read_bytes())==digest,"Unexpected baseline "+name)
    images = build_all(run,base)
    native = images["native"]
    folder = native.parent
    replay = gate.replay(run,folder/"replay",images)
    h.SCRATCH = folder/"focused"
    bs.gf.exercise(native)
    focused = json.loads((HERE.parent/"audit_v15_1/guarded_feedback_receipt.json").read_bytes())
    for name,pins in focused["packet_serial"].items():
        require([sha((h.SCRATCH/"boots"/(name+ext)).read_bytes()) for ext in
                 (".holo.bin",".serial.txt")]==pins,"OP57 mismatch")
    h.SCRATCH = folder/"new"
    records = {}
    for op in OPS:
        for hard in (False,True):
            tag = f"direct_{op}_{int(hard)}"
            seed = 0x2a02+op
            blob = problem(op,seed,hard)
            records[tag] = pair(base["elf_path"],native,op,blob,seed,tag,[(op,blob,hard)])
        gate.r.refused(native,op,blob[:-1],f"short_{op}",preinit=True)
    for outer,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        checks = [(op,problem(op,0x29ac+i,True),True) for i,op in enumerate((14,22,24,14,29,40,22))]
        body = encode([(op,data) for op,data,_ in checks])
        name = f"reuse_{outer}"
        records[name] = pair(base["elf_path"],native,outer,body,0x2a47,name,checks)
    report = dict(regression=replay,focused=len(focused["packet_serial"]),paired=records,
                  refusals=len(OPS),images={k:sha(v.read_bytes()) for k,v in images.items()},
                  size_fields=["text","data","bss"],
                  sizes=[subprocess.check_output(["size","-B",elf],text=True).splitlines()[-1].split()[:3]
                         for elf in (base["elf_path"],native)],
                  sources={p.name:sha(p.read_bytes()) for p in (Path(__file__),HERE/"ritz_receipt.json")})
    with (run/"ritz_live.json").open("x") as fp:
        json.dump(report,fp,indent=2,sort_keys=True)
        fp.write("\n")
    print("PASS",run/"ritz_live.json")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--live",action="store_true")
    opts = parser.parse_args()
    preflight()
    if opts.live:
        live()
