"""Link all six control images per policy and compare the entire registered serial transcript.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare identical guest solvers under three rollback policies and retain every regression difference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded fault recovery on arbitrary initial words
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: encode moments, disturb the occupied tape, solve for errors and check full restoration
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/moment_guest.py --build
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import struct
import subprocess
from time import perf_counter_ns

import moment_policy as policy
import moment_reference as ref
from moment_policy import HERE,require,read,digest,POLICIES
from moment_reference import live,gate,h,CONTROL,build

LAYOUT="packed"
GROUPS=live.GROUPS
ALTERED=("contract","inverse","suppress")
PLAN="transfer_guest_plan"
FILES=("moment_reference.py","moment_policy.py","moment_guest.py","moment_build.py","moment_restore.h",
       "seed_restore.h","moment_layout.json","transfer_guest_plan.json","check_live_transfer.py","check_stage.py",
       "stage_search.py","seal_build.py")


def campaign():
    p,run,base=ref.load()
    output=p/"stage_replay"
    output.mkdir(exist_ok=True)
    require(output.resolve(strict=True)==output,"Unsafe replay directory")
    return output,run,base


def pins(names):
    return {name:digest((HERE/name).read_bytes()) for name in names}


def save(path,doc):
    with path.open("x",encoding="ascii") as f:
        json.dump(doc,f,sort_keys=True,indent=2)
        f.write("\n")
    print("Saved",path,flush=True)


def image_info(elf):
    sizes=list(map(int,subprocess.check_output(["size","-B",elf],text=True).splitlines()[-1].split()[:3]))
    nm=subprocess.check_output(["nm","-S","--defined-only",elf],text=True)
    symbols={name:int(size,16) for size,name in re.findall(
        r"^[0-9a-f]+ ([0-9a-f]+) [Bb] (v16_store|mr_before|g_v11_stage_snapshot)$",nm,re.M)}
    return dict(sha256=digest(elf.read_bytes()),text=sizes[0],data=sizes[1],bss=sizes[2],symbols=symbols)


def compile_all(p,run,base):
    plan=live.preflight()
    require(plan==read(PLAN) and plan["plans"][LAYOUT][1]==policy.KEY,"Transfer plan changed")
    core=policy.layouts()
    out=p/"moment_images"
    out.mkdir()
    src=live.tune.source(*plan["plans"][LAYOUT])
    require(digest(src.encode())==plan["layouts"][LAYOUT]["source"],"Unexpected solver")
    obj=out/"v11_legacy_ops.o"
    build.compile_unit(src,obj)
    # Preserve the actual regression control objects. Never substitute a normal
    # plugin for a faulted one or relink an old registry into a new guest.
    for group in ALTERED:
        dest=out/group
        dest.mkdir()
        for f in (run/group).glob("*.o"):
            os.link(f,dest/f.name)
        os.link(obj,dest/obj.name)
    records={}
    for name in POLICIES:
        folder=out/name
        folder.mkdir()
        reg=folder/"v11_core_registry.o"
        src=policy.registry(name)
        require(digest(src.encode())==core[name]["source"],"Registry mismatch")
        build.compile_unit(src,reg)
        records[name]={}
        for group in GROUPS:
            elf=live.link(run,base["source_sha256"],reg,folder/(group+".elf"),
                          overrides=out/group if group in ALTERED else out,
                          mixed=group=="ne15",compat=group=="compat")
            info=image_info(elf)
            recovery={"g_v11_stage_snapshot":16384} if name=="snapshot" else {"mr_before":96}
            require(info["symbols"]==dict(recovery,v16_store=plan["layouts"][LAYOUT]["symbols"]["v16_store"]),
                    "Linked workspace mismatch")
            records[name][group]=info
    for group in GROUPS:
        require(len({r[group]["sha256"] for r in records.values()})==3 and
                records["bounded"][group]["bss"]==records["hybrid"][group]["bss"]<
                records["snapshot"][group]["bss"],"Wrong comparison")
    save(p/"moment_images.json",dict(layout=LAYOUT,reference=ref.REFERENCE,solver=digest(obj.read_bytes()),
         stock=image_info(base["elf_path"]),sources=pins(FILES),registries=core,images=records))


def images(p):
    doc=json.loads((p/"moment_images.json").read_bytes())
    out=p/"moment_images"
    require(doc["sources"]==pins(FILES) and doc["layout"]==LAYOUT and doc["reference"]==ref.REFERENCE and
            digest((out/"v11_legacy_ops.o").read_bytes())==doc["solver"],"Build inputs changed")
    elfs={}
    for name in POLICIES:
        elfs[name]={}
        for group in GROUPS:
            path=out/name/(group+".elf")
            require(digest(path.read_bytes())==doc["images"][name][group]["sha256"],"ELF mismatch")
            elfs[name][group]=path
    return elfs


def refused(res,pkt,op,seed):
    try:
        h.verify_receipt(res,pkt,op,seed,pkt[24:56].hex())
    except ValueError:
        return
    raise ValueError("Host accepted a failed route")


def lost(name,case,pkt,res,old,raw):
    # The unassisted two-word scheme is a deliberate comparison. Only
    # wide omitted inverses can lose restoration. Preserve every other byte.
    op=struct.unpack_from("<I",pkt,12)[0]
    seed=struct.unpack_from("<I",pkt,56)[0]
    msg=res["data"]
    before=h.expected_tape_sha(seed)
    after=msg["sha_tape_after"]
    require(name=="bounded" and case.startswith("inverse/boots/dirty_") and op in (18,44)
            and not msg["completed"] and msg["leaf_refused"] and not msg["tape_restored_exact"]
            and msg["sha_tape_before"]==before!=after and msg["final_bus"]==[0]*8
            and msg.get("stopped_on_dirty_stage",msg.get("stopped_on_dirty_node"))
            and msg.get("stages_ok",msg.get("nodes_executed"))==0 and len(res["stages"])==1,
            "Unexpected regression "+case)
    refused(res,pkt,op,seed)
    a,b=old.split(b"QEMU_JSON_BEGIN")
    for x,y in ((before.encode(),after.encode()),(b'"leaf_refused":false',b'"leaf_refused":true'),
                (b'"tape_restored_exact":true',b'"tape_restored_exact":false')):
        if x==before.encode():
            x,y=(b'"sha_tape_after":"'+v+b'"' for v in (x,y))
        if x==b'"leaf_refused":false' and msg["failed_opcode"]==55:
            # The OP55 leaf already withholds completion on a dirty inverse.
            require(b.count(y)==1 and x not in b,"Unexpected OP55 control")
            continue
        require(b.count(x)==1,"Unexpected control fields")
        b=b.replace(x,y)
    require(a+b"QEMU_JSON_BEGIN"+b==raw,"Changed bytes outside failed recovery "+case)
    return dict(case=case,opcode=msg["failed_opcode"],router=op,after=after,serial=digest(raw))


def replay(p,run,policies,name):
    rows,pin=gate.manifest(run)
    h.SCRATCH=p/("replay_"+name)
    h.SCRATCH.mkdir()
    def one(item):
        i,(case,packet_pin,answer_pin)=item
        group="compat" if case=="regression/boots/compat" else case.split("/")[0]
        group=group if group in GROUPS else "native"
        pkt=(run/(case+".holo.bin")).read_bytes()
        tag=f"mr_{i:03}"
        require(digest(pkt)==packet_pin,"Reference packet")
        res=h.run_kvm_raw_pkt(policies[name][group],pkt,tag,core_id=i%4,expect_exit_ok=False)
        raw=(h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()
        require(res["rc"]==(3 if res["data"].get("tape_initialized") is False else 1),"Bad exit "+case)
        if digest(raw)==answer_pin:
            return group,None
        old=(run/(case+".serial.txt")).read_bytes()
        return group,lost(name,case,pkt,res,old,raw)
    start=perf_counter_ns()
    with ThreadPoolExecutor(max_workers=4) as pool:
        items=list(pool.map(one,enumerate(rows)))
    groups={k:sum(g==k for g,_ in items) for k in GROUPS}
    failures=[f for _,f in items if f]
    require(sum(groups.values())==222 and min(groups.values())>0 and
            (name=="bounded" or not failures),"Registration")
    result=dict(policy=name,reference=pin,groups=groups,boots=len(items),matched=len(items)-len(failures),
                lost=failures,elapsed_ns=perf_counter_ns()-start,
                images=digest((p/"moment_images.json").read_bytes()))
    save(p/("moment_"+name+".json"),result)
    print(name,"matched",result["matched"],"lost",[(f["router"],f["opcode"]) for f in failures])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build",action="store_true")
    action.add_argument("--replay",choices=POLICIES)
    args=parser.parse_args()
    p,run,base=campaign()
    if args.build:
        compile_all(p,run,base)
    else:
        replay(p,run,images(p),args.replay)
