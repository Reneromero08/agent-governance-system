"""Create and verify a reusable 222-case reference in this turn's managed allocation.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: bind the reference guests and all regression packets before testing rollback
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded fault recovery on arbitrary initial words
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: encode moments, disturb the occupied tape, solve for errors and check full restoration
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/moment_reference.py
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import check_live_transfer as live
from check_live_transfer import gate,h,CONTROL,build,managed,require,digest,HERE

REFERENCE="0ef1fe6766f0863b42e5c6dcfb3f131fdce13a69dd079aab44608d9a0170a5a2"


def scratch():
    require(__debug__ and sys.dont_write_bytecode and os.getpriority(os.PRIO_PROCESS,0)>=15,
            "Use nice -n 15 ionice -c 3 and python -B without optimization")
    require(subprocess.check_output(["ionice","-p",str(os.getpid())],text=True).strip().startswith("idle"),
            "Idle I/O priority required")
    status=json.loads(subprocess.check_output(["codex-scratch","status","--json"]))["turns"]
    p=Path(os.environ["TMPDIR"])
    require(p.is_absolute() and p.resolve(strict=True)==p and managed(status,str(p),os.environ) and
            subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",p],text=True).strip()
            not in ("tmpfs","ramfs",""),"Use an active, disk-backed managed TEMP allocation")
    require(os.access("/dev/kvm",os.R_OK|os.W_OK),"KVM unavailable")
    audit=HERE.parent/"audit_v15_1"
    build.pin(audit/"guarded_regression_receipt.json",REFERENCE)
    build.pin(Path(h.__file__),CONTROL["runner_sha256"])
    build.pin(Path(gate.r.__file__),CONTROL["checks_sha256"])
    for name,pin in {**CONTROL["host_sources"],**CONTROL["full_source_sha256"]}.items():
        paths=[d/name for d in (audit,h.V11_DIR,HERE.parent) if (d/name).is_file()]
        require(len(paths)==1,"Ambiguous reference "+name)
        build.pin(paths[0],pin)
    return p


def verify(run,base):
    require(base["elf_sha256"]==CONTROL["build"] and base["elf_path"]==run/"holo_vm_v15_1_modular.elf",
            "Wrong reference ELF")
    for name,pin in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==pin,"Reference changed "+name)
    for name,pin in base["source_sha256"].items():
        require(pin==CONTROL["full_source_sha256"][name][:16],"Source changed "+name)
    require(len(gate.manifest(run)[0])==222,"Incomplete regression")


def load():
    p=scratch()
    saved=json.loads((p/"moment_reference.json").read_bytes())
    run=p/saved["run"]
    require(run.resolve(strict=True)==run and run.parent==p,"Unmanaged reference")
    base=saved["base"]
    base["elf_path"]=run/base["elf_path"]
    verify(run,base)
    require(saved["objects"]==objects(run),"Link inputs changed")
    return p,run,base


def objects(run):
    return {str(f.relative_to(run)):digest(f.read_bytes()) for pattern in ("*.ld","*.o")
            for f in sorted(run.rglob(pattern))}


def main():
    p=scratch()
    marker=p/"moment_reference.json"
    require(not marker.exists(),"Reuse the existing verified reference")
    run,base,_=gate.r.run_suite()
    verify(run,base)
    # The source order pins the linker order. Leave this dictionary unsorted.
    data=dict(run=run.name,base=dict(base,elf_path=base["elf_path"].name),objects=objects(run))
    with marker.open("x") as f:
        json.dump(data,f)
    print("PASS reference",CONTROL["boots"],CONTROL["packet_serial_sha256"])


if __name__=="__main__":
    main()
