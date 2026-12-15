"""Compare the integrated solver with the guarded reference and check all input limits.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify the selected packed solver across multiple operators, both routers and fresh held-out cases
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/v16_solver.py --build FOLDER
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse

import v16_build as v
from v16_build import guest, h, live, digest, require, read
from moment_guest import gate


def check(base, build_dir, paths, data):
    folder=v.new_folder(build_dir,"solver")
    elf=paths["native"]
    plan=read("transfer_guest_plan")
    parent=read("basis_guest_plan")
    h.SCRATCH=folder/"paired"
    pair=base["elf_path"],elf
    phase=live.prior.prior
    paired=[phase.pair(pair,job) for job in (*phase.direct(),*phase.pipelines(),*live.old.extra())]
    print("Original pairs",len(paired))
    fresh=[live.new_pair(pair,*args) for args in live.held()]
    print("Fresh pairs",len(fresh))
    h.SCRATCH=folder/"extra"
    cubes=live.prior.additional(elf)
    refusals=[]
    for i,(code,bad) in enumerate(live.prior.test.malformed()):
        msg,stages=gate.r.refused(elf,code,bad,"reject_"+str(i),preinit=True)
        require(not stages,"Malformed packet executed")
        refusals.append([code,digest(bad),msg["error"]])
    invalid=[]
    for i,bad in enumerate(live.tests.bad4()):
        msg,stages=gate.r.refused(elf,4,bad,"invalid_cv_"+str(i),preinit=True)
        require(not stages,"Invalid OP4 executed")
        invalid.append([digest(bad),msg["error"]])
    for code,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        body=live.prior.test.cube(0)[1]
        _,stages=gate.r.refused(elf,code,encode([(22,body),(22,body+b"\0")]),"blocked_"+str(code))
        require(not stages,"Late refusal")
    require(len(paired)==parent["paired"]+len(read("multiplicity_guest_plan")["pairs"]) and
            [r[0] for r in fresh]==[r[1] for r in plan["pairs"]] and
            [x[0] for x in invalid]==plan["bad"] and [x[:2] for x in refusals]==parent["invalid"] and
            [x[:2] for x in cubes]==[x[:2] for x in parent["cubes"]],"Live coverage")
    items=sorted((str(path.relative_to(folder)),digest(path.read_bytes())) for path in folder.rglob("*.serial.txt"))
    require(len(items)==2*(33+28)+9+126+2,"Wrong solver coverage")
    report=dict(image=data["images"]["native"]["sha256"],boots=len(items),
                paired=paired,fresh=fresh,malformed=refusals,invalid=invalid,cubes=cubes,nested=2)
    guest.save(folder/"solver.json",report)
    print("PASS",len(paired)+len(fresh),"matched pairs and",len(items)-122,"other solver cases")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--build",required=True)
    p,run,base=v.release_ref.load()
    check(base,*v.open_build(p,parser.parse_args().build))
