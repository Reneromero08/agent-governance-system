"""Run every supplemental transfer guest case on the hybrid image.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: bind the guarded recurrence, paired jobs, malformed packets and both routers to the hybrid image
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded fault recovery on arbitrary initial words
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: encode moments, disturb the occupied tape, solve for errors and check full restoration
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/moment_extra.py
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import json
from pathlib import Path
import tempfile

import moment_guest as guest
from moment_guest import live,ref,gate,h,digest,require,read


def main():
    p,run,base=guest.campaign()
    elf=guest.images(p)["hybrid"]["native"]
    regression=json.loads((p/"moment_hybrid.json").read_bytes())
    require(regression["matched"]==222 and regression["images"]==digest((p/"moment_images.json").read_bytes()),
            "Confirm the base suite first")
    folder=Path(tempfile.mkdtemp(prefix="moment_extra_",dir=p))
    plan=read("transfer_guest_plan")
    parent=read("basis_guest_plan")
    h.SCRATCH=folder/"guarded"
    guard=live.bs.gf.exercise(elf)
    focus=live.op.FOCUS
    require(all(guard[k]==focus[k] for k in guard),"Guard drift")
    for name,pins in focus["packet_serial"].items():
        require([digest((h.SCRATCH/"boots"/(name+x)).read_bytes()) for x in
                (".holo.bin",".serial.txt")]==pins,"Guarded packet changed")
    print("Guarded OP57",guard["tests"]["B_True"]["selected_coordinate_7"])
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
        data=live.prior.test.cube(0)[1]
        _,stages=gate.r.refused(elf,code,encode([(22,data),(22,data+b"\0")]),"blocked_"+str(code))
        require(not stages,"Late refusal")
    require(len(paired)==parent["paired"]+len(read("multiplicity_guest_plan")["pairs"]) and
            [r[0] for r in fresh]==[r[1] for r in plan["pairs"]] and
            [x[0] for x in invalid]==plan["bad"] and [x[:2] for x in refusals]==parent["invalid"] and
            [x[:2] for x in cubes]==[x[:2] for x in parent["cubes"]],"Live coverage")
    items=sorted((str(path.relative_to(folder)),digest(path.read_bytes())) for path in folder.rglob("*.serial.txt"))
    require(len(items)==15+2*(33+28)+9+126+2,"Boot count")
    guest.save(p/"moment_extra.json",dict(guard=guard,focused=parent["focused"],paired=paired,fresh=fresh,
               malformed=refusals,invalid=invalid,cubes=cubes,nested=2,boots=len(items),elf=digest(elf.read_bytes()),
               sources=guest.pins(("moment_extra.py","transfer_guest_plan.json","basis_guest_plan.json",
                                   "check_live_basis.py","check_live_phase.py","check_live_cavity.py",
                                   "check_live_multiplicity.py")),serial_manifest=digest(json.dumps(items).encode())))


if __name__=="__main__":
    main()
