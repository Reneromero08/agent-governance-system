"""Bounded restoration for arbitrary preimages in a separate test registry.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure four field moments and independently verified partial rollback under two word faults
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded fault recovery on arbitrary initial words
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: encode moments, disturb the occupied tape, solve for errors and check full restoration
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/moment_build.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import ctypes as c
import json

import transfer_stage as stage
from transfer_build import cg,cb,z,require,digest,read,HERE,replace,MathUnit,PTR,U32

ARRAY="static uint32_t g_v11_stage_snapshot[HOLO_V11_TAPE_CELLS];"
SAVE="    for (uint32_t i=0; i<HOLO_V11_TAPE_CELLS; ++i) g_v11_stage_snapshot[i] = tape[i];"
RESTORE="    for (uint32_t i=0; i<HOLO_V11_TAPE_CELLS; ++i) tape[i] = g_v11_stage_snapshot[i];"
TAIL="""    /* The 88 words above the bus are neither scratch nor communication. */
    for (uint32_t i=HOLO_V11_BUS_BASE+HOLO_V11_BUS_WORDS; i<HOLO_V11_TAPE_CELLS; ++i)
        if (tape[i] != g_v11_stage_snapshot[i]) result->dirty = 1;"""
FOOT="""    uint8_t suffix[32];
    mr_tail(tape,suffix);
    if (!v11_sha_eq(suffix,mr_before.tail)) result->dirty=1;"""


def header():
    return (HERE/"moment_restore.h").read_text()


def patch(s):
    s=s.replace("/* Kernel-private shadow copy for fail-closed dirty-stage rollback (16 KB BSS) */\n","")
    s=replace(s,ARRAY,header()+"""
_Static_assert(HOLO_V11_TAPE_CELLS==MR_TOTAL && HOLO_V11_BUS_BASE==MR_BUS &&
               HOLO_V11_BUS_WORDS==8U && HOLO_V11_WORK_BYTES==4U*MR_BUS,"Tape partition");
static MRBackup mr_before;""")
    s=replace(s,SAVE,"    mr_save(tape,&mr_before);")
    s=replace(s,"tape[idx] != g_v11_stage_snapshot[idx]","tape[idx] != mr_before.bus[b]")
    s=replace(s,TAIL,FOOT)
    s=replace(s,RESTORE,"""    if (!mr_repair(tape,&mr_before,work_sha)) {
        /* Never continue a route after incomplete recovery. */
        result->dirty=1;
        result->refused=1;
    }""")
    require("g_v11_stage_snapshot" not in s,"Old shadow")
    return s


def registry():
    s=cg.core()
    require(digest(s.encode())==read("cavity_guest_plan")["registry"]["source"],"Core")
    return patch(s)


def layout():
    old=read("cavity_guest_plan")["registry"]
    new=z.assembly(registry())
    expected=dict(old["symbols"])
    require(expected.pop("g_v11_stage_snapshot")==16384,"Baseline")
    expected["mr_before"]=96
    require(new["symbols"]==expected and new["static_bytes"]==old["static_bytes"]-16288,"Extra state")
    return dict(current=new,prior=dict(static_bytes=old["static_bytes"],
                frame=old["frames"]["v11_execute_stage"],source=old["source"]))


def harness(suppress=False):
    src=z.b.ritz.original()
    sha=cb.section(src,"static const uint32_t SHA256_K","/* ---------- Multiboot v1")
    body=header()
    if suppress:
        body=replace(body,"t[plan.slot[j].idx]=plan.slot[j].next;","if (j) t[plan.slot[j].idx]=plan.slot[j].next;")
    return "#include <stdint.h>\n"+sha+"""
#define v11_sha256_bytes sha256_bytes
#define v11_sha_eq sha_eq
"""+body+"""
uint32_t encode(const volatile uint32_t *t,MRBackup *image) {
    mr_save(t,image);
    return sizeof(*image);
}
uint32_t plan(const volatile uint32_t *t,const MRBackup *image,MRPlan *out) {
    return mr_predict(t,image,out);
}
uint32_t repair(volatile uint32_t *t,const MRBackup *image,const uint8_t work[32]) {
    return mr_repair(t,image,work);
}
uint32_t algebra(void) {
    for (uint32_t x=1;x<MR_P;++x)
        if (mr_mul(x,mr_inv(x))!=1U) return x;
    return 0;
}
"""


class Codec:
    def __init__(self,stack,suppress=False):
        u=stack.enter_context(MathUnit(harness(suppress)))
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        require(u.function("algebra",U32)()==0,"Invalid field inverse")
        self.encode=u.function("encode",U32,PTR,PTR)
        self.plan=u.function("plan",U32,PTR,PTR,PTR)
        self.repair=u.function("repair",U32,PTR,PTR,PTR)


if __name__=="__main__":
    print(json.dumps(layout(),sort_keys=True,separators=(",",":")))
