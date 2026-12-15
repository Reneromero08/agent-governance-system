"""Generate equivalent stage policies for native and guest integration tests.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify bounded recovery and allow regeneration only for an exact generator match
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded fault recovery on arbitrary initial words
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: encode moments, disturb the occupied tape, solve for errors and check full restoration
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_moment_stage.py
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import moment_build as m
from moment_build import stage,cg,z,require,digest,read,HERE,replace

POLICIES=("snapshot","bounded","hybrid")
KEY="fused_input_14.inline"
FALLBACK="""
/* Under a single writer, validate the complete non-bus preimage before
 * admitting a reconstruction. No header seed or diagnostic tape is used. */
_Static_assert(1664525U*4276115653U==1U,"LCG inverse");
static int mr_regenerate(volatile uint32_t *t, uint32_t seed,
                         const MRBackup *copy, const uint8_t work[32]) {
    if (!v16_rebuild(t,seed,copy->bus) || v16_differences(t,seed)) return 0;
    uint8_t hash[32];
    v11_sha256_bytes((const uint8_t *)t,HOLO_V11_WORK_BYTES,hash);
    if (!v11_sha_eq(hash,work)) return 0;
    mr_tail(t,hash);
    if (!v11_sha_eq(hash,copy->tail)) return 0;
    for (unsigned b=0;b<8U;++b)
        if (t[MR_BUS+b]!=copy->bus[b]) return 0;
    return 1;
}
"""
ENTRY="""    const uint32_t seed=(tape[0]-1013904223U)*4276115653U;
    const int exact_generator=!v16_differences(tape,seed);
    mr_save(tape,&mr_before);"""
TRY="    if (!mr_repair(tape,&mr_before,work_sha)) {"
RECOVER="""    if (!mr_repair(tape,&mr_before,work_sha) &&
        !(exact_generator && mr_regenerate(tape,seed,&mr_before,work_sha))) {"""


def policy(s,name):
    require(name in POLICIES,"Recovery policy")
    if name=="snapshot":
        return s
    s=m.patch(s)
    if name=="bounded":
        return s
    header=z.build.pin(HERE/"seed_restore.h",read("seed_receipt")["sources"]["seed_restore.h"])
    header=replace(header,"static uint32_t v16_tape_seed;","")
    header=replace(header,"#include <stdint.h>","")
    target="static MRBackup mr_before;"
    s=replace(s,target,header+FALLBACK+target)
    s=replace(s,"    mr_save(tape,&mr_before);",ENTRY)
    return replace(s,TRY,RECOVER)


def registry(name):
    s=cg.core()
    require(digest(s.encode())==read("transfer_guest_plan")["registry"]["source"],"Changed original")
    return policy(s,name)


def layouts():
    require(m.layout()==read("moment_layout"),"Bounded preflight drift")
    rows={name:z.assembly(registry(name)) for name in POLICIES}
    require(rows["snapshot"]==read("transfer_guest_plan")["registry"] and
            rows["bounded"]==read("moment_layout")["current"] and
            rows["hybrid"]["symbols"]==rows["bounded"]["symbols"],"Unexpected arrays")
    return rows
